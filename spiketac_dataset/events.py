from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .io import ensure_dir, list_image_files, load_frame_stack


def frame_to_log_gray(frame: np.ndarray) -> np.ndarray:
    frame = np.asarray(frame)
    if frame.ndim == 3:
        frame = (
            0.299 * frame[..., 0].astype(np.float32)
            + 0.587 * frame[..., 1].astype(np.float32)
            + 0.114 * frame[..., 2].astype(np.float32)
        )
    else:
        frame = frame.astype(np.float32)
    frame = np.clip(frame, 0, 255) / 255.0
    return np.log1p(frame)


def frame_diff_events(
    frames: np.ndarray,
    timestamps: np.ndarray,
    pos_thres: float = 0.2,
    neg_thres: float = 0.2,
    max_events_per_pixel: int = 1,
) -> dict[str, np.ndarray]:
    """Generate deterministic synthetic events from thresholded log-intensity changes.

    This is a lightweight v2e-style fallback. It preserves frame/timestamp alignment
    and is intended for reproducible preprocessing tests when the full v2e simulator
    is not available on the target machine.
    """

    frames = np.asarray(frames)
    timestamps = np.asarray(timestamps, dtype=np.float64)
    if len(frames) != len(timestamps):
        raise ValueError(f"frames/timestamps length mismatch: {len(frames)} vs {len(timestamps)}")
    if len(frames) < 2:
        empty_i64 = np.empty((0,), dtype=np.int64)
        empty_f64 = np.empty((0,), dtype=np.float64)
        return {"t": empty_f64, "x": empty_i64, "y": empty_i64, "p": empty_i64}

    prev = frame_to_log_gray(frames[0])
    t_chunks: list[np.ndarray] = []
    x_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []
    p_chunks: list[np.ndarray] = []

    pos_thres = float(pos_thres)
    neg_thres = float(neg_thres)
    max_events_per_pixel = max(1, int(max_events_per_pixel))

    for i in range(1, len(frames)):
        cur = frame_to_log_gray(frames[i])
        diff = cur - prev
        pos_count = np.floor(diff / pos_thres).astype(np.int16) if pos_thres > 0 else diff > 0
        neg_count = np.floor((-diff) / neg_thres).astype(np.int16) if neg_thres > 0 else diff < 0
        pos_count = np.clip(pos_count, 0, max_events_per_pixel)
        neg_count = np.clip(neg_count, 0, max_events_per_pixel)

        for polarity, count in ((1, pos_count), (0, neg_count)):
            ys, xs = np.nonzero(count > 0)
            if len(xs) == 0:
                continue
            repeats = count[ys, xs].astype(np.int64)
            xs = np.repeat(xs.astype(np.int64), repeats)
            ys = np.repeat(ys.astype(np.int64), repeats)
            n = len(xs)
            t_chunks.append(np.full(n, float(timestamps[i]), dtype=np.float64))
            x_chunks.append(xs)
            y_chunks.append(ys)
            p_chunks.append(np.full(n, polarity, dtype=np.int8))

        prev = cur

    if not t_chunks:
        empty_i64 = np.empty((0,), dtype=np.int64)
        empty_f64 = np.empty((0,), dtype=np.float64)
        return {"t": empty_f64, "x": empty_i64, "y": empty_i64, "p": empty_i64}

    t = np.concatenate(t_chunks)
    order = np.argsort(t, kind="stable")
    return {
        "t": t[order],
        "x": np.concatenate(x_chunks)[order].astype(np.int64),
        "y": np.concatenate(y_chunks)[order].astype(np.int64),
        "p": np.concatenate(p_chunks)[order].astype(np.int8),
    }


def _empty_events() -> dict[str, np.ndarray]:
    empty_i64 = np.empty((0,), dtype=np.int64)
    empty_f64 = np.empty((0,), dtype=np.float64)
    return {"t": empty_f64, "x": empty_i64, "y": empty_i64, "p": empty_i64}


def quantize_event_times(events: dict[str, np.ndarray], resolution_s: float) -> dict[str, np.ndarray]:
    if resolution_s <= 0:
        raise ValueError("resolution_s must be positive")
    if len(events["t"]) == 0:
        return {key: np.asarray(value).copy() for key, value in events.items()}
    quantized = {key: np.asarray(value).copy() for key, value in events.items()}
    quantized["t"] = np.round(quantized["t"].astype(np.float64) / resolution_s) * resolution_s
    order = np.lexsort(
        (
            quantized["x"].astype(np.int64),
            quantized["y"].astype(np.int64),
            quantized["p"].astype(np.int64),
            quantized["t"].astype(np.float64),
        )
    )
    return {
        "t": quantized["t"][order].astype(np.float64),
        "x": quantized["x"][order].astype(np.int64),
        "y": quantized["y"][order].astype(np.int64),
        "p": quantized["p"][order].astype(np.int8),
    }


def interpolated_frame_diff_events(
    frames: np.ndarray,
    timestamps: np.ndarray,
    pos_thres: float = 0.2,
    neg_thres: float = 0.2,
    timestamp_resolution_s: float = 0.001,
    max_events_per_pixel: int = 16,
) -> dict[str, np.ndarray]:
    """Generate frame-difference events with linear threshold-crossing times.

    Full v2e uses SuperSloMo to interpolate frames before event simulation. This
    deterministic path keeps the same 1 ms timestamp grid and threshold-crossing
    semantics for environments where the full v2e stack is not available.
    """

    frames = np.asarray(frames)
    timestamps = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    if len(frames) != len(timestamps):
        raise ValueError(f"frames/timestamps length mismatch: {len(frames)} vs {len(timestamps)}")
    if len(frames) < 2:
        return _empty_events()

    pos_thres = float(pos_thres)
    neg_thres = float(neg_thres)
    timestamp_resolution_s = float(timestamp_resolution_s)
    if timestamp_resolution_s <= 0:
        raise ValueError("timestamp_resolution_s must be positive")
    max_events_per_pixel = max(1, int(max_events_per_pixel))

    prev = frame_to_log_gray(frames[0])
    t_chunks: list[np.ndarray] = []
    x_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []
    p_chunks: list[np.ndarray] = []

    for i in range(1, len(frames)):
        cur = frame_to_log_gray(frames[i])
        dt = float(timestamps[i] - timestamps[i - 1])
        if dt <= 0:
            prev = cur
            continue
        diff = cur - prev

        for polarity, threshold, signed_diff in ((1, pos_thres, diff), (0, neg_thres, -diff)):
            if threshold <= 0:
                mask = signed_diff > 0
                count = mask.astype(np.int16)
            else:
                count = np.floor(signed_diff / threshold).astype(np.int16)
                count = np.clip(count, 0, max_events_per_pixel)
                mask = count > 0
            ys, xs = np.nonzero(mask)
            if len(xs) == 0:
                continue
            repeats = count[ys, xs].astype(np.int64)
            total = int(repeats.sum())
            if total == 0:
                continue

            xs_rep = np.repeat(xs.astype(np.int64), repeats)
            ys_rep = np.repeat(ys.astype(np.int64), repeats)
            crossing_numbers = np.concatenate([np.arange(1, int(r) + 1, dtype=np.float64) for r in repeats])
            magnitudes = np.repeat(np.maximum(signed_diff[ys, xs], 1e-12).astype(np.float64), repeats)
            fractions = np.clip((crossing_numbers * threshold) / magnitudes, 0.0, 1.0) if threshold > 0 else np.ones(total)
            event_t = float(timestamps[i - 1]) + fractions * dt
            event_t = np.round(event_t / timestamp_resolution_s) * timestamp_resolution_s
            event_t = np.clip(event_t, float(timestamps[i - 1]), float(timestamps[i]))

            t_chunks.append(event_t.astype(np.float64))
            x_chunks.append(xs_rep)
            y_chunks.append(ys_rep)
            p_chunks.append(np.full(total, polarity, dtype=np.int8))

        prev = cur

    if not t_chunks:
        return _empty_events()

    t = np.concatenate(t_chunks)
    x = np.concatenate(x_chunks).astype(np.int64)
    y = np.concatenate(y_chunks).astype(np.int64)
    p = np.concatenate(p_chunks).astype(np.int8)
    order = np.lexsort((x, y, p, t))
    return {"t": t[order], "x": x[order], "y": y[order], "p": p[order]}


def write_events_h5(
    path: str | Path,
    events: dict[str, np.ndarray],
    height: int,
    width: int,
    attrs: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with h5py.File(path, "w") as h5:
        group = h5.create_group("events")
        for key in ("t", "x", "y", "p"):
            data = np.asarray(events[key])
            group.create_dataset(key, data=data, compression="gzip", compression_opts=4)
        h5.attrs["height"] = int(height)
        h5.attrs["width"] = int(width)
        if attrs:
            for key, value in attrs.items():
                if isinstance(value, (dict, list, tuple)):
                    h5.attrs[key] = json.dumps(value, ensure_ascii=False)
                elif value is not None:
                    h5.attrs[key] = value


def read_events_h5(path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    with h5py.File(path, "r") as h5:
        events = {key: h5["events"][key][:] for key in ("t", "x", "y", "p")}
        attrs = dict(h5.attrs)
    return events, attrs


def select_events(events: dict[str, np.ndarray], t_start: float, t_end: float) -> dict[str, np.ndarray]:
    t = events["t"]
    left = np.searchsorted(t, t_start, side="left")
    right = np.searchsorted(t, t_end, side="right")
    return {key: value[left:right] for key, value in events.items()}


def voxelize_events(
    events: dict[str, np.ndarray],
    t_start: float,
    t_end: float,
    bins: int,
    height: int,
    width: int,
) -> np.ndarray:
    voxel = np.zeros((bins, 2, height, width), dtype=np.float32)
    if bins <= 0:
        raise ValueError("bins must be positive")
    if t_end <= t_start or len(events["t"]) == 0:
        return voxel

    t = events["t"].astype(np.float64)
    x = events["x"].astype(np.int64)
    y = events["y"].astype(np.int64)
    p = events["p"].astype(np.int64)
    valid = (x >= 0) & (x < width) & (y >= 0) & (y < height) & (p >= 0) & (p <= 1)
    if not valid.any():
        return voxel

    bin_idx = np.floor((t[valid] - t_start) / (t_end - t_start) * bins).astype(np.int64)
    bin_idx = np.clip(bin_idx, 0, bins - 1)
    np.add.at(voxel, (bin_idx, p[valid], y[valid], x[valid]), 1.0)
    return voxel


def event_count_image(events: dict[str, np.ndarray], height: int, width: int) -> np.ndarray:
    image = np.zeros((2, height, width), dtype=np.float32)
    if len(events["t"]) == 0:
        return image
    x = events["x"].astype(np.int64)
    y = events["y"].astype(np.int64)
    p = events["p"].astype(np.int64)
    valid = (x >= 0) & (x < width) & (y >= 0) & (y < height) & (p >= 0) & (p <= 1)
    np.add.at(image, (p[valid], y[valid], x[valid]), 1.0)
    return image


def events_from_frame_dir(
    frame_dir: str | Path,
    timestamps: np.ndarray,
    pos_thres: float,
    neg_thres: float,
    max_events_per_pixel: int = 1,
    interpolated: bool = False,
    timestamp_resolution_s: float = 0.001,
) -> tuple[dict[str, np.ndarray], tuple[int, int]]:
    image_paths = list_image_files(frame_dir)[: len(timestamps)]
    frames = load_frame_stack(image_paths, grayscale=False)
    if interpolated:
        events = interpolated_frame_diff_events(
            frames,
            timestamps,
            pos_thres=pos_thres,
            neg_thres=neg_thres,
            timestamp_resolution_s=timestamp_resolution_s,
            max_events_per_pixel=max_events_per_pixel,
        )
    else:
        events = frame_diff_events(
            frames,
            timestamps,
            pos_thres=pos_thres,
            neg_thres=neg_thres,
            max_events_per_pixel=max_events_per_pixel,
        )
    return events, (int(frames.shape[1]), int(frames.shape[2]))
