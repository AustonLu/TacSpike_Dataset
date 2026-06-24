from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spiketac_dataset.events import (
    events_from_frame_dir,
    interpolated_frame_diff_events,
    read_events_h5,
    select_events,
    voxelize_events,
)
from spiketac_dataset.io import ensure_dir, read_json, resize_image, write_json
from spiketac_dataset.split import split_sequence_ids


def ms_id(seconds: float) -> str:
    return f"{int(round(seconds * 1000.0)):06d}"


def load_json_if_exists(path: Path) -> dict[str, Any]:
    return read_json(path) if path.exists() else {}


def make_grid(timestamps: np.ndarray, window_ms: float, stride_ms: float) -> np.ndarray:
    timestamps = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    if len(timestamps) == 0:
        return np.empty((0,), dtype=np.float64)
    step = float(stride_ms) / 1000.0
    window_s = float(window_ms) / 1000.0
    start = float(np.ceil((timestamps[0] + window_s) / step) * step)
    stop = float(np.floor(timestamps[-1] / step) * step)
    if stop + 1e-12 < start:
        return np.empty((0,), dtype=np.float64)
    n = int(np.floor((stop - start) / step + 1e-9)) + 1
    return start + np.arange(n, dtype=np.float64) * step


def zoh_labels(t_src: np.ndarray, labels: np.ndarray, t_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = np.searchsorted(t_src, t_grid, side="right") - 1
    idx = np.clip(idx, 0, len(t_src) - 1)
    return labels[idx].astype(np.int64), idx.astype(np.int64)


def interp_marker_array(t_src: np.ndarray, values: np.ndarray, t_grid: np.ndarray) -> np.ndarray:
    out = np.empty((len(t_grid),) + values.shape[1:], dtype=np.float32)
    flat_in = values.reshape(values.shape[0], -1).astype(np.float64)
    flat_out = out.reshape(len(t_grid), -1)
    for col in range(flat_in.shape[1]):
        flat_out[:, col] = np.interp(t_grid, t_src, flat_in[:, col])
    return out


def zoh_bool_mask(t_src: np.ndarray, mask: np.ndarray, t_grid: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(t_src, t_grid, side="right") - 1
    idx = np.clip(idx, 0, len(t_src) - 1)
    return mask[idx].astype(bool)


def ensure_events(
    frame_dir: Path | None,
    event_dir: Path | None,
    args: argparse.Namespace,
    sequence_id: str,
    timestamps_override: np.ndarray | None = None,
    video_path: Path | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any], str]:
    if event_dir is not None and (event_dir / "events.h5").exists() and not args.regenerate_events:
        events, attrs = read_events_h5(event_dir / "events.h5")
        source = str(attrs.get("event_source", "existing_events_h5"))
        return events, attrs, source

    if frame_dir is not None:
        timestamps = np.asarray(np.load(frame_dir / "timestamps.npy"), dtype=np.float64).reshape(-1)
        events, (height, width) = events_from_frame_dir(
            frame_dir,
            timestamps,
            pos_thres=args.pos_thres,
            neg_thres=args.neg_thres,
            max_events_per_pixel=args.max_events_per_pixel,
            interpolated=True,
            timestamp_resolution_s=args.timestamp_resolution_ms / 1000.0,
        )
    elif video_path is not None:
        if timestamps_override is None:
            raise ValueError(f"{sequence_id}: timestamps_override is required with video_path")
        frames = read_video_frames(video_path, tuple(args.resolution))
        timestamps = np.asarray(timestamps_override, dtype=np.float64).reshape(-1)
        length = min(len(frames), len(timestamps))
        frames = frames[:length]
        timestamps = timestamps[:length]
        if length < 2:
            events = {"t": np.empty((0,), dtype=np.float64), "x": np.empty((0,), dtype=np.int64), "y": np.empty((0,), dtype=np.int64), "p": np.empty((0,), dtype=np.int64)}
            height, width = int(args.resolution[0]), int(args.resolution[1])
        else:
            events = interpolated_frame_diff_events(
                frames,
                timestamps,
                pos_thres=args.pos_thres,
                neg_thres=args.neg_thres,
                timestamp_resolution_s=args.timestamp_resolution_ms / 1000.0,
                max_events_per_pixel=args.max_events_per_pixel,
            )
            height, width = int(frames.shape[1]), int(frames.shape[2])
    else:
        raise FileNotFoundError(f"{sequence_id}: no events.h5, frame directory, or raw video")
    attrs = {
        "height": int(height),
        "width": int(width),
        "event_source": "linear_interpolated_frame_diff_1khz",
        "sequence_id": sequence_id,
        "timestamp_resolution_ms": float(args.timestamp_resolution_ms),
        "pos_thres": float(args.pos_thres),
        "neg_thres": float(args.neg_thres),
        "max_events_per_pixel": int(args.max_events_per_pixel),
    }
    return events, attrs, str(attrs["event_source"])


def read_video_frames(video_path: Path, resize_hw: tuple[int, int]) -> np.ndarray:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")
    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = resize_image(frame, resize_hw)
        frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"no frames decoded from {video_path}")
    return np.stack(frames, axis=0)


def write_events_group(h5: h5py.File, events: dict[str, np.ndarray]) -> None:
    group = h5.create_group("events")
    for key in ("t", "x", "y", "p"):
        group.create_dataset(key, data=np.asarray(events[key]), compression="gzip", compression_opts=4)


def write_windows_group(
    h5: h5py.File,
    t_label: np.ndarray,
    frame_index: np.ndarray,
    event_counts: np.ndarray,
    split: str,
    sequence_id: str,
    args: argparse.Namespace,
) -> None:
    group = h5.create_group("windows")
    t_start = t_label - float(args.window_ms) / 1000.0
    group.create_dataset("t_start", data=t_start.astype(np.float64), compression="gzip", compression_opts=4)
    group.create_dataset("t_end", data=t_label.astype(np.float64), compression="gzip", compression_opts=4)
    group.create_dataset("t_label", data=t_label.astype(np.float64), compression="gzip", compression_opts=4)
    group.create_dataset("frame_index", data=frame_index.astype(np.int64), compression="gzip", compression_opts=4)
    group.create_dataset("event_count", data=event_counts.astype(np.int64), compression="gzip", compression_opts=4)
    if args.write_sample_ids:
        ids = np.asarray(
            [f"{sequence_id}_{ms_id(s)}_{ms_id(e)}".encode("utf-8") for s, e in zip(t_start, t_label)],
            dtype=h5py.string_dtype(encoding="utf-8"),
        )
        group.create_dataset("sample_id", data=ids, compression="gzip", compression_opts=4)
    group.attrs["split"] = split
    group.attrs["window_ms"] = float(args.window_ms)
    group.attrs["stride_ms"] = float(args.stride_ms)
    group.attrs["bins"] = int(args.bins)


def event_counts_for_windows(events: dict[str, np.ndarray], t_label: np.ndarray, window_ms: float) -> np.ndarray:
    t = events["t"]
    if len(t_label) == 0:
        return np.empty((0,), dtype=np.int64)
    t_start = t_label - float(window_ms) / 1000.0
    left = np.searchsorted(t, t_start, side="left")
    right = np.searchsorted(t, t_label, side="right")
    return (right - left).astype(np.int64)


def write_sequence_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "sequence_path",
        "split",
        "sequence_id",
        "num_windows",
        "t_start",
        "t_end",
        "event_count",
        "mean_event_count_per_window",
        "task_specific",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_window_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "sequence_path",
        "split",
        "sequence_id",
        "window_start",
        "window_stop",
        "num_windows",
        "t_start",
        "t_end",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_slip(args: argparse.Namespace) -> None:
    output_root = ensure_dir(args.output)
    for split in ("train", "val", "test"):
        ensure_dir(output_root / "sequences" / split)

    seq_ids = sorted(
        p.name
        for p in args.frames.iterdir()
        if p.is_dir()
        and (p / "timestamps.npy").exists()
        and (p / "slip_labels.npy").exists()
        and ((args.events is None) or (args.events / p.name / "events.h5").exists() or args.regenerate_events)
    )
    if args.limit_sequences is not None:
        seq_ids = seq_ids[: args.limit_sequences]
    if not seq_ids:
        raise SystemExit("no aligned slip sequences found")

    split_map = split_sequence_ids(seq_ids, seed=args.seed)
    sequence_rows: list[dict[str, Any]] = []
    window_rows: list[dict[str, Any]] = []
    label_chunks: list[np.ndarray] = []
    count_chunks: list[np.ndarray] = []
    event_sources: list[str] = []

    for seq_id in tqdm(seq_ids, desc="build 1khz slip", unit="seq"):
        frame_dir = args.frames / seq_id
        event_dir = args.events / seq_id if args.events is not None else None
        timestamps = np.asarray(np.load(frame_dir / "timestamps.npy"), dtype=np.float64).reshape(-1)
        labels = np.asarray(np.load(frame_dir / "slip_labels.npy"), dtype=np.int64).reshape(-1)
        length = min(len(timestamps), len(labels))
        timestamps = timestamps[:length]
        labels = labels[:length]
        if len(timestamps) < 2:
            continue

        raw_video = args.raw_video_root / seq_id / "gelsight.mp4" if args.raw_video_root is not None else None
        if raw_video is not None and not raw_video.exists():
            raw_video = None
        events, attrs, event_source = ensure_events(frame_dir, event_dir, args, seq_id, timestamps_override=timestamps, video_path=raw_video)
        event_sources.append(event_source)
        height = int(attrs.get("height", args.resolution[0]))
        width = int(attrs.get("width", args.resolution[1]))
        t_grid = make_grid(timestamps, args.window_ms, args.stride_ms)
        grid_labels, frame_idx = zoh_labels(timestamps, labels, t_grid)
        event_counts = event_counts_for_windows(events, t_grid, args.window_ms)
        if args.max_windows_per_sequence is not None:
            t_grid = t_grid[: args.max_windows_per_sequence]
            grid_labels = grid_labels[: args.max_windows_per_sequence]
            frame_idx = frame_idx[: args.max_windows_per_sequence]
            event_counts = event_counts[: args.max_windows_per_sequence]
        if len(t_grid) == 0:
            continue

        split = split_map[seq_id]
        rel_path = Path("sequences") / split / f"{seq_id}.h5"
        out_path = output_root / rel_path
        meta = load_json_if_exists(frame_dir / "meta.json")
        with h5py.File(out_path, "w") as h5:
            h5.attrs["format"] = "spiketac_sequence_1khz_v1"
            h5.attrs["task"] = "slip_binary"
            h5.attrs["sequence_id"] = seq_id
            h5.attrs["split"] = split
            h5.attrs["height"] = height
            h5.attrs["width"] = width
            h5.attrs["event_source"] = event_source
            h5.attrs["window_ms"] = float(args.window_ms)
            h5.attrs["stride_ms"] = float(args.stride_ms)
            h5.attrs["timestamp_resolution_ms"] = float(args.timestamp_resolution_ms)
            h5.attrs["bins"] = int(args.bins)
            h5.attrs["source_meta"] = json.dumps(meta, ensure_ascii=False)
            write_events_group(h5, events)
            label_group = h5.create_group("label")
            label_group.create_dataset("slip", data=grid_labels.astype(np.int64), compression="gzip", compression_opts=4)
            write_windows_group(h5, t_grid, frame_idx, event_counts, split, seq_id, args)

        label_chunks.append(grid_labels)
        count_chunks.append(event_counts)
        sequence_rows.append(
            {
                "sequence_path": str(rel_path),
                "split": split,
                "sequence_id": seq_id,
                "num_windows": int(len(t_grid)),
                "t_start": float(t_grid[0] - args.window_ms / 1000.0),
                "t_end": float(t_grid[-1]),
                "event_count": int(len(events["t"])),
                "mean_event_count_per_window": float(event_counts.mean()) if len(event_counts) else 0.0,
                "task_specific": json.dumps(
                    {
                        "num_slip_windows": int(np.sum(grid_labels == 1)),
                        "num_no_slip_windows": int(np.sum(grid_labels == 0)),
                    },
                    sort_keys=True,
                ),
            }
        )
        for start in range(0, len(t_grid), args.manifest_chunk_windows):
            end = min(len(t_grid), start + args.manifest_chunk_windows)
            window_rows.append(
                {
                    "sequence_path": str(rel_path),
                    "split": split,
                    "sequence_id": seq_id,
                    "window_start": int(start),
                    "window_stop": int(end),
                    "num_windows": int(end - start),
                    "t_start": float(t_grid[start] - args.window_ms / 1000.0),
                    "t_end": float(t_grid[end - 1]),
                }
            )

    labels_all = np.concatenate(label_chunks) if label_chunks else np.empty((0,), dtype=np.int64)
    counts_all = np.concatenate(count_chunks) if count_chunks else np.empty((0,), dtype=np.int64)
    write_sequence_manifest(output_root / "manifest_sequences.csv", sequence_rows)
    write_window_manifest(output_root / "manifest_windows.csv", window_rows)
    split_counts = {
        split: int(sum(int(row["num_windows"]) for row in sequence_rows if row["split"] == split))
        for split in ("train", "val", "test")
    }
    write_json(
        output_root / "summary.json",
        {
            "task": "slip_binary",
            "format": "sequence_hdf5_1khz_v1",
            "num_sequences": len(sequence_rows),
            "num_windows": int(len(labels_all)),
            "split_counts": split_counts,
            "num_slip_windows": int(np.sum(labels_all == 1)) if len(labels_all) else 0,
            "num_no_slip_windows": int(np.sum(labels_all == 0)) if len(labels_all) else 0,
            "class_ratio_slip": float(np.mean(labels_all == 1)) if len(labels_all) else 0.0,
            "mean_event_count_per_window": float(counts_all.mean()) if len(counts_all) else 0.0,
            "empty_window_ratio": float(np.mean(counts_all == 0)) if len(counts_all) else 0.0,
            "window_ms": float(args.window_ms),
            "stride_ms": float(args.stride_ms),
            "timestamp_resolution_ms": float(args.timestamp_resolution_ms),
            "bins": int(args.bins),
            "event_source": event_sources[0] if len(set(event_sources)) == 1 else sorted(set(event_sources)),
            "split_sequence_map": split_map,
        },
    )
    print(f"wrote {len(labels_all)} 1kHz slip windows from {len(sequence_rows)} sequences to {output_root}")


def build_marker(args: argparse.Namespace) -> None:
    output_root = ensure_dir(args.output)
    for split in ("train", "val", "test"):
        ensure_dir(output_root / "sequences" / split)

    seq_ids = sorted(
        p.name
        for p in args.tracking.iterdir()
        if p.is_dir()
        and (p / "timestamps.npy").exists()
        and (p / "marker_ref.npy").exists()
        and (p / "marker_cur.npy").exists()
        and (p / "marker_disp.npy").exists()
        and (p / "valid_mask.npy").exists()
        and ((args.events is None) or (args.events / p.name / "events.h5").exists() or args.regenerate_events)
    )
    if args.limit_sequences is not None:
        seq_ids = seq_ids[: args.limit_sequences]
    if not seq_ids:
        raise SystemExit("no aligned marker sequences found")

    split_map = split_sequence_ids(seq_ids, seed=args.seed)
    sequence_rows: list[dict[str, Any]] = []
    window_rows: list[dict[str, Any]] = []
    count_chunks: list[np.ndarray] = []
    valid_chunks: list[np.ndarray] = []
    epe_chunks: list[np.ndarray] = []
    event_sources: list[str] = []

    for seq_id in tqdm(seq_ids, desc="build 1khz marker", unit="seq"):
        frame_dir = args.frames / seq_id if args.frames is not None and (args.frames / seq_id).exists() else None
        event_dir = args.events / seq_id if args.events is not None else None
        tracking_dir = args.tracking / seq_id
        timestamps = np.asarray(np.load(tracking_dir / "timestamps.npy"), dtype=np.float64).reshape(-1)
        marker_ref = np.asarray(np.load(tracking_dir / "marker_ref.npy"), dtype=np.float32)
        marker_cur = np.asarray(np.load(tracking_dir / "marker_cur.npy"), dtype=np.float32)
        marker_disp = np.asarray(np.load(tracking_dir / "marker_disp.npy"), dtype=np.float32)
        valid_mask = np.asarray(np.load(tracking_dir / "valid_mask.npy")).astype(bool)
        length = min(len(timestamps), marker_cur.shape[0], marker_disp.shape[0], valid_mask.shape[0])
        timestamps = timestamps[:length]
        marker_cur = marker_cur[:length]
        marker_disp = marker_disp[:length]
        valid_mask = valid_mask[:length]
        if len(timestamps) < 2:
            continue

        raw_video = args.raw_video_root / seq_id / "gelsight.mp4" if args.raw_video_root is not None else None
        if raw_video is not None and not raw_video.exists():
            raw_video = None
        events, attrs, event_source = ensure_events(frame_dir, event_dir, args, seq_id, timestamps_override=timestamps, video_path=raw_video)
        event_sources.append(event_source)
        height = int(attrs.get("height", args.resolution[0]))
        width = int(attrs.get("width", args.resolution[1]))
        k_ms = float(args.k_ms if args.k_ms is not None else args.window_ms)
        t_grid = make_grid(timestamps, max(args.window_ms, k_ms), args.stride_ms)
        frame_idx = np.searchsorted(timestamps, t_grid, side="right") - 1
        frame_idx = np.clip(frame_idx, 0, len(timestamps) - 1).astype(np.int64)
        if len(t_grid) == 0:
            continue

        marker_cur_grid = interp_marker_array(timestamps, marker_cur, t_grid)
        marker_disp_grid = interp_marker_array(timestamps, marker_disp, t_grid)
        valid_grid = zoh_bool_mask(timestamps, valid_mask, t_grid)
        t_prev = t_grid - k_ms / 1000.0
        marker_disp_prev = interp_marker_array(timestamps, marker_disp, t_prev)
        valid_prev = zoh_bool_mask(timestamps, valid_mask, t_prev)
        label_valid = valid_grid & valid_prev
        disp_inc = marker_disp_grid - marker_disp_prev
        keep = label_valid.mean(axis=1) >= float(args.min_valid_markers_ratio)
        if args.max_windows_per_sequence is not None:
            first = min(args.max_windows_per_sequence, len(keep))
            mask_limit = np.zeros_like(keep)
            mask_limit[:first] = True
            keep &= mask_limit
        if not keep.any():
            continue

        t_grid = t_grid[keep]
        frame_idx = frame_idx[keep]
        marker_cur_grid = marker_cur_grid[keep]
        marker_disp_grid = marker_disp_grid[keep]
        disp_inc = disp_inc[keep]
        label_valid = label_valid[keep]
        event_counts = event_counts_for_windows(events, t_grid, args.window_ms)
        valid_ratio = label_valid.mean(axis=1).astype(np.float32)
        mean_epe = np.asarray(
            [float(np.linalg.norm(d[v], axis=-1).mean()) if v.any() else 0.0 for d, v in zip(disp_inc, label_valid)],
            dtype=np.float32,
        )

        split = split_map[seq_id]
        rel_path = Path("sequences") / split / f"{seq_id}.h5"
        out_path = output_root / rel_path
        meta = load_json_if_exists(tracking_dir / "tracking_meta.json")
        with h5py.File(out_path, "w") as h5:
            h5.attrs["format"] = "spiketac_sequence_1khz_v1"
            h5.attrs["task"] = "marker_displacement"
            h5.attrs["sequence_id"] = seq_id
            h5.attrs["split"] = split
            h5.attrs["height"] = height
            h5.attrs["width"] = width
            h5.attrs["event_source"] = event_source
            h5.attrs["window_ms"] = float(args.window_ms)
            h5.attrs["stride_ms"] = float(args.stride_ms)
            h5.attrs["k_ms"] = k_ms
            h5.attrs["timestamp_resolution_ms"] = float(args.timestamp_resolution_ms)
            h5.attrs["bins"] = int(args.bins)
            h5.attrs["source_meta"] = json.dumps(meta, ensure_ascii=False)
            write_events_group(h5, events)
            label_group = h5.create_group("label")
            label_group.create_dataset("marker_ref", data=marker_ref.astype(np.float32))
            label_group.create_dataset("marker_cur", data=marker_cur_grid.astype(np.float32), compression="gzip", compression_opts=4)
            label_group.create_dataset("marker_disp_abs", data=marker_disp_grid.astype(np.float32), compression="gzip", compression_opts=4)
            label_group.create_dataset("marker_disp_inc", data=disp_inc.astype(np.float32), compression="gzip", compression_opts=4)
            label_group.create_dataset("valid_mask", data=label_valid.astype(bool), compression="gzip", compression_opts=4)
            write_windows_group(h5, t_grid, frame_idx, event_counts, split, seq_id, args)
            h5["windows"].create_dataset("valid_marker_ratio", data=valid_ratio, compression="gzip", compression_opts=4)
            h5["windows"].create_dataset("mean_inc_epe", data=mean_epe, compression="gzip", compression_opts=4)

        count_chunks.append(event_counts)
        valid_chunks.append(valid_ratio)
        epe_chunks.append(mean_epe)
        sequence_rows.append(
            {
                "sequence_path": str(rel_path),
                "split": split,
                "sequence_id": seq_id,
                "num_windows": int(len(t_grid)),
                "t_start": float(t_grid[0] - args.window_ms / 1000.0),
                "t_end": float(t_grid[-1]),
                "event_count": int(len(events["t"])),
                "mean_event_count_per_window": float(event_counts.mean()) if len(event_counts) else 0.0,
                "task_specific": json.dumps(
                    {
                        "mean_valid_marker_ratio": float(valid_ratio.mean()) if len(valid_ratio) else 0.0,
                        "mean_incremental_epe_px": float(mean_epe.mean()) if len(mean_epe) else 0.0,
                        "num_markers": int(marker_ref.shape[0]),
                    },
                    sort_keys=True,
                ),
            }
        )
        for start in range(0, len(t_grid), args.manifest_chunk_windows):
            end = min(len(t_grid), start + args.manifest_chunk_windows)
            window_rows.append(
                {
                    "sequence_path": str(rel_path),
                    "split": split,
                    "sequence_id": seq_id,
                    "window_start": int(start),
                    "window_stop": int(end),
                    "num_windows": int(end - start),
                    "t_start": float(t_grid[start] - args.window_ms / 1000.0),
                    "t_end": float(t_grid[end - 1]),
                }
            )

    counts_all = np.concatenate(count_chunks) if count_chunks else np.empty((0,), dtype=np.int64)
    valid_all = np.concatenate(valid_chunks) if valid_chunks else np.empty((0,), dtype=np.float32)
    epe_all = np.concatenate(epe_chunks) if epe_chunks else np.empty((0,), dtype=np.float32)
    write_sequence_manifest(output_root / "manifest_sequences.csv", sequence_rows)
    write_window_manifest(output_root / "manifest_windows.csv", window_rows)
    split_counts = {
        split: int(sum(int(row["num_windows"]) for row in sequence_rows if row["split"] == split))
        for split in ("train", "val", "test")
    }
    write_json(
        output_root / "summary.json",
        {
            "task": "marker_displacement",
            "format": "sequence_hdf5_1khz_v1",
            "num_sequences": len(sequence_rows),
            "num_windows": int(len(counts_all)),
            "split_counts": split_counts,
            "mean_event_count_per_window": float(counts_all.mean()) if len(counts_all) else 0.0,
            "empty_window_ratio": float(np.mean(counts_all == 0)) if len(counts_all) else 0.0,
            "mean_valid_marker_ratio": float(valid_all.mean()) if len(valid_all) else 0.0,
            "mean_incremental_epe_px": float(epe_all.mean()) if len(epe_all) else 0.0,
            "window_ms": float(args.window_ms),
            "stride_ms": float(args.stride_ms),
            "k_ms": float(args.k_ms if args.k_ms is not None else args.window_ms),
            "timestamp_resolution_ms": float(args.timestamp_resolution_ms),
            "bins": int(args.bins),
            "event_source": event_sources[0] if len(set(event_sources)) == 1 else sorted(set(event_sources)),
            "split_sequence_map": split_map,
        },
    )
    print(f"wrote {len(counts_all)} 1kHz marker windows from {len(sequence_rows)} sequences to {output_root}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build sequence-level 1kHz tactile event datasets.")
    parser.add_argument("--task", choices=["slip_binary", "marker_displacement"], required=True)
    parser.add_argument("--frames", type=Path, default=None)
    parser.add_argument("--events", type=Path, default=None)
    parser.add_argument("--tracking", type=Path, default=None)
    parser.add_argument("--raw-video-root", type=Path, default=None)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--window_ms", type=float, default=20.0)
    parser.add_argument("--stride_ms", type=float, default=1.0)
    parser.add_argument("--timestamp-resolution-ms", type=float, default=1.0)
    parser.add_argument("--k_ms", type=float, default=None)
    parser.add_argument("--bins", type=int, default=20)
    parser.add_argument("--resolution", nargs=2, type=int, default=[128, 128])
    parser.add_argument("--pos-thres", type=float, default=0.12)
    parser.add_argument("--neg-thres", type=float, default=0.12)
    parser.add_argument("--max-events-per-pixel", type=int, default=16)
    parser.add_argument("--regenerate-events", action="store_true")
    parser.add_argument("--min-valid-markers-ratio", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--manifest-chunk-windows", type=int, default=10000)
    parser.add_argument("--write-sample-ids", action="store_true")
    parser.add_argument("--limit-sequences", type=int, default=None)
    parser.add_argument("--max-windows-per-sequence", type=int, default=None)
    args = parser.parse_args()

    if not (10.0 <= float(args.window_ms) <= 20.0):
        raise SystemExit("--window_ms must be in [10, 20] for the 1kHz dataset version")
    if abs(float(args.stride_ms) - 1.0) > 1e-9:
        raise SystemExit("--stride_ms must be 1.0 for 1kHz stride")
    if abs(float(args.timestamp_resolution_ms) - 1.0) > 1e-9:
        raise SystemExit("--timestamp-resolution-ms must be 1.0 for 1kHz timestamps")

    if args.task == "slip_binary":
        if args.frames is None:
            raise SystemExit("--frames is required for slip_binary")
        build_slip(args)
    else:
        if args.tracking is None:
            raise SystemExit("--tracking is required for marker_displacement")
        build_marker(args)


if __name__ == "__main__":
    main()
