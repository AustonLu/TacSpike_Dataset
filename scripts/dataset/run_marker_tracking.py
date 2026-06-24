from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from spiketac_dataset.config import load_config
from spiketac_dataset.io import ensure_dir, list_image_files, load_frame_stack, write_json


def detect_dark_markers(gray: np.ndarray, cfg: dict) -> np.ndarray:
    import cv2

    gray = gray.astype(np.uint8)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    percentile = float(cfg.get("dark_percentile", 12.0))
    percentile_threshold = float(np.percentile(blur, percentile))
    min_gray = float(np.min(blur))
    median_gray = float(np.median(blur))
    contrast_fraction = float(cfg.get("dark_contrast_fraction", 0.35))
    contrast_threshold = min_gray + max(0.0, median_gray - min_gray) * contrast_fraction
    threshold = min(percentile_threshold, contrast_threshold)
    mask = (blur <= threshold).astype(np.uint8) * 255
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    min_area = float(cfg.get("min_marker_area", 4))
    max_area = float(cfg.get("max_marker_area", 400))
    points: list[tuple[float, float]] = []
    for label in range(1, num_labels):
        area = stats[label, cv2.CC_STAT_AREA]
        if min_area <= area <= max_area:
            x, y = centroids[label]
            points.append((float(x), float(y)))
    if not points:
        raise RuntimeError("no marker points detected in reference frame")
    pts = np.asarray(points, dtype=np.float32)
    order = np.lexsort((pts[:, 0], pts[:, 1]))
    return pts[order]


def track_lk(frames_gray: np.ndarray, ref_points: np.ndarray, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    import cv2

    t_len = len(frames_gray)
    n_markers = len(ref_points)
    marker_cur = np.zeros((t_len, n_markers, 2), dtype=np.float32)
    valid = np.zeros((t_len, n_markers), dtype=bool)
    marker_cur[0] = ref_points
    valid[0] = True

    win_size = int(cfg.get("lk_win_size", 21))
    max_level = int(cfg.get("lk_max_level", 3))
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, int(cfg.get("lk_max_iter", 30)), 0.01)
    prev_gray = frames_gray[0]
    prev_points = ref_points.reshape(-1, 1, 2).astype(np.float32)
    prev_valid = np.ones((n_markers,), dtype=bool)

    for i in range(1, t_len):
        next_points, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray,
            frames_gray[i],
            prev_points,
            None,
            winSize=(win_size, win_size),
            maxLevel=max_level,
            criteria=criteria,
        )
        if next_points is None or status is None:
            marker_cur[i] = marker_cur[i - 1]
            valid[i] = False
        else:
            status = status.reshape(-1).astype(bool)
            cur_valid = prev_valid & status
            marker_cur[i] = marker_cur[i - 1]
            marker_cur[i, cur_valid] = next_points.reshape(-1, 2)[cur_valid]
            valid[i] = cur_valid
            prev_points = marker_cur[i].reshape(-1, 1, 2).astype(np.float32)
            prev_valid = cur_valid
        prev_gray = frames_gray[i]
    return marker_cur, valid


def clean_tracking(
    marker_ref: np.ndarray,
    marker_cur: np.ndarray,
    valid_mask: np.ndarray,
    cfg: dict,
) -> tuple[np.ndarray, np.ndarray, dict]:
    max_disp_px = float(cfg.get("max_disp_px", 30.0))
    max_frame_jump_px = float(cfg.get("max_frame_jump_px", 10.0))
    min_valid_ratio = float(cfg.get("min_valid_markers_ratio", 0.7))

    disp = marker_cur - marker_ref[None, :, :]
    disp_norm = np.linalg.norm(disp, axis=-1)
    cleaned = valid_mask.copy()
    cleaned &= disp_norm <= max_disp_px
    jump = np.zeros_like(disp_norm)
    jump[1:] = np.linalg.norm(marker_cur[1:] - marker_cur[:-1], axis=-1)
    cleaned[1:] &= jump[1:] <= max_frame_jump_px
    frame_valid_ratio = cleaned.mean(axis=1)
    discarded_frames = frame_valid_ratio < min_valid_ratio
    cleaned[discarded_frames] = False
    log = {
        "max_disp_px": max_disp_px,
        "max_frame_jump_px": max_frame_jump_px,
        "min_valid_markers_ratio": min_valid_ratio,
        "num_frames": int(len(marker_cur)),
        "num_markers": int(marker_ref.shape[0]),
        "discarded_frames": int(np.sum(discarded_frames)),
        "valid_marker_ratio_raw": float(valid_mask.mean()),
        "valid_marker_ratio_cleaned": float(cleaned.mean()),
        "max_abs_disp_px_cleaned": float(np.max(disp_norm[cleaned])) if cleaned.any() else 0.0,
    }
    return disp, cleaned, log


def process_sequence(seq_dir: Path, out_dir: Path, cfg: dict) -> int:
    image_paths = list_image_files(seq_dir)
    if len(image_paths) < 2:
        return 0
    frames = load_frame_stack(image_paths, grayscale=True)
    timestamps = np.load(seq_dir / "timestamps.npy") if (seq_dir / "timestamps.npy").exists() else np.arange(len(frames))

    marker_ref = detect_dark_markers(frames[0], cfg)
    marker_cur_raw, valid_raw = track_lk(frames, marker_ref, cfg)
    marker_disp, valid_cleaned, cleaning_log = clean_tracking(marker_ref, marker_cur_raw, valid_raw, cfg)

    ensure_dir(out_dir)
    np.save(out_dir / "marker_ref.npy", marker_ref.astype(np.float32))
    np.save(out_dir / "marker_cur.npy", marker_cur_raw.astype(np.float32))
    np.save(out_dir / "marker_disp.npy", marker_disp.astype(np.float32))
    np.save(out_dir / "valid_mask.npy", valid_cleaned.astype(bool))
    np.save(out_dir / "timestamps.npy", np.asarray(timestamps, dtype=np.float64)[: len(frames)])
    np.save(out_dir / "raw_marker_cur.npy", marker_cur_raw.astype(np.float32))
    np.save(out_dir / "raw_valid_mask.npy", valid_raw.astype(bool))
    np.save(out_dir / "discarded_frame_mask.npy", (valid_cleaned.mean(axis=1) == 0))

    tracking_meta = {
        "sequence_id": seq_dir.name,
        "tracker": "opencv_lk_dark_marker",
        "reference_frame_id": 0,
        "num_frames": int(len(frames)),
        "num_markers": int(marker_ref.shape[0]),
        "config": cfg,
        "cleaning_log": cleaning_log,
    }
    write_json(out_dir / "tracking_meta.json", tracking_meta)
    write_json(out_dir / "cleaning_log.json", cleaning_log)
    return 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Track GelSight marker points and produce displacement labels.")
    parser.add_argument("--input_frames", "--input", dest="input_frames", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--limit-sequences", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seq_dirs = sorted(p for p in args.input_frames.iterdir() if p.is_dir())
    if args.limit_sequences is not None:
        seq_dirs = seq_dirs[: args.limit_sequences]
    if not seq_dirs:
        raise SystemExit(f"no frame sequences found under {args.input_frames}")

    count = 0
    for seq_dir in tqdm(seq_dirs, desc="marker tracking", unit="seq"):
        count += process_sequence(seq_dir, ensure_dir(args.output / seq_dir.name), cfg)
    print(f"tracked markers for {count} sequences under {args.output}")


if __name__ == "__main__":
    main()
