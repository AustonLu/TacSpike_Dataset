from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spiketac_dataset.events import read_events_h5, select_events, voxelize_events
from spiketac_dataset.h5 import write_sample
from spiketac_dataset.io import ensure_dir, read_json, write_json
from spiketac_dataset.split import split_sequence_ids


def ms_id(seconds: float) -> str:
    return f"{int(round(seconds * 1000.0)):06d}"


def load_meta(frame_dir: Path, event_dir: Path, tracking_dir: Path) -> dict:
    meta = {}
    for path in (frame_dir / "meta.json", event_dir / "meta.json", tracking_dir / "tracking_meta.json"):
        if path.exists():
            meta.update(read_json(path))
    return meta


def build_sequence(
    seq_id: str,
    split: str,
    frame_dir: Path,
    event_dir: Path,
    tracking_dir: Path,
    output_root: Path,
    args: argparse.Namespace,
) -> list[dict]:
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

    events, attrs = read_events_h5(event_dir / "events.h5")
    height = int(attrs.get("height", args.resolution[0] if args.resolution else 128))
    width = int(attrs.get("width", args.resolution[1] if args.resolution else 128))
    meta_src = load_meta(frame_dir, event_dir, tracking_dir)

    window_s = args.window_ms / 1000.0
    stride_s = args.stride_ms / 1000.0
    k_s = (args.k_ms if args.k_ms is not None else args.window_ms) / 1000.0
    last_t = -np.inf
    rows: list[dict] = []
    split_dir = ensure_dir(output_root / split)

    for frame_idx, t_label in enumerate(timestamps):
        if t_label - timestamps[0] < max(window_s, k_s):
            continue
        if t_label - last_t + 1e-12 < stride_s:
            continue
        prev_idx = int(np.searchsorted(timestamps, t_label - k_s, side="right") - 1)
        if prev_idx < 0:
            continue
        label_valid = valid_mask[frame_idx] & valid_mask[prev_idx]
        if float(label_valid.mean()) < args.min_valid_markers_ratio:
            continue
        last_t = float(t_label)
        t_start = float(t_label - window_s)
        t_end = float(t_label)
        win_events = select_events(events, t_start, t_end)
        voxel = voxelize_events(win_events, t_start, t_end, args.bins, height, width)
        disp_abs = marker_disp[frame_idx]
        disp_inc = marker_disp[frame_idx] - marker_disp[prev_idx]
        sample_name = f"touchgo_{seq_id}_{ms_id(t_start)}_{ms_id(t_end)}.h5"
        sample_path = split_dir / sample_name
        sample_meta = {
            "dataset_name": "touch_and_go",
            "sequence_id": seq_id,
            "sensor_type": "GelSight",
            "task": "marker_displacement",
            "event_source": meta_src.get("event_source", attrs.get("event_source", "synthetic_frame_diff")),
            "v2e_config_path": str(event_dir / "v2e_config.json"),
            "window_ms": float(args.window_ms),
            "stride_ms": float(args.stride_ms),
            "k_ms": float(args.k_ms if args.k_ms is not None else args.window_ms),
            "bins": int(args.bins),
            "representation": "event_voxel",
            "processing_version": "v0.1",
            "t_start": t_start,
            "t_end": t_end,
            "t_label": float(t_label),
            "frame_index": int(frame_idx),
            "prev_frame_index": int(prev_idx),
            "reference_frame_id": int(meta_src.get("reference_frame_id", 0)),
        }
        write_sample(
            sample_path,
            input_arrays={"event_voxel": voxel},
            label_arrays={
                "marker_disp_abs": disp_abs,
                "marker_disp_inc": disp_inc,
                "valid_mask": label_valid.astype(bool),
                "marker_ref": marker_ref,
                "marker_cur": marker_cur[frame_idx],
            },
            event_arrays=win_events if args.store_events else None,
            meta=sample_meta,
        )
        rows.append(
            {
                "sample_path": str(sample_path.relative_to(output_root)),
                "split": split,
                "sequence_id": seq_id,
                "t_start": t_start,
                "t_end": t_end,
                "frame_index": int(frame_idx),
                "prev_frame_index": int(prev_idx),
                "valid_marker_ratio": float(label_valid.mean()),
                "event_count": int(len(win_events["t"])),
                "mean_inc_epe": float(np.linalg.norm(disp_inc[label_valid], axis=-1).mean()) if label_valid.any() else 0.0,
            }
        )
        if args.max_samples_per_sequence and len(rows) >= args.max_samples_per_sequence:
            break
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build processed marker-displacement event-window dataset.")
    parser.add_argument("--frames", required=True, type=Path)
    parser.add_argument("--events", required=True, type=Path)
    parser.add_argument("--tracking", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--window_ms", type=float, default=50.0)
    parser.add_argument("--stride_ms", type=float, default=10.0)
    parser.add_argument("--k_ms", type=float, default=None)
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--resolution", nargs=2, type=int, default=[128, 128])
    parser.add_argument("--target", choices=["incremental", "absolute"], default="incremental")
    parser.add_argument("--min-valid-markers-ratio", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-samples-per-sequence", type=int, default=None)
    parser.add_argument("--store-events", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    output_root = ensure_dir(args.output)
    for split in ("train", "val", "test"):
        ensure_dir(output_root / split)

    seq_ids = sorted(
        p.name
        for p in args.tracking.iterdir()
        if p.is_dir()
        and (p / "marker_ref.npy").exists()
        and (p / "marker_cur.npy").exists()
        and (p / "marker_disp.npy").exists()
        and (p / "valid_mask.npy").exists()
        and (args.events / p.name / "events.h5").exists()
    )
    if not seq_ids:
        raise SystemExit("no aligned frame/event/tracking marker sequences found")
    split_map = split_sequence_ids(seq_ids, seed=args.seed)
    rows: list[dict] = []
    for seq_id in tqdm(seq_ids, desc="build marker", unit="seq"):
        rows.extend(build_sequence(seq_id, split_map[seq_id], args.frames / seq_id, args.events / seq_id, args.tracking / seq_id, output_root, args))

    fieldnames = [
        "sample_path",
        "split",
        "sequence_id",
        "t_start",
        "t_end",
        "frame_index",
        "prev_frame_index",
        "valid_marker_ratio",
        "event_count",
        "mean_inc_epe",
    ]
    with (output_root / "manifest.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    event_counts = np.asarray([row["event_count"] for row in rows], dtype=np.int64)
    valid_ratios = np.asarray([row["valid_marker_ratio"] for row in rows], dtype=np.float32)
    epe = np.asarray([row["mean_inc_epe"] for row in rows], dtype=np.float32)
    summary = {
        "task": "marker_displacement",
        "num_sequences": len(seq_ids),
        "num_samples": len(rows),
        "mean_event_count_per_window": float(event_counts.mean()) if len(event_counts) else 0.0,
        "empty_window_ratio": float(np.mean(event_counts == 0)) if len(event_counts) else 0.0,
        "mean_valid_marker_ratio": float(valid_ratios.mean()) if len(valid_ratios) else 0.0,
        "mean_incremental_epe_px": float(epe.mean()) if len(epe) else 0.0,
        "split_sequence_map": split_map,
        "window_ms": args.window_ms,
        "stride_ms": args.stride_ms,
        "k_ms": args.k_ms if args.k_ms is not None else args.window_ms,
        "bins": args.bins,
        "target": args.target,
    }
    write_json(output_root / "summary.json", summary)
    print(f"wrote {len(rows)} marker samples from {len(seq_ids)} sequences to {output_root}")


if __name__ == "__main__":
    main()

