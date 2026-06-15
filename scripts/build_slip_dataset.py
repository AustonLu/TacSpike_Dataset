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


def load_sequence_meta(frame_dir: Path, event_dir: Path) -> dict:
    meta = {}
    for path in (frame_dir / "meta.json", event_dir / "meta.json"):
        if path.exists():
            meta.update(read_json(path))
    return meta


def build_sequence(
    seq_id: str,
    split: str,
    frame_dir: Path,
    event_dir: Path,
    output_root: Path,
    args: argparse.Namespace,
) -> list[dict]:
    timestamps = np.asarray(np.load(frame_dir / "timestamps.npy"), dtype=np.float64).reshape(-1)
    labels = np.asarray(np.load(frame_dir / "slip_labels.npy"), dtype=np.int64).reshape(-1)
    length = min(len(timestamps), len(labels))
    timestamps = timestamps[:length]
    labels = labels[:length]
    events, attrs = read_events_h5(event_dir / "events.h5")
    height = int(attrs.get("height", args.resolution[0] if args.resolution else 128))
    width = int(attrs.get("width", args.resolution[1] if args.resolution else 128))
    meta_src = load_sequence_meta(frame_dir, event_dir)

    window_s = args.window_ms / 1000.0
    stride_s = args.stride_ms / 1000.0
    last_t = -np.inf
    rows: list[dict] = []
    split_dir = ensure_dir(output_root / split)

    for frame_idx, t_label in enumerate(timestamps):
        if t_label - timestamps[0] < window_s:
            continue
        if t_label - last_t + 1e-12 < stride_s:
            continue
        last_t = float(t_label)
        t_start = float(t_label - window_s)
        t_end = float(t_label)
        win_events = select_events(events, t_start, t_end)
        voxel = voxelize_events(win_events, t_start, t_end, args.bins, height, width)
        sample_name = f"tacbenchT2_{seq_id}_{ms_id(t_start)}_{ms_id(t_end)}.h5"
        sample_path = split_dir / sample_name
        event_arrays = win_events if args.store_events else None
        sample_meta = {
            "dataset_name": "tacbench_t2",
            "sequence_id": seq_id,
            "sensor_type": meta_src.get("sensor_type", "unknown"),
            "task": "slip_binary",
            "event_source": meta_src.get("event_source", attrs.get("event_source", "synthetic_frame_diff")),
            "v2e_config_path": str(event_dir / "v2e_config.json"),
            "window_ms": float(args.window_ms),
            "stride_ms": float(args.stride_ms),
            "bins": int(args.bins),
            "representation": "event_voxel",
            "processing_version": "v0.1",
            "t_start": t_start,
            "t_end": t_end,
            "t_label": float(t_label),
            "frame_index": int(frame_idx),
        }
        write_sample(
            sample_path,
            input_arrays={"event_voxel": voxel},
            label_arrays={"slip": np.asarray(labels[frame_idx], dtype=np.int64)},
            event_arrays=event_arrays,
            meta=sample_meta,
        )
        rows.append(
            {
                "sample_path": str(sample_path.relative_to(output_root)),
                "split": split,
                "sequence_id": seq_id,
                "t_start": t_start,
                "t_end": t_end,
                "label": int(labels[frame_idx]),
                "event_count": int(len(win_events["t"])),
            }
        )
        if args.max_samples_per_sequence and len(rows) >= args.max_samples_per_sequence:
            break
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build processed slip-binary event-window dataset.")
    parser.add_argument("--frames", required=True, type=Path)
    parser.add_argument("--events", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--window_ms", type=float, default=50.0)
    parser.add_argument("--stride_ms", type=float, default=10.0)
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--resolution", nargs=2, type=int, default=[128, 128])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-samples-per-sequence", type=int, default=None)
    parser.add_argument("--store-events", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    output_root = ensure_dir(args.output)
    for split in ("train", "val", "test"):
        ensure_dir(output_root / split)

    seq_ids = sorted(
        p.name
        for p in args.frames.iterdir()
        if p.is_dir() and (p / "timestamps.npy").exists() and (p / "slip_labels.npy").exists() and (args.events / p.name / "events.h5").exists()
    )
    if not seq_ids:
        raise SystemExit("no aligned frame/event slip sequences found")
    split_map = split_sequence_ids(seq_ids, seed=args.seed)
    rows: list[dict] = []
    for seq_id in tqdm(seq_ids, desc="build slip", unit="seq"):
        rows.extend(build_sequence(seq_id, split_map[seq_id], args.frames / seq_id, args.events / seq_id, output_root, args))

    manifest_path = output_root / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sample_path", "split", "sequence_id", "t_start", "t_end", "label", "event_count"])
        writer.writeheader()
        writer.writerows(rows)

    labels = np.asarray([row["label"] for row in rows], dtype=np.int64)
    event_counts = np.asarray([row["event_count"] for row in rows], dtype=np.int64)
    summary = {
        "task": "slip_binary",
        "num_sequences": len(seq_ids),
        "num_samples": len(rows),
        "num_slip_samples": int(np.sum(labels == 1)) if len(labels) else 0,
        "num_no_slip_samples": int(np.sum(labels == 0)) if len(labels) else 0,
        "class_ratio_slip": float(np.mean(labels == 1)) if len(labels) else 0.0,
        "mean_event_count_per_window": float(event_counts.mean()) if len(event_counts) else 0.0,
        "empty_window_ratio": float(np.mean(event_counts == 0)) if len(event_counts) else 0.0,
        "split_sequence_map": split_map,
        "window_ms": args.window_ms,
        "stride_ms": args.stride_ms,
        "bins": args.bins,
    }
    write_json(output_root / "summary.json", summary)
    print(f"wrote {len(rows)} slip samples from {len(seq_ids)} sequences to {output_root}")


if __name__ == "__main__":
    main()

