from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spiketac_dataset.config import load_config
from spiketac_dataset.events import events_from_frame_dir, write_events_h5
from spiketac_dataset.io import ensure_dir, infer_timestamps, list_image_files, read_json, write_json


def copy_if_exists(src: Path, dst: Path) -> None:
    if src.exists():
        shutil.copy2(src, dst)


def process_sequence(seq_dir: Path, out_dir: Path, cfg: dict, fps: float) -> int:
    image_paths = list_image_files(seq_dir)
    if len(image_paths) < 2:
        return 0
    timestamps_path = seq_dir / "timestamps.npy"
    if timestamps_path.exists():
        timestamps = np.asarray(np.load(timestamps_path), dtype=np.float64).reshape(-1)
    else:
        timestamps = infer_timestamps(len(image_paths), fps)
    length = min(len(image_paths), len(timestamps))
    if length < 2:
        return 0
    if length != len(image_paths):
        timestamps = timestamps[:length]

    ensure_dir(out_dir)
    events, (height, width) = events_from_frame_dir(
        seq_dir,
        timestamps,
        pos_thres=float(cfg.get("pos_thres", 0.2)),
        neg_thres=float(cfg.get("neg_thres", 0.2)),
        max_events_per_pixel=int(cfg.get("max_events_per_pixel", 1)),
    )
    write_events_h5(
        out_dir / "events.h5",
        events,
        height=height,
        width=width,
        attrs={
            "event_source": cfg.get("backend", "synthetic_frame_diff"),
            "sequence_id": seq_dir.name,
            "num_input_frames": int(length),
        },
    )
    np.save(out_dir / "timestamps.npy", timestamps)
    copy_if_exists(seq_dir / "slip_labels.npy", out_dir / "slip_labels.npy")
    copy_if_exists(seq_dir / "force.npy", out_dir / "force.npy")
    if (seq_dir / "meta.json").exists():
        meta = read_json(seq_dir / "meta.json")
    else:
        meta = {}
    meta.update(
        {
            "sequence_id": seq_dir.name,
            "events_file": "events.h5",
            "event_source": cfg.get("backend", "synthetic_frame_diff"),
            "num_events": int(len(events["t"])),
        }
    )
    write_json(out_dir / "meta.json", meta)
    write_json(out_dir / "v2e_config.json", cfg)
    return 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-generate synthetic events from extracted frame sequences.")
    parser.add_argument("--input_frames", required=True, type=Path)
    parser.add_argument("--output_events", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--limit-sequences", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg.setdefault("backend", "synthetic_frame_diff")
    seq_dirs = sorted(p for p in args.input_frames.iterdir() if p.is_dir())
    if args.limit_sequences is not None:
        seq_dirs = seq_dirs[: args.limit_sequences]
    if not seq_dirs:
        raise SystemExit(f"no frame sequences found under {args.input_frames}")

    count = 0
    for seq_dir in tqdm(seq_dirs, desc="event conversion", unit="seq"):
        count += process_sequence(seq_dir, ensure_dir(args.output_events / seq_dir.name), cfg, args.fps)
    print(f"converted {count} sequences to event HDF5 under {args.output_events}")


if __name__ == "__main__":
    main()

