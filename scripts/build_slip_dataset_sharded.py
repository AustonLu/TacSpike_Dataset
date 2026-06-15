from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spiketac_dataset.events import read_events_h5, select_events, voxelize_events
from spiketac_dataset.io import ensure_dir, read_json, write_json
from spiketac_dataset.split import split_sequence_ids


def load_sequence_meta(frame_dir: Path, event_dir: Path) -> dict:
    meta = {}
    for path in (frame_dir / "meta.json", event_dir / "meta.json"):
        if path.exists():
            meta.update(read_json(path))
    return meta


class SplitShardWriter:
    def __init__(self, root: Path, split: str, bins: int, height: int, width: int, samples_per_shard: int):
        self.root = ensure_dir(root / "shards" / split)
        self.split = split
        self.bins = int(bins)
        self.height = int(height)
        self.width = int(width)
        self.samples_per_shard = int(samples_per_shard)
        self.shard_index = 0
        self.offset = 0
        self.h5: h5py.File | None = None
        self.datasets: dict[str, h5py.Dataset] = {}

    def _open_next(self) -> None:
        self.close()
        path = self.root / f"shard_{self.shard_index:05d}.h5"
        self.h5 = h5py.File(path, "w")
        self.h5.attrs["format"] = "spiketac_slip_sharded_v1"
        self.h5.attrs["split"] = self.split
        self.h5.attrs["samples_per_shard"] = self.samples_per_shard
        self.datasets = {
            "voxel": self.h5.create_dataset(
                "input/event_voxel",
                shape=(self.samples_per_shard, self.bins, 2, self.height, self.width),
                maxshape=(self.samples_per_shard, self.bins, 2, self.height, self.width),
                dtype=np.float32,
                compression="gzip",
                compression_opts=4,
                chunks=(1, self.bins, 2, self.height, self.width),
            ),
            "label": self.h5.create_dataset("label/slip", shape=(self.samples_per_shard,), maxshape=(self.samples_per_shard,), chunks=True, dtype=np.int64),
            "event_count": self.h5.create_dataset("meta/event_count", shape=(self.samples_per_shard,), maxshape=(self.samples_per_shard,), chunks=True, dtype=np.int64),
            "t_start": self.h5.create_dataset("meta/t_start", shape=(self.samples_per_shard,), maxshape=(self.samples_per_shard,), chunks=True, dtype=np.float64),
            "t_end": self.h5.create_dataset("meta/t_end", shape=(self.samples_per_shard,), maxshape=(self.samples_per_shard,), chunks=True, dtype=np.float64),
            "t_label": self.h5.create_dataset("meta/t_label", shape=(self.samples_per_shard,), maxshape=(self.samples_per_shard,), chunks=True, dtype=np.float64),
            "frame_index": self.h5.create_dataset("meta/frame_index", shape=(self.samples_per_shard,), maxshape=(self.samples_per_shard,), chunks=True, dtype=np.int64),
            "sequence_id": self.h5.create_dataset(
                "meta/sequence_id",
                shape=(self.samples_per_shard,),
                maxshape=(self.samples_per_shard,),
                chunks=True,
                dtype=h5py.string_dtype(encoding="utf-8"),
            ),
            "sample_id": self.h5.create_dataset(
                "meta/sample_id",
                shape=(self.samples_per_shard,),
                maxshape=(self.samples_per_shard,),
                chunks=True,
                dtype=h5py.string_dtype(encoding="utf-8"),
            ),
        }
        self.offset = 0
        self.shard_index += 1

    def write(self, row: dict, voxel: np.ndarray) -> str:
        if self.h5 is None or self.offset >= self.samples_per_shard:
            self._open_next()
        assert self.h5 is not None
        idx = self.offset
        self.datasets["voxel"][idx] = voxel
        self.datasets["label"][idx] = int(row["label"])
        self.datasets["event_count"][idx] = int(row["event_count"])
        self.datasets["t_start"][idx] = float(row["t_start"])
        self.datasets["t_end"][idx] = float(row["t_end"])
        self.datasets["t_label"][idx] = float(row["t_label"])
        self.datasets["frame_index"][idx] = int(row["frame_index"])
        self.datasets["sequence_id"][idx] = row["sequence_id"]
        self.datasets["sample_id"][idx] = row["sample_id"]
        sample_path = f"shards/{self.split}/shard_{self.shard_index - 1:05d}.h5::{idx}"
        self.offset += 1
        return sample_path

    def close(self) -> None:
        if self.h5 is None:
            return
        if self.offset < self.samples_per_shard:
            for ds in self.datasets.values():
                ds.resize((self.offset,) + ds.shape[1:])
        self.h5.close()
        self.h5 = None
        self.datasets = {}


def ms_id(seconds: float) -> str:
    return f"{int(round(seconds * 1000.0)):06d}"


def build_sequence(
    seq_id: str,
    split: str,
    frame_dir: Path,
    event_dir: Path,
    writer: SplitShardWriter,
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

    window_s = args.window_ms / 1000.0
    stride_s = args.stride_ms / 1000.0
    last_t = -np.inf
    rows: list[dict] = []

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
        sample_id = f"tacbenchT2_{seq_id}_{ms_id(t_start)}_{ms_id(t_end)}"
        row = {
            "sample_path": "",
            "split": split,
            "sequence_id": seq_id,
            "sample_id": sample_id,
            "t_start": t_start,
            "t_end": t_end,
            "t_label": float(t_label),
            "frame_index": int(frame_idx),
            "label": int(labels[frame_idx]),
            "event_count": int(len(win_events["t"])),
        }
        row["sample_path"] = writer.write(row, voxel)
        rows.append(row)
        if args.max_samples_per_sequence and len(rows) >= args.max_samples_per_sequence:
            break
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build sharded slip-binary event-window dataset.")
    parser.add_argument("--frames", required=True, type=Path)
    parser.add_argument("--events", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--window_ms", type=float, default=50.0)
    parser.add_argument("--stride_ms", type=float, default=10.0)
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--resolution", nargs=2, type=int, default=[128, 128])
    parser.add_argument("--samples-per-shard", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-samples-per-sequence", type=int, default=None)
    args = parser.parse_args()

    output_root = ensure_dir(args.output)
    for split in ("train", "val", "test"):
        ensure_dir(output_root / "shards" / split)

    seq_ids = sorted(
        p.name
        for p in args.frames.iterdir()
        if p.is_dir()
        and (p / "timestamps.npy").exists()
        and (p / "slip_labels.npy").exists()
        and (args.events / p.name / "events.h5").exists()
    )
    if not seq_ids:
        raise SystemExit("no aligned frame/event slip sequences found")

    split_map = split_sequence_ids(seq_ids, seed=args.seed)
    first_events, first_attrs = read_events_h5(args.events / seq_ids[0] / "events.h5")
    del first_events
    height = int(first_attrs.get("height", args.resolution[0]))
    width = int(first_attrs.get("width", args.resolution[1]))
    writers = {
        split: SplitShardWriter(output_root, split, args.bins, height, width, args.samples_per_shard)
        for split in ("train", "val", "test")
    }

    rows: list[dict] = []
    try:
        for seq_id in tqdm(seq_ids, desc="build slip shards", unit="seq"):
            split = split_map[seq_id]
            rows.extend(build_sequence(seq_id, split, args.frames / seq_id, args.events / seq_id, writers[split], args))
    finally:
        for writer in writers.values():
            writer.close()

    manifest_path = output_root / "manifest.csv"
    fieldnames = [
        "sample_path",
        "split",
        "sequence_id",
        "sample_id",
        "t_start",
        "t_end",
        "t_label",
        "frame_index",
        "label",
        "event_count",
    ]
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    labels = np.asarray([row["label"] for row in rows], dtype=np.int64)
    event_counts = np.asarray([row["event_count"] for row in rows], dtype=np.int64)
    split_counts = {split: int(sum(row["split"] == split for row in rows)) for split in ("train", "val", "test")}
    summary = {
        "task": "slip_binary",
        "format": "sharded_hdf5_v1",
        "num_sequences": len(seq_ids),
        "num_samples": len(rows),
        "split_counts": split_counts,
        "num_slip_samples": int(np.sum(labels == 1)) if len(labels) else 0,
        "num_no_slip_samples": int(np.sum(labels == 0)) if len(labels) else 0,
        "class_ratio_slip": float(np.mean(labels == 1)) if len(labels) else 0.0,
        "mean_event_count_per_window": float(event_counts.mean()) if len(event_counts) else 0.0,
        "empty_window_ratio": float(np.mean(event_counts == 0)) if len(event_counts) else 0.0,
        "split_sequence_map": split_map,
        "window_ms": args.window_ms,
        "stride_ms": args.stride_ms,
        "bins": args.bins,
        "samples_per_shard": args.samples_per_shard,
    }
    write_json(output_root / "summary.json", summary)
    print(f"wrote {len(rows)} sharded slip samples from {len(seq_ids)} sequences to {output_root}")


if __name__ == "__main__":
    main()
