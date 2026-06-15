from __future__ import annotations

import argparse
import io
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spiketac_dataset.io import ensure_dir, infer_timestamps, sanitize_id, save_image, write_json


def load_pickle(path: Path) -> Any:
    with path.open("rb") as f:
        try:
            return pickle.load(f)
        except UnicodeDecodeError:
            f.seek(0)
            return pickle.load(f, encoding="latin1")


def decode_frame(frame: Any, base_dir: Path | None = None) -> np.ndarray:
    if isinstance(frame, (bytes, bytearray)):
        with Image.open(io.BytesIO(frame)) as img:
            return np.asarray(img.convert("RGB"))
    if isinstance(frame, np.ndarray):
        arr = frame
    elif isinstance(frame, dict):
        for key in ("image", "frame", "tactile", "digit", "gelsight", "rgb"):
            if key in frame:
                return decode_frame(frame[key], base_dir=base_dir)
        raise ValueError(f"cannot find image field in frame dict keys={list(frame)[:8]}")
    elif isinstance(frame, (str, Path)):
        path = Path(frame)
        if not path.is_absolute() and base_dir is not None:
            path = base_dir / path
        with Image.open(path) as img:
            return np.asarray(img.convert("RGB"))
    else:
        arr = np.asarray(frame)

    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3, 4):
        arr = np.moveaxis(arr, 0, -1)
    if arr.ndim != 3:
        raise ValueError(f"unsupported frame shape {arr.shape}")
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=2)
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


class PickleFrameStore:
    def __init__(self, files: list[Path]):
        self.chunks: list[tuple[int, int, Path]] = []
        self._cache_path: Path | None = None
        self._cache_data: Any = None
        offset = 0
        for path in files:
            data = load_pickle(path)
            frames = self._extract_frames(data)
            length = len(frames)
            self.chunks.append((offset, offset + length, path))
            offset += length
        self.length = offset

    @staticmethod
    def _extract_frames(data: Any) -> Any:
        if isinstance(data, dict):
            for key in ("frames", "images", "data", "tactile_frames", "digit", "gelsight"):
                if key in data:
                    return data[key]
        return data

    def get(self, index: int) -> Any:
        if index < 0 or index >= self.length:
            raise IndexError(f"frame index {index} outside [0, {self.length})")
        for start, end, path in self.chunks:
            if start <= index < end:
                if self._cache_path != path:
                    self._cache_data = self._extract_frames(load_pickle(path))
                    self._cache_path = path
                return self._cache_data[index - start]
        raise IndexError(index)


def infer_sensor_type(files: list[Path], fallback: str) -> str:
    names = " ".join(p.name.lower() for p in files)
    if "digit" in names:
        return "DIGIT"
    if "gelsight" in names:
        return "GelSight"
    return fallback


def get_first_present(mapping: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in mapping:
            return mapping[key]
    return None


def iter_force_slip_trajectories(payload: Any):
    if isinstance(payload, dict) and "trajectories" in payload:
        payload = payload["trajectories"]
    if isinstance(payload, dict):
        for key, value in payload.items():
            if isinstance(value, dict):
                yield str(key), value
    elif isinstance(payload, list):
        for idx, value in enumerate(payload):
            if isinstance(value, dict):
                yield f"traj{idx:06d}", value


def write_trajectory(
    sequence_dir: Path,
    store: PickleFrameStore,
    indexes: np.ndarray,
    labels: np.ndarray,
    force: np.ndarray | None,
    fps: float,
    resize: tuple[int, int] | None,
    sensor_type: str,
    source: dict[str, Any],
    drop_first: int,
) -> int:
    indexes = np.asarray(indexes, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    if force is not None:
        force = np.asarray(force)
    if drop_first > 0:
        indexes = indexes[drop_first:]
        labels = labels[drop_first:]
        if force is not None:
            force = force[drop_first:]

    length = min(len(indexes), len(labels), len(force) if force is not None else len(labels))
    indexes = indexes[:length]
    labels = labels[:length]
    if force is not None:
        force = force[:length]
    if length == 0:
        return 0
    unique_labels = set(np.unique(labels).astype(int).tolist())
    if not unique_labels <= {0, 1}:
        raise ValueError(f"{sequence_dir.name}: slip labels must be 0/1, got {sorted(unique_labels)}")

    ensure_dir(sequence_dir)
    for out_idx, frame_index in enumerate(indexes):
        frame = decode_frame(store.get(int(frame_index)), base_dir=source.get("group_dir"))
        save_image(sequence_dir / f"{out_idx:06d}.png", frame, size_hw=resize)

    timestamps = infer_timestamps(length, fps)
    np.save(sequence_dir / "timestamps.npy", timestamps)
    np.save(sequence_dir / "slip_labels.npy", labels.astype(np.int64))
    if force is not None:
        np.save(sequence_dir / "force.npy", force)

    meta = {
        "dataset_name": "tacbench_t2",
        "sequence_id": sequence_dir.name,
        "sensor_type": sensor_type,
        "num_frames": int(length),
        "fps": float(fps),
        "source": {k: str(v) for k, v in source.items()},
        "resize_hw": list(resize) if resize else None,
        "label_counts": {
            "no_slip": int(np.sum(labels == 0)),
            "slip": int(np.sum(labels == 1)),
        },
    }
    write_json(sequence_dir / "meta.json", meta)
    return 1


def extract_from_force_slip_group(args: argparse.Namespace, group_dir: Path, output_root: Path) -> int:
    slip_path = group_dir / "dataset_slip_forces.pkl"
    payload = load_pickle(slip_path)
    frame_files = sorted(
        p
        for p in group_dir.glob("dataset_*.pkl")
        if p.name != "dataset_slip_forces.pkl" and "force" not in p.name.lower() and "slip" not in p.name.lower()
    )
    if args.sensor_type.lower() != "auto":
        frame_files = [p for p in frame_files if args.sensor_type.lower() in p.name.lower()] or frame_files
    if not frame_files:
        raise FileNotFoundError(f"no frame pickle files found next to {slip_path}")

    store = PickleFrameStore(frame_files)
    sensor_type = args.sensor_type if args.sensor_type.lower() != "auto" else infer_sensor_type(frame_files, "unknown")
    group_id = sanitize_id(str(group_dir.relative_to(args.input)) if group_dir != args.input else "tacbench_t2")
    count = 0

    for traj_key, traj in tqdm(list(iter_force_slip_trajectories(payload)), desc=f"{group_id}", unit="traj"):
        indexes = get_first_present(traj, ("indexes", "indices", "frame_indexes", "frame_indices"))
        labels = get_first_present(traj, ("slip_label", "slip_labels", "labels", "y"))
        force = get_first_present(traj, ("forces", "force"))
        if indexes is None or labels is None:
            continue
        sequence_id = sanitize_id(f"{group_id}_{traj_key}")
        if args.limit_sequences is not None and count >= args.limit_sequences:
            break
        count += write_trajectory(
            output_root / sequence_id,
            store=store,
            indexes=np.asarray(indexes),
            labels=np.asarray(labels),
            force=np.asarray(force) if force is not None else None,
            fps=args.fps,
            resize=tuple(args.resize) if args.resize else None,
            sensor_type=sensor_type,
            source={"group_dir": group_dir, "slip_file": slip_path, "frame_files": [str(p) for p in frame_files]},
            drop_first=args.drop_first,
        )
    return count


def extract_from_generic_pickle(args: argparse.Namespace, path: Path, output_root: Path) -> int:
    payload = load_pickle(path)
    candidates = payload if isinstance(payload, list) else payload.values() if isinstance(payload, dict) else []
    count = 0
    for idx, item in enumerate(candidates):
        if not isinstance(item, dict):
            continue
        frames = get_first_present(item, ("frames", "images", "tactile_frames"))
        labels = get_first_present(item, ("slip_labels", "slip_label", "labels", "y"))
        if frames is None or labels is None:
            continue
        sequence_id = sanitize_id(item.get("sequence_id", f"{path.stem}_{idx:06d}"))
        if args.limit_sequences is not None and count >= args.limit_sequences:
            break
        labels = np.asarray(labels, dtype=np.int64).reshape(-1)
        length = min(len(frames), len(labels))
        sequence_dir = output_root / sequence_id
        ensure_dir(sequence_dir)
        for frame_idx in range(length):
            save_image(
                sequence_dir / f"{frame_idx:06d}.png",
                decode_frame(frames[frame_idx], base_dir=path.parent),
                size_hw=tuple(args.resize) if args.resize else None,
            )
        timestamps = np.asarray(item.get("timestamps", infer_timestamps(length, args.fps)), dtype=np.float64)[:length]
        np.save(sequence_dir / "timestamps.npy", timestamps)
        np.save(sequence_dir / "slip_labels.npy", labels[:length])
        if "force" in item and item["force"] is not None:
            np.save(sequence_dir / "force.npy", np.asarray(item["force"])[:length])
        write_json(
            sequence_dir / "meta.json",
            {
                "dataset_name": "tacbench_t2",
                "sequence_id": sequence_id,
                "sensor_type": item.get("sensor_type", args.sensor_type),
                "num_frames": int(length),
                "source": str(path),
                "resize_hw": list(args.resize) if args.resize else None,
            },
        )
        count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract TacBench/Sparsh force-slip trajectories to frame sequences.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resize", nargs=2, type=int, metavar=("H", "W"), default=[128, 128])
    parser.add_argument("--fps", type=float, default=30.0, help="Used when raw timestamps are absent.")
    parser.add_argument("--sensor-type", default="auto", help="auto, digit, gelsight, or a custom string.")
    parser.add_argument("--drop-first", type=int, default=0, help="Optionally drop first frames in each trajectory.")
    parser.add_argument("--limit-sequences", type=int, default=None)
    args = parser.parse_args()

    args.input = args.input.resolve()
    output_root = ensure_dir(args.output)

    groups = sorted(p.parent for p in args.input.rglob("dataset_slip_forces.pkl"))
    total = 0
    if groups:
        for group_dir in groups:
            total += extract_from_force_slip_group(args, group_dir, output_root)
    else:
        for pkl_path in sorted(args.input.rglob("*.pkl")):
            total += extract_from_generic_pickle(args, pkl_path, output_root)

    if total == 0:
        raise SystemExit(f"no trajectories extracted from {args.input}")
    print(f"extracted {total} TacBench trajectories to {output_root}")


if __name__ == "__main__":
    main()

