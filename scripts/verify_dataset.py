from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spiketac_dataset.h5 import list_sample_refs
from spiketac_dataset.io import write_json


def sample_paths(root: Path) -> dict[str, list[Path]]:
    return {split: sorted((root / split).glob("*.h5")) for split in ("train", "val", "test")}


def sequence_paths(root: Path) -> dict[str, list[Path]]:
    return {split: sorted((root / "sequences" / split).glob("*.h5")) for split in ("train", "val", "test")}


def sample_refs(root: Path, max_samples: int | None = None) -> dict:
    refs_by_split = {}
    remaining = max_samples
    for split in ("train", "val", "test"):
        refs = list_sample_refs(root, split, remaining)
        refs_by_split[split] = refs
        if remaining is not None:
            remaining -= len(refs)
            if remaining <= 0:
                remaining = 0
    return refs_by_split


def read_sequence_id(h5: h5py.File) -> str:
    value = h5["meta"].attrs.get("sequence_id", "")
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def check_sequence_leakage(paths_by_split: dict[str, list[Path]]) -> dict:
    seq_to_splits: dict[str, set[str]] = defaultdict(set)
    for split, paths in paths_by_split.items():
        for path in paths:
            with h5py.File(path, "r") as h5:
                seq_to_splits[read_sequence_id(h5)].add(split)
    leaks = {seq: sorted(splits) for seq, splits in seq_to_splits.items() if len(splits) > 1}
    return {
        "num_sequences": len(seq_to_splits),
        "sequence_leakage": leaks,
        "has_sequence_leakage": bool(leaks),
    }


def verify_slip(root: Path, max_samples: int | None) -> dict:
    if (root / "sequences").exists():
        return verify_slip_sequences(root, max_samples)
    shard_root = root / "shards"
    if shard_root.exists():
        return verify_slip_sharded(root, max_samples)
    refs_by_split = sample_refs(root, max_samples)
    all_refs = [ref for refs in refs_by_split.values() for ref in refs]
    labels: list[int] = []
    event_counts: list[int] = []
    voxel_shapes = Counter()
    seq_to_splits: dict[str, set[str]] = defaultdict(set)
    for split, refs in refs_by_split.items():
        for ref in refs:
            with h5py.File(ref.path, "r") as h5:
                idx = ref.index
                if idx is None:
                    if "input/event_voxel" not in h5:
                        raise AssertionError(f"missing input/event_voxel in {ref.path}")
                    voxel = h5["input/event_voxel"]
                    voxel_shapes[str(tuple(voxel.shape))] += 1
                    label = int(h5["label/slip"][()])
                    event_count = int(h5["events/t"].shape[0]) if "events/t" in h5 else int(np.sum(voxel[()]))
                    sequence_id = read_sequence_id(h5)
                else:
                    if "input/event_voxel" not in h5:
                        raise AssertionError(f"missing input/event_voxel in {ref.path}")
                    voxel = h5["input/event_voxel"]
                    voxel_shapes[str(tuple(voxel.shape[1:]))] += 1
                    label = int(h5["label/slip"][idx])
                    event_count = int(h5["meta/event_count"][idx]) if "meta/event_count" in h5 else int(np.sum(voxel[idx]))
                    value = h5["meta/sequence_id"][idx]
                    sequence_id = value.decode("utf-8") if isinstance(value, bytes) else str(value)
                if label not in (0, 1):
                    raise AssertionError(f"invalid slip label {label} in {ref.display()}")
                labels.append(label)
                event_counts.append(event_count)
                seq_to_splits[sequence_id].add(split)
    leaks = {seq: sorted(splits) for seq, splits in seq_to_splits.items() if len(splits) > 1}
    total_by_split = {split: len(list_sample_refs(root, split, None)) for split in ("train", "val", "test")}
    labels_arr = np.asarray(labels, dtype=np.int64)
    counts_arr = np.asarray(event_counts, dtype=np.int64)
    report = {
        "task": "slip_binary",
        "num_samples_checked": len(all_refs),
        "num_samples_total": sum(total_by_split.values()),
        "split_counts": total_by_split,
        "num_slip_samples_checked": int(np.sum(labels_arr == 1)) if len(labels_arr) else 0,
        "num_no_slip_samples_checked": int(np.sum(labels_arr == 0)) if len(labels_arr) else 0,
        "class_ratio_slip_checked": float(np.mean(labels_arr == 1)) if len(labels_arr) else 0.0,
        "mean_event_count_checked": float(counts_arr.mean()) if len(counts_arr) else 0.0,
        "empty_window_ratio_checked": float(np.mean(counts_arr == 0)) if len(counts_arr) else 0.0,
        "voxel_shapes": dict(voxel_shapes),
        "num_sequences": len(seq_to_splits),
        "sequence_leakage": leaks,
        "has_sequence_leakage": bool(leaks),
    }
    return report


def verify_slip_sharded(root: Path, max_samples: int | None) -> dict:
    labels: list[np.ndarray] = []
    event_counts: list[np.ndarray] = []
    voxel_shapes = Counter()
    seq_to_splits: dict[str, set[str]] = defaultdict(set)
    split_counts: dict[str, int] = {}
    checked = 0

    for split in ("train", "val", "test"):
        split_total = 0
        for path in sorted((root / "shards" / split).glob("*.h5")):
            with h5py.File(path, "r") as h5:
                n_total = int(h5["label/slip"].shape[0])
                split_total += n_total
                if max_samples is not None and checked >= max_samples:
                    continue
                n = n_total if max_samples is None else min(n_total, max_samples - checked)
                if n <= 0:
                    continue
                voxel = h5["input/event_voxel"]
                voxel_shapes[str(tuple(voxel.shape[1:]))] += n
                label = h5["label/slip"][:n].astype(np.int64)
                if not np.isin(label, [0, 1]).all():
                    raise AssertionError(f"invalid slip label in {path}")
                labels.append(label)
                event_counts.append(h5["meta/event_count"][:n].astype(np.int64))
                seq_values = h5["meta/sequence_id"][:n]
                for value in seq_values:
                    seq = value.decode("utf-8") if isinstance(value, bytes) else str(value)
                    seq_to_splits[seq].add(split)
                checked += n
        split_counts[split] = split_total

    labels_arr = np.concatenate(labels) if labels else np.empty((0,), dtype=np.int64)
    counts_arr = np.concatenate(event_counts) if event_counts else np.empty((0,), dtype=np.int64)
    leaks = {seq: sorted(splits) for seq, splits in seq_to_splits.items() if len(splits) > 1}
    return {
        "task": "slip_binary",
        "format": "sharded_hdf5_v1",
        "num_samples_checked": int(len(labels_arr)),
        "num_samples_total": int(sum(split_counts.values())),
        "split_counts": split_counts,
        "num_slip_samples_checked": int(np.sum(labels_arr == 1)) if len(labels_arr) else 0,
        "num_no_slip_samples_checked": int(np.sum(labels_arr == 0)) if len(labels_arr) else 0,
        "class_ratio_slip_checked": float(np.mean(labels_arr == 1)) if len(labels_arr) else 0.0,
        "mean_event_count_checked": float(counts_arr.mean()) if len(counts_arr) else 0.0,
        "empty_window_ratio_checked": float(np.mean(counts_arr == 0)) if len(counts_arr) else 0.0,
        "voxel_shapes": dict(voxel_shapes),
        "num_sequences": len(seq_to_splits),
        "sequence_leakage": leaks,
        "has_sequence_leakage": bool(leaks),
    }


def verify_slip_sequences(root: Path, max_samples: int | None) -> dict:
    paths_by_split = sequence_paths(root)
    split_counts: dict[str, int] = {}
    seq_to_splits: dict[str, set[str]] = defaultdict(set)
    voxel_shapes = Counter()
    window_ms_values = Counter()
    stride_ms_values = Counter()
    checked = 0
    checked_slip = 0
    checked_no_slip = 0
    checked_event_sum = 0
    checked_empty = 0
    total_slip = 0
    total_no_slip = 0
    total_event_sum = 0
    total_empty = 0

    for split, paths in paths_by_split.items():
        split_total = 0
        for path in paths:
            with h5py.File(path, "r") as h5:
                if h5.attrs.get("format", "") != "spiketac_sequence_1khz_v1":
                    raise AssertionError(f"unsupported sequence format in {path}")
                for key in ("events/t", "events/x", "events/y", "events/p", "windows/t_start", "windows/t_end", "windows/t_label", "windows/event_count", "label/slip"):
                    if key not in h5:
                        raise AssertionError(f"missing {key} in {path}")
                labels = h5["label/slip"][:].astype(np.int64)
                event_counts = h5["windows/event_count"][:].astype(np.int64)
                if labels.shape[0] != event_counts.shape[0]:
                    raise AssertionError(f"label/event_count length mismatch in {path}")
                if not np.isin(labels, [0, 1]).all():
                    raise AssertionError(f"invalid slip label in {path}")
                n_total = int(labels.shape[0])
                split_total += n_total
                seq = str(h5.attrs.get("sequence_id", path.stem))
                seq_to_splits[seq].add(split)
                voxel_shapes[str((int(h5.attrs.get("bins", 0)), 2, int(h5.attrs.get("height", 0)), int(h5.attrs.get("width", 0))))] += n_total
                window_ms_values[str(float(h5.attrs.get("window_ms", 0.0)))] += 1
                stride_ms_values[str(float(h5.attrs.get("stride_ms", 0.0)))] += 1
                total_slip += int(np.sum(labels == 1))
                total_no_slip += int(np.sum(labels == 0))
                total_event_sum += int(event_counts.sum())
                total_empty += int(np.sum(event_counts == 0))

                if max_samples is None:
                    take = n_total
                elif checked >= max_samples:
                    take = 0
                else:
                    take = min(n_total, max_samples - checked)
                if take > 0:
                    label_take = labels[:take]
                    count_take = event_counts[:take]
                    checked_slip += int(np.sum(label_take == 1))
                    checked_no_slip += int(np.sum(label_take == 0))
                    checked_event_sum += int(count_take.sum())
                    checked_empty += int(np.sum(count_take == 0))
                    checked += int(take)
        split_counts[split] = split_total

    total = int(sum(split_counts.values()))
    leaks = {seq: sorted(splits) for seq, splits in seq_to_splits.items() if len(splits) > 1}
    return {
        "task": "slip_binary",
        "format": "sequence_hdf5_1khz_v1",
        "num_samples_checked": int(checked),
        "num_samples_total": total,
        "split_counts": split_counts,
        "num_slip_samples_checked": checked_slip,
        "num_no_slip_samples_checked": checked_no_slip,
        "class_ratio_slip_checked": checked_slip / max(1, checked),
        "num_slip_samples_total": total_slip,
        "num_no_slip_samples_total": total_no_slip,
        "class_ratio_slip_total": total_slip / max(1, total),
        "mean_event_count_checked": checked_event_sum / max(1, checked),
        "empty_window_ratio_checked": checked_empty / max(1, checked),
        "mean_event_count_total": total_event_sum / max(1, total),
        "empty_window_ratio_total": total_empty / max(1, total),
        "voxel_shapes": dict(voxel_shapes),
        "window_ms_values": dict(window_ms_values),
        "stride_ms_values": dict(stride_ms_values),
        "num_sequences": len(seq_to_splits),
        "sequence_leakage": leaks,
        "has_sequence_leakage": bool(leaks),
    }


def verify_marker(root: Path, max_samples: int | None) -> dict:
    if (root / "sequences").exists():
        return verify_marker_sequences(root, max_samples)
    paths_by_split = sample_paths(root)
    all_paths = [p for paths in paths_by_split.values() for p in paths]
    if max_samples is not None:
        all_paths = all_paths[:max_samples]
    event_counts: list[int] = []
    valid_ratios: list[float] = []
    epe_values: list[float] = []
    marker_counts = Counter()
    voxel_shapes = Counter()
    for path in all_paths:
        with h5py.File(path, "r") as h5:
            required = [
                "input/event_voxel",
                "label/marker_disp_abs",
                "label/marker_disp_inc",
                "label/valid_mask",
                "label/marker_ref",
                "label/marker_cur",
            ]
            for key in required:
                if key not in h5:
                    raise AssertionError(f"missing {key} in {path}")
            voxel = h5["input/event_voxel"]
            voxel_shapes[str(tuple(voxel.shape))] += 1
            disp_inc = h5["label/marker_disp_inc"][:]
            valid = h5["label/valid_mask"][:].astype(bool)
            if disp_inc.ndim != 2 or disp_inc.shape[1] != 2:
                raise AssertionError(f"invalid marker displacement shape {disp_inc.shape} in {path}")
            if valid.shape[0] != disp_inc.shape[0]:
                raise AssertionError(f"valid_mask/disp length mismatch in {path}")
            marker_counts[str(disp_inc.shape[0])] += 1
            valid_ratios.append(float(valid.mean()))
            if valid.any():
                epe_values.append(float(np.linalg.norm(disp_inc[valid], axis=-1).mean()))
            event_counts.append(int(h5["events/t"].shape[0]) if "events/t" in h5 else int(np.sum(voxel[()])))
    counts_arr = np.asarray(event_counts, dtype=np.int64)
    valid_arr = np.asarray(valid_ratios, dtype=np.float32)
    epe_arr = np.asarray(epe_values, dtype=np.float32)
    report = {
        "task": "marker_displacement",
        "num_samples_checked": len(all_paths),
        "num_samples_total": sum(len(v) for v in paths_by_split.values()),
        "split_counts": {split: len(paths) for split, paths in paths_by_split.items()},
        "mean_event_count_checked": float(counts_arr.mean()) if len(counts_arr) else 0.0,
        "empty_window_ratio_checked": float(np.mean(counts_arr == 0)) if len(counts_arr) else 0.0,
        "mean_valid_marker_ratio_checked": float(valid_arr.mean()) if len(valid_arr) else 0.0,
        "zero_motion_baseline_epe_px_checked": float(epe_arr.mean()) if len(epe_arr) else 0.0,
        "marker_count_values": dict(marker_counts),
        "voxel_shapes": dict(voxel_shapes),
    }
    report.update(check_sequence_leakage(paths_by_split))
    return report


def verify_marker_sequences(root: Path, max_samples: int | None) -> dict:
    paths_by_split = sequence_paths(root)
    split_counts: dict[str, int] = {}
    seq_to_splits: dict[str, set[str]] = defaultdict(set)
    marker_counts = Counter()
    voxel_shapes = Counter()
    window_ms_values = Counter()
    stride_ms_values = Counter()
    checked = 0
    checked_event_sum = 0
    checked_empty = 0
    checked_valid_sum = 0.0
    checked_epe_sum = 0.0
    total_event_sum = 0
    total_empty = 0
    total_valid_sum = 0.0
    total_epe_sum = 0.0

    for split, paths in paths_by_split.items():
        split_total = 0
        for path in paths:
            with h5py.File(path, "r") as h5:
                if h5.attrs.get("format", "") != "spiketac_sequence_1khz_v1":
                    raise AssertionError(f"unsupported sequence format in {path}")
                required = [
                    "events/t",
                    "events/x",
                    "events/y",
                    "events/p",
                    "windows/t_start",
                    "windows/t_end",
                    "windows/t_label",
                    "windows/event_count",
                    "label/marker_disp_abs",
                    "label/marker_disp_inc",
                    "label/valid_mask",
                    "label/marker_ref",
                    "label/marker_cur",
                ]
                for key in required:
                    if key not in h5:
                        raise AssertionError(f"missing {key} in {path}")
                disp_inc = h5["label/marker_disp_inc"][:].astype(np.float32)
                valid = h5["label/valid_mask"][:].astype(bool)
                event_counts = h5["windows/event_count"][:].astype(np.int64)
                if disp_inc.ndim != 3 or disp_inc.shape[2] != 2:
                    raise AssertionError(f"invalid marker displacement shape {disp_inc.shape} in {path}")
                if valid.shape != disp_inc.shape[:2]:
                    raise AssertionError(f"valid_mask/disp shape mismatch in {path}")
                if event_counts.shape[0] != disp_inc.shape[0]:
                    raise AssertionError(f"event_count/disp length mismatch in {path}")
                n_total = int(disp_inc.shape[0])
                split_total += n_total
                seq = str(h5.attrs.get("sequence_id", path.stem))
                seq_to_splits[seq].add(split)
                marker_counts[str(int(disp_inc.shape[1]))] += n_total
                voxel_shapes[str((int(h5.attrs.get("bins", 0)), 2, int(h5.attrs.get("height", 0)), int(h5.attrs.get("width", 0))))] += n_total
                window_ms_values[str(float(h5.attrs.get("window_ms", 0.0)))] += 1
                stride_ms_values[str(float(h5.attrs.get("stride_ms", 0.0)))] += 1

                valid_ratio = valid.mean(axis=1)
                epe = np.linalg.norm(disp_inc, axis=-1)
                epe = np.where(valid, epe, np.nan)
                epe = np.nan_to_num(np.nanmean(epe, axis=1), nan=0.0)
                total_event_sum += int(event_counts.sum())
                total_empty += int(np.sum(event_counts == 0))
                total_valid_sum += float(valid_ratio.sum())
                total_epe_sum += float(epe.sum())

                if max_samples is None:
                    take = n_total
                elif checked >= max_samples:
                    take = 0
                else:
                    take = min(n_total, max_samples - checked)
                if take > 0:
                    checked_event_sum += int(event_counts[:take].sum())
                    checked_empty += int(np.sum(event_counts[:take] == 0))
                    checked_valid_sum += float(valid_ratio[:take].sum())
                    checked_epe_sum += float(epe[:take].sum())
                    checked += int(take)
        split_counts[split] = split_total

    total = int(sum(split_counts.values()))
    leaks = {seq: sorted(splits) for seq, splits in seq_to_splits.items() if len(splits) > 1}
    return {
        "task": "marker_displacement",
        "format": "sequence_hdf5_1khz_v1",
        "num_samples_checked": int(checked),
        "num_samples_total": total,
        "split_counts": split_counts,
        "mean_event_count_checked": checked_event_sum / max(1, checked),
        "empty_window_ratio_checked": checked_empty / max(1, checked),
        "mean_valid_marker_ratio_checked": checked_valid_sum / max(1, checked),
        "zero_motion_baseline_epe_px_checked": checked_epe_sum / max(1, checked),
        "mean_event_count_total": total_event_sum / max(1, total),
        "empty_window_ratio_total": total_empty / max(1, total),
        "mean_valid_marker_ratio_total": total_valid_sum / max(1, total),
        "zero_motion_baseline_epe_px_total": total_epe_sum / max(1, total),
        "marker_count_values": dict(marker_counts),
        "voxel_shapes": dict(voxel_shapes),
        "window_ms_values": dict(window_ms_values),
        "stride_ms_values": dict(stride_ms_values),
        "num_sequences": len(seq_to_splits),
        "sequence_leakage": leaks,
        "has_sequence_leakage": bool(leaks),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify processed HDF5 event datasets.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--task", choices=["slip_binary", "marker_displacement"], required=True)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.task == "slip_binary":
        report = verify_slip(args.input, args.max_samples)
    else:
        report = verify_marker(args.input, args.max_samples)

    output = args.output or (args.input / "verification_report.json")
    write_json(output, report)
    print(report)
    if report.get("has_sequence_leakage"):
        raise SystemExit("sequence leakage detected")


if __name__ == "__main__":
    main()
