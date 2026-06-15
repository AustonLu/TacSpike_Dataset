from __future__ import annotations

import argparse
import csv
from collections import Counter
import random
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spiketac_dataset.h5 import SampleRef, list_sample_refs
from spiketac_dataset.events import select_events, voxelize_events


def require_torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset

    return torch, nn, F, DataLoader, Dataset


def list_samples(root: Path, split: str, max_samples: int | None = None) -> list[Path]:
    paths = sorted((root / split).glob("*.h5"))
    if max_samples is not None:
        paths = paths[:max_samples]
    return paths


def list_sequence_paths(root: Path, split: str) -> list[Path]:
    return sorted((root / "sequences" / split).glob("*.h5"))


def build_sequence_index(paths: list[Path], max_samples: int | None) -> list[tuple[Path, int]]:
    sizes: list[int] = []
    for path in paths:
        with h5py.File(path, "r") as h5:
            sizes.append(int(h5["windows/t_label"].shape[0]))

    index: list[tuple[Path, int]] = []
    if max_samples is None:
        for path, n in zip(paths, sizes):
            index.extend((path, i) for i in range(n))
        return index

    total = int(sum(sizes))
    if total <= 0 or max_samples <= 0:
        return index
    target = min(int(max_samples), total)
    proportions = np.asarray(sizes, dtype=np.float64) / float(total) * target
    takes = np.floor(proportions).astype(np.int64)
    remaining = target - int(takes.sum())
    if remaining > 0:
        order = np.argsort(-(proportions - takes))
        for idx in order[:remaining]:
            if takes[idx] < sizes[idx]:
                takes[idx] += 1
    for path, n, take in zip(paths, sizes, takes):
        take = int(min(take, n))
        if take <= 0:
            continue
        sample_indices = np.linspace(0, n - 1, take, dtype=np.int64)
        index.extend((path, int(i)) for i in sample_indices)
    return index


def sequence_marker_counts(paths: list[Path]) -> list[int]:
    counts: list[int] = []
    for path in paths:
        with h5py.File(path, "r") as h5:
            counts.append(int(h5["label/marker_disp_inc"].shape[1]))
    return counts


def read_event_window_voxel(h5: h5py.File, idx: int) -> np.ndarray:
    events = {key: h5[f"events/{key}"][:] for key in ("t", "x", "y", "p")}
    t_start = float(h5["windows/t_start"][idx])
    t_end = float(h5["windows/t_end"][idx])
    bins = int(h5.attrs["bins"])
    height = int(h5.attrs["height"])
    width = int(h5.attrs["width"])
    voxel = voxelize_events(select_events(events, t_start, t_end), t_start, t_end, bins, height, width)
    return np.log1p(voxel.reshape(-1, height, width).astype(np.float32))


def filter_marker_samples(paths: list[Path], marker_count: int | None = None) -> tuple[list[Path], int, int]:
    counts: list[int] = []
    valid_paths: list[Path] = []
    for path in paths:
        try:
            count = infer_marker_count(path)
        except Exception:
            continue
        counts.append(count)
        valid_paths.append(path)
    if not valid_paths:
        return [], marker_count or 0, 0
    target_count = marker_count if marker_count is not None else Counter(counts).most_common(1)[0][0]
    filtered = [path for path, count in zip(valid_paths, counts) if count == target_count]
    return filtered, int(target_count), len(valid_paths) - len(filtered)


class H5SlipDataset:
    def __init__(self, refs: list[SampleRef]):
        self.refs = refs

    def __len__(self) -> int:
        return len(self.refs)

    def __getitem__(self, idx: int):
        import torch

        ref = self.refs[idx]
        with h5py.File(ref.path, "r") as h5:
            if ref.index is None:
                x = h5["input/event_voxel"][:].astype(np.float32)
                y = int(h5["label/slip"][()])
            else:
                x = h5["input/event_voxel"][ref.index].astype(np.float32)
                y = int(h5["label/slip"][ref.index])
        x = x.reshape(-1, x.shape[-2], x.shape[-1])
        x = np.log1p(x)
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)


class ShardedSlipDataset:
    def __init__(self, shard_paths: list[Path]):
        self.shard_paths = shard_paths
        self._index: list[tuple[Path, int]] = []
        for path in shard_paths:
            with h5py.File(path, "r") as h5:
                n = int(h5["label/slip"].shape[0])
            self._index.extend((path, idx) for idx in range(n))

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int):
        import torch

        path, sample_idx = self._index[idx]
        with h5py.File(path, "r") as h5:
            x = h5["input/event_voxel"][sample_idx].astype(np.float32)
            y = int(h5["label/slip"][sample_idx])
        x = x.reshape(-1, x.shape[-2], x.shape[-1])
        x = np.log1p(x)
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)


class H5MarkerDataset:
    def __init__(self, paths: list[Path]):
        self.paths = paths

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        import torch

        with h5py.File(self.paths[idx], "r") as h5:
            x = h5["input/event_voxel"][:].astype(np.float32)
            y = h5["label/marker_disp_inc"][:].astype(np.float32)
            valid = h5["label/valid_mask"][:].astype(bool)
        x = x.reshape(-1, x.shape[-2], x.shape[-1])
        x = np.log1p(x)
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(valid)


class SequenceSlipDataset:
    def __init__(self, paths: list[Path], max_samples: int | None = None):
        self.index = build_sequence_index(paths, max_samples)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int):
        import torch

        path, sample_idx = self.index[idx]
        with h5py.File(path, "r") as h5:
            x = read_event_window_voxel(h5, sample_idx)
            y = int(h5["label/slip"][sample_idx])
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)


class SequenceMarkerDataset:
    def __init__(self, paths: list[Path], max_samples: int | None = None, marker_count: int | None = None):
        counts = sequence_marker_counts(paths)
        self.marker_count = marker_count if marker_count is not None else (max(counts) if counts else 0)
        usable_paths = [path for path, count in zip(paths, counts) if count <= self.marker_count]
        self.index = build_sequence_index(usable_paths, max_samples)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int):
        import torch

        path, sample_idx = self.index[idx]
        with h5py.File(path, "r") as h5:
            x = read_event_window_voxel(h5, sample_idx)
            y_src = h5["label/marker_disp_inc"][sample_idx].astype(np.float32)
            valid_src = h5["label/valid_mask"][sample_idx].astype(bool)
        y = np.zeros((self.marker_count, 2), dtype=np.float32)
        valid = np.zeros((self.marker_count,), dtype=bool)
        n = min(self.marker_count, y_src.shape[0])
        y[:n] = y_src[:n]
        valid[:n] = valid_src[:n]
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(valid)


def infer_shape(ref: Path | SampleRef) -> tuple[int, int, int]:
    path = ref.path if isinstance(ref, SampleRef) else ref
    with h5py.File(path, "r") as h5:
        if "input/event_voxel" not in h5 and h5.attrs.get("format", "") == "spiketac_sequence_1khz_v1":
            return int(h5.attrs["bins"]) * 2, int(h5.attrs["height"]), int(h5.attrs["width"])
        v = h5["input/event_voxel"]
        if isinstance(ref, SampleRef) and ref.index is not None:
            channels = int(v.shape[1] * v.shape[2])
        else:
            channels = int(v.shape[0] * v.shape[1])
        return channels, int(v.shape[-2]), int(v.shape[-1])


def list_shard_paths(root: Path, split: str) -> list[Path]:
    return sorted((root / "shards" / split).glob("*.h5"))


def count_shard_samples(shard_paths: list[Path]) -> int:
    total = 0
    for path in shard_paths:
        with h5py.File(path, "r") as h5:
            total += int(h5["label/slip"].shape[0])
    return total


def run_slip_sequences(args: argparse.Namespace) -> dict:
    torch, nn, F, DataLoader, _ = require_torch()
    train_paths = list_sequence_paths(args.input, "train")
    val_paths = list_sequence_paths(args.input, "val")
    test_paths = list_sequence_paths(args.input, "test")
    eval_paths = test_paths if test_paths else val_paths
    if not train_paths or not eval_paths:
        raise SystemExit("need non-empty train and test/val sequence splits")
    train_dataset = SequenceSlipDataset(train_paths, args.max_train_samples)
    eval_dataset = SequenceSlipDataset(eval_paths, args.max_eval_samples)
    if len(train_dataset) == 0 or len(eval_dataset) == 0:
        raise SystemExit("need non-empty train and eval windows")
    in_channels, _, _ = infer_shape(train_paths[0])
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = make_cnn("slip", in_channels, 2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    eval_loader = DataLoader(eval_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    for _ in range(args.epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for x, y in eval_loader:
            logits = model(x.to(device))
            preds.extend(torch.argmax(logits, dim=1).cpu().numpy().tolist())
            labels.extend(y.numpy().tolist())
    labels_arr = np.asarray(labels)
    preds_arr = np.asarray(preds)
    majority_label = int(np.bincount(labels_arr, minlength=2).argmax()) if len(labels_arr) else 0
    majority_pred = np.full_like(labels_arr, majority_label)
    return {
        "task": "slip_binary",
        "train_samples": len(train_dataset),
        "eval_samples": len(eval_dataset),
        "device": str(device),
        "epochs": args.epochs,
        "sequence_input": True,
        "cnn": slip_metrics(preds_arr, labels_arr),
        "majority_baseline": slip_metrics(majority_pred, labels_arr),
    }


def run_slip_sharded(args: argparse.Namespace, train_shards: list[Path], eval_shards: list[Path]) -> dict:
    torch, nn, F, _, _ = require_torch()
    in_channels, _, _ = infer_shape(SampleRef(train_shards[0], 0))
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = make_cnn("slip", in_channels, 2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    train_samples = count_shard_samples(train_shards)
    eval_samples = count_shard_samples(eval_shards)
    for _ in range(args.epochs):
        model.train()
        shard_order = list(train_shards)
        random.shuffle(shard_order)
        for path in shard_order:
            with h5py.File(path, "r") as h5:
                n = int(h5["label/slip"].shape[0])
                for start in range(0, n, args.batch_size):
                    end = min(n, start + args.batch_size)
                    x_np = h5["input/event_voxel"][start:end].astype(np.float32)
                    y_np = h5["label/slip"][start:end].astype(np.int64)
                    x_np = np.log1p(x_np.reshape(x_np.shape[0], -1, x_np.shape[-2], x_np.shape[-1]))
                    x = torch.from_numpy(x_np).to(device, non_blocking=True)
                    y = torch.from_numpy(y_np).to(device, non_blocking=True)
                    loss = F.cross_entropy(model(x), y)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()

    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for path in eval_shards:
            with h5py.File(path, "r") as h5:
                n = int(h5["label/slip"].shape[0])
                for start in range(0, n, args.batch_size):
                    end = min(n, start + args.batch_size)
                    x_np = h5["input/event_voxel"][start:end].astype(np.float32)
                    y_np = h5["label/slip"][start:end].astype(np.int64)
                    x_np = np.log1p(x_np.reshape(x_np.shape[0], -1, x_np.shape[-2], x_np.shape[-1]))
                    logits = model(torch.from_numpy(x_np).to(device, non_blocking=True))
                    preds.extend(torch.argmax(logits, dim=1).cpu().numpy().tolist())
                    labels.extend(y_np.tolist())
    labels_arr = np.asarray(labels)
    preds_arr = np.asarray(preds)
    majority_label = int(np.bincount(labels_arr, minlength=2).argmax()) if len(labels_arr) else 0
    majority_pred = np.full_like(labels_arr, majority_label)
    return {
        "task": "slip_binary",
        "train_samples": train_samples,
        "eval_samples": eval_samples,
        "device": str(device),
        "epochs": args.epochs,
        "sharded_input": True,
        "cnn": slip_metrics(preds_arr, labels_arr),
        "majority_baseline": slip_metrics(majority_pred, labels_arr),
    }


def infer_marker_count(path: Path) -> int:
    with h5py.File(path, "r") as h5:
        return int(h5["label/marker_disp_inc"].shape[0])


def make_cnn(task: str, in_channels: int, out_dim: int):
    torch, nn, F, _, _ = require_torch()

    class SmallCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(in_channels, 32, 3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 128, 3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((1, 1)),
            )
            self.head = nn.Linear(128, out_dim)

        def forward(self, x):
            x = self.features(x).flatten(1)
            return self.head(x)

    return SmallCNN()


def slip_metrics(pred: np.ndarray, label: np.ndarray) -> dict[str, float]:
    pred = pred.astype(int)
    label = label.astype(int)
    tp = int(np.sum((pred == 1) & (label == 1)))
    fp = int(np.sum((pred == 1) & (label == 0)))
    fn = int(np.sum((pred == 0) & (label == 1)))
    acc = float(np.mean(pred == label)) if len(label) else 0.0
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}


def run_slip(args: argparse.Namespace) -> dict:
    torch, nn, F, DataLoader, _ = require_torch()
    if (args.input / "sequences").exists():
        return run_slip_sequences(args)
    is_sharded = (args.input / "shards").exists()
    if is_sharded:
        train_shards = list_shard_paths(args.input, "train")
        val_shards = list_shard_paths(args.input, "val")
        test_shards = list_shard_paths(args.input, "test")
        if not train_shards or not (test_shards or val_shards):
            raise SystemExit("need non-empty train and test/val splits")
        return run_slip_sharded(args, train_shards, test_shards if test_shards else val_shards)
    else:
        train_refs = list_sample_refs(args.input, "train", args.max_train_samples)
        val_refs = list_sample_refs(args.input, "val", args.max_eval_samples)
        test_refs = list_sample_refs(args.input, "test", args.max_eval_samples)
        eval_refs = test_refs if test_refs else val_refs
        if not train_refs or not eval_refs:
            raise SystemExit("need non-empty train and test/val splits")
        train_dataset = H5SlipDataset(train_refs)
        eval_dataset = H5SlipDataset(eval_refs)
        in_channels, _, _ = infer_shape(train_refs[0])
        train_samples = len(train_refs)
        eval_samples = len(eval_refs)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = make_cnn("slip", in_channels, 2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    eval_loader = DataLoader(eval_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    for _ in range(args.epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for x, y in eval_loader:
            logits = model(x.to(device))
            preds.extend(torch.argmax(logits, dim=1).cpu().numpy().tolist())
            labels.extend(y.numpy().tolist())
    labels_arr = np.asarray(labels)
    preds_arr = np.asarray(preds)
    majority_label = int(np.bincount(labels_arr, minlength=2).argmax()) if len(labels_arr) else 0
    majority_pred = np.full_like(labels_arr, majority_label)
    result = {
        "task": "slip_binary",
        "train_samples": train_samples,
        "eval_samples": eval_samples,
        "device": str(device),
        "epochs": args.epochs,
        "sharded_input": bool(is_sharded),
        "cnn": slip_metrics(preds_arr, labels_arr),
        "majority_baseline": slip_metrics(majority_pred, labels_arr),
    }
    return result


def marker_loss(pred, target, valid):
    valid_f = valid.float().unsqueeze(-1)
    denom = valid_f.sum().clamp_min(1.0)
    return (((pred - target) ** 2) * valid_f).sum() / denom


def marker_eval_metrics(preds: list[np.ndarray], labels: list[np.ndarray], masks: list[np.ndarray]) -> dict[str, float]:
    epe_all = []
    mae_all = []
    for pred, label, mask in zip(preds, labels, masks):
        if not mask.any():
            continue
        diff = pred[mask] - label[mask]
        epe_all.extend(np.linalg.norm(diff, axis=-1).tolist())
        mae_all.extend(np.abs(diff).mean(axis=-1).tolist())
    return {
        "epe_px": float(np.mean(epe_all)) if epe_all else 0.0,
        "mae_px": float(np.mean(mae_all)) if mae_all else 0.0,
    }


def run_marker_sequences(args: argparse.Namespace) -> dict:
    torch, nn, F, DataLoader, _ = require_torch()
    train_paths = list_sequence_paths(args.input, "train")
    val_paths = list_sequence_paths(args.input, "val")
    test_paths = list_sequence_paths(args.input, "test")
    eval_paths = test_paths if test_paths else val_paths
    if not train_paths or not eval_paths:
        raise SystemExit("need non-empty train and test/val sequence splits")
    counts = sequence_marker_counts(train_paths + eval_paths)
    marker_count = max(counts) if counts else 0
    train_dataset = SequenceMarkerDataset(train_paths, args.max_train_samples, marker_count)
    eval_dataset = SequenceMarkerDataset(eval_paths, args.max_eval_samples, marker_count)
    if len(train_dataset) == 0 or len(eval_dataset) == 0:
        raise SystemExit("need non-empty train and eval windows")
    in_channels, _, _ = infer_shape(train_paths[0])
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = make_cnn("marker", in_channels, train_dataset.marker_count * 2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    eval_loader = DataLoader(eval_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    for _ in range(args.epochs):
        model.train()
        for x, y, valid in train_loader:
            x, y, valid = x.to(device), y.to(device), valid.to(device)
            pred = model(x).view(y.shape)
            loss = marker_loss(pred, y, valid)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    model.eval()
    preds, labels, masks = [], [], []
    zero_preds = []
    with torch.no_grad():
        for x, y, valid in eval_loader:
            pred = model(x.to(device)).cpu().view(y.shape).numpy()
            y_np = y.numpy()
            v_np = valid.numpy().astype(bool)
            preds.extend(list(pred))
            labels.extend(list(y_np))
            masks.extend(list(v_np))
            zero_preds.extend(list(np.zeros_like(y_np)))
    return {
        "task": "marker_displacement",
        "train_samples": len(train_dataset),
        "eval_samples": len(eval_dataset),
        "device": str(device),
        "epochs": args.epochs,
        "sequence_input": True,
        "cnn": marker_eval_metrics(preds, labels, masks),
        "zero_motion_baseline": marker_eval_metrics(zero_preds, labels, masks),
        "num_markers": train_dataset.marker_count,
    }


def run_marker(args: argparse.Namespace) -> dict:
    torch, nn, F, DataLoader, _ = require_torch()
    if (args.input / "sequences").exists():
        return run_marker_sequences(args)
    train_all = list_samples(args.input, "train", args.max_train_samples)
    train_paths, n_markers, train_dropped = filter_marker_samples(train_all)
    val_paths, _, val_dropped = filter_marker_samples(list_samples(args.input, "val", args.max_eval_samples), n_markers)
    test_paths, _, test_dropped = filter_marker_samples(list_samples(args.input, "test", args.max_eval_samples), n_markers)
    eval_paths = test_paths if test_paths else val_paths
    if not train_paths or not eval_paths:
        raise SystemExit("need non-empty train and test/val splits")
    in_channels, _, _ = infer_shape(train_paths[0])
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = make_cnn("marker", in_channels, n_markers * 2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    train_loader = DataLoader(H5MarkerDataset(train_paths), batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    eval_loader = DataLoader(H5MarkerDataset(eval_paths), batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    for _ in range(args.epochs):
        model.train()
        for x, y, valid in train_loader:
            x, y, valid = x.to(device), y.to(device), valid.to(device)
            pred = model(x).view(y.shape)
            loss = marker_loss(pred, y, valid)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    model.eval()
    preds, labels, masks = [], [], []
    zero_preds = []
    with torch.no_grad():
        for x, y, valid in eval_loader:
            pred = model(x.to(device)).cpu().view(y.shape).numpy()
            y_np = y.numpy()
            v_np = valid.numpy().astype(bool)
            preds.extend(list(pred))
            labels.extend(list(y_np))
            masks.extend(list(v_np))
            zero_preds.extend(list(np.zeros_like(y_np)))
    result = {
        "task": "marker_displacement",
        "train_samples": len(train_paths),
        "eval_samples": len(eval_paths),
        "device": str(device),
        "epochs": args.epochs,
        "cnn": marker_eval_metrics(preds, labels, masks),
        "zero_motion_baseline": marker_eval_metrics(zero_preds, labels, masks),
        "num_markers": n_markers,
        "dropped_samples_with_other_marker_counts": {
            "train": train_dropped,
            "val": val_dropped,
            "test": test_dropped,
        },
    }
    return result


def write_json(path: Path, payload: dict) -> None:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train minimal CNN baselines on processed tactile event datasets.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--task", choices=["slip_binary", "marker_displacement"], required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    random.seed(0)
    np.random.seed(0)
    if args.task == "slip_binary":
        result = run_slip(args)
    else:
        result = run_marker(args)
    output = args.output or (args.input / "baseline_report.json")
    write_json(output, result)
    print(result)


if __name__ == "__main__":
    main()
