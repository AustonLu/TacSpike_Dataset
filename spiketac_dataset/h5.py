from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .io import ensure_dir


@dataclass(frozen=True)
class SampleRef:
    path: Path
    index: int | None = None

    @property
    def is_sharded(self) -> bool:
        return self.index is not None

    def display(self) -> str:
        if self.index is None:
            return str(self.path)
        return f"{self.path}::{self.index}"


def list_sample_refs(root: str | Path, split: str, max_samples: int | None = None) -> list[SampleRef]:
    root = Path(root)
    per_sample = sorted((root / split).glob("*.h5"))
    if per_sample:
        refs = [SampleRef(path) for path in per_sample]
        return refs[:max_samples] if max_samples is not None else refs

    refs: list[SampleRef] = []
    for shard_path in sorted((root / "shards" / split).glob("*.h5")):
        with h5py.File(shard_path, "r") as h5:
            n = int(h5["input/event_voxel"].shape[0])
        remaining = None if max_samples is None else max_samples - len(refs)
        if remaining is not None and remaining <= 0:
            break
        take = n if remaining is None else min(n, remaining)
        refs.extend(SampleRef(shard_path, idx) for idx in range(take))
        if max_samples is not None and len(refs) >= max_samples:
            break
    return refs


def set_attrs(group: h5py.Group, attrs: dict[str, Any]) -> None:
    for key, value in attrs.items():
        if value is None:
            continue
        if isinstance(value, (dict, list, tuple)):
            group.attrs[key] = json.dumps(value, ensure_ascii=False)
        else:
            group.attrs[key] = value


def write_sample(
    path: str | Path,
    input_arrays: dict[str, np.ndarray],
    label_arrays: dict[str, np.ndarray | int | float],
    event_arrays: dict[str, np.ndarray] | None,
    meta: dict[str, Any],
) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with h5py.File(path, "w") as h5:
        input_group = h5.create_group("input")
        for key, value in input_arrays.items():
            input_group.create_dataset(key, data=np.asarray(value), compression="gzip", compression_opts=4)

        label_group = h5.create_group("label")
        for key, value in label_arrays.items():
            label_group.create_dataset(key, data=np.asarray(value))

        if event_arrays is not None:
            event_group = h5.create_group("events")
            for key, value in event_arrays.items():
                event_group.create_dataset(key, data=np.asarray(value), compression="gzip", compression_opts=4)

        meta_group = h5.create_group("meta")
        set_attrs(meta_group, meta)
