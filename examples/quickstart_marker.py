from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np


def first_sequence(data_root: Path, split: str = "train") -> Path:
    paths = sorted((data_root / "sequences" / split).glob("*.h5"))
    if not paths:
        raise SystemExit(f"no HDF5 sequence found under {data_root / 'sequences' / split}")
    return paths[0]


def select_events(h5: h5py.File, index: int) -> dict[str, np.ndarray]:
    t = h5["events/t"]
    t_start = float(h5["windows/t_start"][index])
    t_end = float(h5["windows/t_end"][index])
    left = int(np.searchsorted(t, t_start, side="left"))
    right = int(np.searchsorted(t, t_end, side="right"))
    return {key: h5[f"events/{key}"][left:right] for key in ("t", "x", "y", "p")}


def voxelize(events: dict[str, np.ndarray], t_start: float, t_end: float, bins: int, height: int, width: int) -> np.ndarray:
    voxel = np.zeros((bins, 2, height, width), dtype=np.float32)
    if t_end <= t_start or len(events["t"]) == 0:
        return voxel
    x = events["x"].astype(np.int64)
    y = events["y"].astype(np.int64)
    p = events["p"].astype(np.int64)
    t = events["t"].astype(np.float64)
    valid = (x >= 0) & (x < width) & (y >= 0) & (y < height) & (p >= 0) & (p <= 1)
    if not valid.any():
        return voxel
    bin_idx = np.floor((t[valid] - t_start) / (t_end - t_start) * bins).astype(np.int64)
    bin_idx = np.clip(bin_idx, 0, bins - 1)
    np.add.at(voxel, (bin_idx, p[valid], y[valid], x[valid]), 1.0)
    return voxel


def main() -> None:
    parser = argparse.ArgumentParser(description="Read one TacSpike marker displacement window.")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--split", default="train")
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()

    path = first_sequence(args.data_root, args.split)
    with h5py.File(path, "r") as h5:
        index = min(args.index, int(h5["windows/t_label"].shape[0]) - 1)
        events = select_events(h5, index)
        t_start = float(h5["windows/t_start"][index])
        t_end = float(h5["windows/t_end"][index])
        voxel = voxelize(events, t_start, t_end, int(h5.attrs["bins"]), int(h5.attrs["height"]), int(h5.attrs["width"]))
        disp_inc = h5["label/marker_disp_inc"][index].astype(np.float32)
        valid = h5["label/valid_mask"][index].astype(bool)
        epe = float(np.linalg.norm(disp_inc[valid], axis=-1).mean()) if valid.any() else 0.0
        print(f"sequence={path.name}")
        print(f"window_index={index}")
        print(f"voxel_shape={voxel.shape}")
        print(f"event_count={len(events['t'])}")
        print(f"marker_disp_inc_shape={disp_inc.shape}")
        print(f"valid_marker_ratio={float(valid.mean()):.6f}")
        print(f"zero_motion_epe_px={epe:.6f}")


if __name__ == "__main__":
    main()
