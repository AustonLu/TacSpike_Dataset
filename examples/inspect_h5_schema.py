from __future__ import annotations

import argparse
from pathlib import Path

import h5py


def first_sequence(data_root: Path, split: str) -> Path:
    paths = sorted((data_root / "sequences" / split).glob("*.h5"))
    if not paths:
        raise SystemExit(f"no HDF5 sequence found under {data_root / 'sequences' / split}")
    return paths[0]


def print_group(h5: h5py.File, group_name: str) -> None:
    print(f"[{group_name}]")
    group = h5[group_name]
    for key in sorted(group.keys()):
        item = group[key]
        print(f"  {key}: shape={item.shape}, dtype={item.dtype}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a TacSpike sequence HDF5 file.")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--split", default="train")
    args = parser.parse_args()

    path = first_sequence(args.data_root, args.split)
    print(f"file={path}")
    with h5py.File(path, "r") as h5:
        print("[attrs]")
        for key in sorted(h5.attrs.keys()):
            print(f"  {key}: {h5.attrs[key]}")
        for group in ("events", "windows", "label"):
            print_group(h5, group)


if __name__ == "__main__":
    main()
