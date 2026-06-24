from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm


def quantize_one(path: Path, resolution_s: float) -> dict:
    with h5py.File(path, "r+") as h5:
        group = h5["events"]
        t = group["t"][:].astype(np.float64)
        x = group["x"][:].astype(np.int64)
        y = group["y"][:].astype(np.int64)
        p = group["p"][:].astype(np.int8)
        if len(t):
            t = np.round(t / resolution_s) * resolution_s
            order = np.lexsort((x, y, p, t))
            t = t[order].astype(np.float64)
            x = x[order].astype(np.int64)
            y = y[order].astype(np.int64)
            p = p[order].astype(np.int8)
        for key, data in (("t", t), ("x", x), ("y", y), ("p", p)):
            del group[key]
            group.create_dataset(key, data=data, compression="gzip", compression_opts=4)
        h5.attrs["timestamp_resolution_ms"] = float(resolution_s * 1000.0)
        h5.attrs["event_timestamp_quantized"] = True
        h5.attrs["event_timestamp_quantization_s"] = float(resolution_s)
        return {
            "path": str(path),
            "num_events": int(len(t)),
            "t_start": float(t[0]) if len(t) else None,
            "t_end": float(t[-1]) if len(t) else None,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize converted v2e event timestamps to a 1kHz grid.")
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--resolution-ms", type=float, default=1.0)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    resolution_s = float(args.resolution_ms) / 1000.0
    if resolution_s <= 0:
        raise SystemExit("--resolution-ms must be positive")
    paths = sorted(args.root.glob("*/events.h5"))
    if args.limit is not None:
        paths = paths[: args.limit]
    if not paths:
        raise SystemExit(f"no events.h5 files found under {args.root}")

    total_events = 0
    for path in tqdm(paths, desc="quantize events", unit="seq"):
        info = quantize_one(path, resolution_s)
        total_events += int(info["num_events"])
    print(f"quantized {len(paths)} event files under {args.root}; total_events={total_events}")


if __name__ == "__main__":
    main()
