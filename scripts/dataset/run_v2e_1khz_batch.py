from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from spiketac_dataset.io import ensure_dir, list_image_files, load_image, write_json


def load_timestamps(path: Path | None) -> np.ndarray | None:
    if path is None or not path.exists():
        return None
    timestamps = np.asarray(np.load(path), dtype=np.float64).reshape(-1)
    if len(timestamps) < 2:
        return None
    return timestamps


def estimate_fps(timestamps: np.ndarray | None, fallback: float) -> float:
    if timestamps is None or len(timestamps) < 2:
        return float(fallback)
    duration = float(timestamps[-1] - timestamps[0])
    if duration <= 0:
        return float(fallback)
    return float((len(timestamps) - 1) / duration)


def image_size(path: Path) -> tuple[int, int]:
    frame_paths = list_image_files(path)
    if not frame_paths:
        raise RuntimeError(f"no image frames under {path}")
    frame = load_image(frame_paths[0], grayscale=False)
    return int(frame.shape[0]), int(frame.shape[1])


def video_size(path: Path) -> tuple[int, int]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {path}")
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"cannot decode first frame from {path}")
    return int(frame.shape[0]), int(frame.shape[1])


def convert_v2e_h5(raw_path: Path, out_path: Path, attrs: dict, timestamp_resolution_s: float) -> int:
    with h5py.File(raw_path, "r") as raw:
        if "events" not in raw:
            raise RuntimeError(f"missing v2e events dataset in {raw_path}")
        raw_events = raw["events"][:]
    if raw_events.ndim != 2 or raw_events.shape[1] != 4:
        raise RuntimeError(f"unexpected v2e events shape {raw_events.shape} in {raw_path}")

    timestamp_offset = float(attrs.get("timestamp_offset_s", 0.0))
    events = {
        "t": raw_events[:, 0].astype(np.float64) / 1_000_000.0 + timestamp_offset,
        "x": raw_events[:, 1].astype(np.int64),
        "y": raw_events[:, 2].astype(np.int64),
        "p": raw_events[:, 3].astype(np.int8),
    }
    if timestamp_resolution_s > 0 and len(events["t"]):
        events["t"] = np.round(events["t"] / timestamp_resolution_s) * timestamp_resolution_s
    order = np.lexsort(
        (
            events["x"].astype(np.int64),
            events["y"].astype(np.int64),
            events["p"].astype(np.int64),
            events["t"].astype(np.float64),
        )
    )

    ensure_dir(out_path.parent)
    with h5py.File(out_path, "w") as h5:
        group = h5.create_group("events")
        for key in ("t", "x", "y", "p"):
            group.create_dataset(key, data=events[key][order], compression="gzip", compression_opts=4)
        for key, value in attrs.items():
            if isinstance(value, (dict, list, tuple)):
                h5.attrs[key] = json.dumps(value, ensure_ascii=False)
            elif value is not None:
                h5.attrs[key] = value
    return int(raw_events.shape[0])


def sequence_specs(args: argparse.Namespace) -> list[dict]:
    specs: list[dict] = []
    if args.input_frames is not None:
        for seq_dir in sorted(p for p in args.input_frames.iterdir() if p.is_dir()):
            timestamps_path = seq_dir / "timestamps.npy"
            if not timestamps_path.exists():
                continue
            height, width = image_size(seq_dir)
            specs.append(
                {
                    "sequence_id": seq_dir.name,
                    "input_path": seq_dir,
                    "timestamps_path": timestamps_path,
                    "source_kind": "frame_dir",
                    "source_height": height,
                    "source_width": width,
                }
            )

    if args.input_videos is not None:
        if args.sequence_root is not None:
            seq_ids = sorted(p.name for p in args.sequence_root.iterdir() if p.is_dir())
        else:
            seq_ids = sorted(p.parent.name for p in args.input_videos.glob(f"*/{args.video_name}"))
        for seq_id in seq_ids:
            video_path = args.input_videos / seq_id / args.video_name
            if not video_path.exists():
                continue
            timestamps_path = None
            if args.timestamps_root is not None and (args.timestamps_root / seq_id / "timestamps.npy").exists():
                timestamps_path = args.timestamps_root / seq_id / "timestamps.npy"
            elif (video_path.parent / "time2.npy").exists():
                timestamps_path = video_path.parent / "time2.npy"
            height, width = video_size(video_path)
            specs.append(
                {
                    "sequence_id": seq_id,
                    "input_path": video_path,
                    "timestamps_path": timestamps_path,
                    "source_kind": "video",
                    "source_height": height,
                    "source_width": width,
                }
            )

    if args.limit_sequences is not None:
        specs = specs[: args.limit_sequences]
    if args.num_shards is not None:
        specs = [spec for idx, spec in enumerate(specs) if idx % args.num_shards == args.shard_index]
    return specs


def run_one(args: argparse.Namespace, spec: dict, out_dir: Path) -> bool:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_dir = out_dir.resolve()
    timestamps = load_timestamps(spec["timestamps_path"])
    fps = estimate_fps(timestamps, args.input_frame_rate)
    timestamp_offset = float(timestamps[0]) if timestamps is not None and args.align_timestamp_origin else 0.0

    raw_h5 = out_dir / "events_v2e_raw.h5"
    h5_path = out_dir / "events.h5"
    if args.skip_existing and h5_path.exists():
        return True
    cmd = [
        sys.executable,
        str(args.v2e / "v2e.py"),
        "-i",
        str(Path(spec["input_path"]).resolve()),
        "--overwrite",
        "--output_folder",
        str(out_dir),
        "--dvs_h5",
        str(raw_h5),
        "--timestamp_resolution",
        f"{args.timestamp_resolution_ms / 1000.0:.6f}",
        "--auto_timestamp_resolution",
        "False",
        "--output_width",
        str(args.output_width),
        "--output_height",
        str(args.output_height),
        "--pos_thres",
        str(args.pos_thres),
        "--neg_thres",
        str(args.neg_thres),
        "--sigma_thres",
        str(args.sigma_thres),
        "--cutoff_hz",
        str(args.cutoff_hz),
        "--input_frame_rate",
        f"{fps:.9f}",
        "--no_preview",
        "--skip_video_output",
        "--batch_size",
        str(args.batch_size),
    ]
    if args.slomo_model is not None:
        cmd.extend(["--slomo_model", str(args.slomo_model)])
    if args.disable_slomo:
        cmd.append("--disable_slomo")

    result = subprocess.run(cmd, cwd=str(args.v2e), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (out_dir / "v2e_1khz.log").write_text(result.stdout, encoding="utf-8", errors="replace")
    if result.returncode != 0 or not raw_h5.exists():
        return False

    attrs = {
        "height": int(args.output_height),
        "width": int(args.output_width),
        "source_height": int(spec["source_height"]),
        "source_width": int(spec["source_width"]),
        "event_source": "v2e_superslomo_1khz",
        "sequence_id": spec["sequence_id"],
        "source_kind": spec["source_kind"],
        "source_path": str(spec["input_path"]),
        "source_timestamps": str(spec["timestamps_path"]) if spec["timestamps_path"] is not None else "",
        "timestamp_offset_s": timestamp_offset,
        "timestamp_resolution_ms": float(args.timestamp_resolution_ms),
        "input_frame_rate": float(fps),
        "pos_thres": float(args.pos_thres),
        "neg_thres": float(args.neg_thres),
        "sigma_thres": float(args.sigma_thres),
        "cutoff_hz": float(args.cutoff_hz),
        "slomo_model": str(args.slomo_model) if args.slomo_model is not None else "",
        "v2e_repo": str(args.v2e),
        "v2e_raw_h5": str(raw_h5),
    }
    n_events = convert_v2e_h5(raw_h5, h5_path, attrs, args.timestamp_resolution_ms / 1000.0)
    write_json(out_dir / "v2e_config.json", {**attrs, "num_events": int(n_events), "command": cmd})
    return h5_path.exists()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run upstream v2e with SuperSloMo and convert output to project events HDF5.")
    parser.add_argument("--input_frames", type=Path, default=None)
    parser.add_argument("--input_videos", type=Path, default=None)
    parser.add_argument("--video-name", default="gelsight.mp4")
    parser.add_argument("--sequence-root", type=Path, default=None, help="Optional sequence id filter for video mode.")
    parser.add_argument("--timestamps-root", type=Path, default=None, help="Optional root containing {sequence_id}/timestamps.npy.")
    parser.add_argument("--output_events", required=True, type=Path)
    parser.add_argument("--v2e", required=True, type=Path, help="Path to cloned SensorsINI/v2e repository.")
    parser.add_argument("--slomo-model", type=Path, default=None)
    parser.add_argument("--timestamp-resolution-ms", type=float, default=1.0)
    parser.add_argument("--input-frame-rate", type=float, default=30.0)
    parser.add_argument("--pos-thres", type=float, default=0.12)
    parser.add_argument("--neg-thres", type=float, default=0.12)
    parser.add_argument("--sigma-thres", type=float, default=0.03)
    parser.add_argument("--cutoff-hz", type=float, default=30.0)
    parser.add_argument("--output-width", type=int, default=128)
    parser.add_argument("--output-height", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--num-shards", type=int, default=None)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--align-timestamp-origin", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--disable-slomo", action="store_true", help="Debug only: disables v2e interpolation, so output is not true 1kHz.")
    parser.add_argument("--limit-sequences", type=int, default=None)
    args = parser.parse_args()

    if (args.input_frames is None) == (args.input_videos is None):
        raise SystemExit("pass exactly one of --input_frames or --input_videos")
    if args.input_frames is not None:
        args.input_frames = args.input_frames.resolve()
    if args.input_videos is not None:
        args.input_videos = args.input_videos.resolve()
    if args.sequence_root is not None:
        args.sequence_root = args.sequence_root.resolve()
    if args.timestamps_root is not None:
        args.timestamps_root = args.timestamps_root.resolve()
    args.output_events = args.output_events.resolve()
    args.v2e = args.v2e.resolve()
    if args.slomo_model is not None:
        args.slomo_model = args.slomo_model.resolve()
    if args.timestamp_resolution_ms != 1.0:
        raise SystemExit("this dataset version expects --timestamp-resolution-ms 1.0")
    if args.num_shards is not None:
        if args.num_shards <= 0:
            raise SystemExit("--num-shards must be positive")
        if args.shard_index < 0 or args.shard_index >= args.num_shards:
            raise SystemExit("--shard-index must be in [0, num_shards)")
    if not (args.v2e / "v2e.py").exists():
        raise SystemExit(f"v2e.py not found under {args.v2e}")
    if args.slomo_model is not None and not args.slomo_model.exists():
        raise SystemExit(f"SuperSloMo checkpoint not found: {args.slomo_model}")

    specs = sequence_specs(args)
    if not specs:
        raise SystemExit("no v2e input sequences found")

    ok = 0
    failed: list[str] = []
    if args.workers <= 1:
        for spec in tqdm(specs, desc="v2e 1khz", unit="seq"):
            if run_one(args, spec, args.output_events / spec["sequence_id"]):
                ok += 1
            else:
                failed.append(spec["sequence_id"])
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(run_one, args, spec, args.output_events / spec["sequence_id"]): spec["sequence_id"]
                for spec in specs
            }
            for fut in tqdm(as_completed(futures), total=len(futures), desc="v2e 1khz", unit="seq"):
                seq_id = futures[fut]
                if fut.result():
                    ok += 1
                else:
                    failed.append(seq_id)
    if failed:
        (args.output_events / "_failed_sequences.txt").write_text("\n".join(failed) + "\n", encoding="utf-8")
    print(f"v2e 1kHz conversion complete: ok={ok}, failed={len(failed)}, output={args.output_events}")
    if failed:
        raise SystemExit(f"{len(failed)} v2e conversions failed; see _failed_sequences.txt and per-sequence v2e_1khz.log")


if __name__ == "__main__":
    main()
