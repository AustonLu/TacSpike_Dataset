from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spiketac_dataset.io import ensure_dir, infer_timestamps, list_image_files, load_image, sanitize_id, save_image, write_json


def read_video_frames(video_path: Path) -> tuple[list[np.ndarray], float]:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"no frames decoded from {video_path}")
    return frames, fps


def extract_sequence(args: argparse.Namespace, video_path: Path, output_root: Path) -> int:
    source_dir = video_path.parent
    rel = source_dir.relative_to(args.input)
    sequence_id = sanitize_id(str(rel) if str(rel) != "." else source_dir.name)
    sequence_dir = ensure_dir(output_root / sequence_id)
    original_dir = ensure_dir(sequence_dir / "frames_original") if args.keep_original else None

    existing_frame_dir = source_dir / "gelsight_frame"
    use_existing = args.prefer_existing_frames and existing_frame_dir.exists() and list_image_files(existing_frame_dir)
    if use_existing:
        image_paths = list_image_files(existing_frame_dir)
        frames = [load_image(p, grayscale=False) for p in image_paths]
        fps = args.fps
    else:
        frames, fps = read_video_frames(video_path)

    timestamp_path = source_dir / "time2.npy"
    if timestamp_path.exists():
        timestamps = np.asarray(np.load(timestamp_path), dtype=np.float64).reshape(-1)
    else:
        timestamps = infer_timestamps(len(frames), fps if args.fps is None else args.fps)

    length = min(len(frames), len(timestamps))
    frames = frames[:length]
    timestamps = timestamps[:length]
    if length == 0:
        return 0

    resize = tuple(args.resize) if args.resize else None
    for idx, frame in enumerate(tqdm(frames, desc=sequence_id, unit="frame", leave=False)):
        if original_dir is not None:
            save_image(original_dir / f"{idx:06d}.png", frame)
        save_image(sequence_dir / f"{idx:06d}.png", frame, size_hw=resize)

    np.save(sequence_dir / "timestamps.npy", timestamps)
    write_json(
        sequence_dir / "meta.json",
        {
            "dataset_name": "touch_and_go",
            "sequence_id": sequence_id,
            "sensor_type": "GelSight",
            "num_frames": int(length),
            "source_video": str(video_path),
            "source_timestamps": str(timestamp_path) if timestamp_path.exists() else None,
            "source_frame_dir": str(existing_frame_dir) if use_existing else None,
            "fps": float(fps),
            "resize_hw": list(resize) if resize else None,
            "kept_original": bool(args.keep_original),
        },
    )
    return 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Touch-and-Go GelSight videos to frame sequences.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--keep-original", action="store_true")
    parser.add_argument("--prefer-existing-frames", action="store_true")
    parser.add_argument("--resize", nargs=2, type=int, metavar=("H", "W"), default=[128, 128])
    parser.add_argument("--fps", type=float, default=None, help="Fallback fps when time2.npy is absent.")
    parser.add_argument("--limit-sequences", type=int, default=None)
    args = parser.parse_args()

    args.input = args.input.resolve()
    output_root = ensure_dir(args.output)
    videos = sorted(args.input.rglob("gelsight.mp4"))
    if args.limit_sequences is not None:
        videos = videos[: args.limit_sequences]
    if not videos:
        raise SystemExit(f"no gelsight.mp4 found under {args.input}")

    count = 0
    for video_path in tqdm(videos, desc="touchgo videos", unit="seq"):
        count += extract_sequence(args, video_path, output_root)
    print(f"extracted {count} Touch-and-Go sequences to {output_root}")


if __name__ == "__main__":
    main()

