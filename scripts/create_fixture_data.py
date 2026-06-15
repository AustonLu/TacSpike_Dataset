from __future__ import annotations

import argparse
import io
import pickle
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spiketac_dataset.io import ensure_dir


def image_to_png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def make_tacbench_fixture(root: Path, num_sequences: int = 4, frames_per_seq: int = 28, size: int = 96) -> None:
    raw_dir = ensure_dir(root / "tacbench_t2" / "fixture_object")
    frame_bytes: list[bytes] = []
    trajectories = {}
    frame_index = 0
    for seq in range(num_sequences):
        labels = []
        forces = []
        indexes = []
        for i in range(frames_per_seq):
            img = np.full((size, size, 3), 120, dtype=np.uint8)
            draw = ImageDraw.Draw(Image.fromarray(img))
            slip = i >= frames_per_seq // 2
            speed = 2 if slip else 0
            cx = 20 + i * speed + seq * 3
            cy = 36 + seq * 5
            pil = Image.fromarray(img)
            draw = ImageDraw.Draw(pil)
            draw.rectangle([cx, cy, cx + 18, cy + 18], fill=(190, 190, 190))
            draw.ellipse([cx + 5, cy + 5, cx + 12, cy + 12], fill=(45, 45, 45))
            frame_bytes.append(image_to_png_bytes(np.asarray(pil)))
            indexes.append(frame_index)
            labels.append(int(slip))
            forces.append([0.0, float(i) * 0.05, 1.0 + float(seq) * 0.1])
            frame_index += 1
        trajectories[f"traj{seq:03d}"] = {
            "indexes": indexes,
            "slip_label": labels,
            "forces": forces,
        }
    with (raw_dir / "dataset_digit_00.pkl").open("wb") as f:
        pickle.dump(frame_bytes, f)
    with (raw_dir / "dataset_slip_forces.pkl").open("wb") as f:
        pickle.dump({"trajectories": trajectories, "in_contact": {}}, f)


def make_touchgo_frame(size: int, t: int, seq: int, num_markers_side: int = 4) -> np.ndarray:
    img = np.full((size, size, 3), 165, dtype=np.uint8)
    pil = Image.fromarray(img)
    draw = ImageDraw.Draw(pil)
    radius = 3
    xs = np.linspace(28, size - 28, num_markers_side)
    ys = np.linspace(28, size - 28, num_markers_side)
    dx = np.sin(t / 7.0 + seq) * 4.0 + t * 0.08
    dy = np.cos(t / 8.0 + seq) * 3.0
    for y in ys:
        for x in xs:
            px = float(x + dx + 0.5 * np.sin(y))
            py = float(y + dy)
            draw.ellipse([px - radius, py - radius, px + radius, py + radius], fill=(25, 25, 25))
    draw.rectangle([10 + t, 10 + seq * 5, 20 + t, 20 + seq * 5], fill=(210, 210, 210))
    return np.asarray(pil)


def write_mp4(path: Path, frames: list[np.ndarray], fps: float) -> None:
    import cv2

    ensure_dir(path.parent)
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"cannot create video writer for {path}")
    for frame in frames:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()


def make_touchgo_fixture(root: Path, num_sequences: int = 3, frames_per_seq: int = 36, size: int = 128) -> None:
    touch_root = ensure_dir(root / "touch_and_go")
    fps = 30.0
    timestamps = np.arange(frames_per_seq, dtype=np.float64) / fps
    for seq in range(num_sequences):
        seq_dir = ensure_dir(touch_root / f"object_{seq:02d}" / f"clip_{seq:02d}")
        frames = [make_touchgo_frame(size, i, seq) for i in range(frames_per_seq)]
        write_mp4(seq_dir / "gelsight.mp4", frames, fps=fps)
        np.save(seq_dir / "time2.npy", timestamps)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create tiny synthetic raw fixtures for pipeline tests.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tacbench-sequences", type=int, default=4)
    parser.add_argument("--touchgo-sequences", type=int, default=3)
    args = parser.parse_args()

    make_tacbench_fixture(args.output, num_sequences=args.tacbench_sequences)
    make_touchgo_fixture(args.output, num_sequences=args.touchgo_sequences)
    print(f"fixture raw data written under {args.output}")


if __name__ == "__main__":
    main()

