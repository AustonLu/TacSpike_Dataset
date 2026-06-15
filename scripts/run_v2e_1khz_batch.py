from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from tqdm import tqdm


def run_one(args: argparse.Namespace, seq_dir: Path, out_dir: Path) -> bool:
    out_dir.mkdir(parents=True, exist_ok=True)
    h5_path = out_dir / "events.h5"
    cmd = [
        sys.executable,
        str(args.v2e / "v2e.py"),
        "-i",
        str(seq_dir),
        "--overwrite",
        "--output_folder",
        str(out_dir),
        "--dvs_h5",
        str(h5_path),
        "--timestamp_resolution",
        f"{args.timestamp_resolution_ms / 1000.0:.6f}",
        "--auto_timestamp_resolution",
        "False",
        "--pos_thres",
        str(args.pos_thres),
        "--neg_thres",
        str(args.neg_thres),
        "--sigma_thres",
        str(args.sigma_thres),
        "--cutoff_hz",
        str(args.cutoff_hz),
        "--input_frame_rate",
        str(args.input_frame_rate),
        "--no_preview",
        "--skip_video_output",
    ]
    if args.slomo_model is not None:
        cmd.extend(["--slomo_model", str(args.slomo_model)])
    if args.disable_slomo:
        cmd.append("--disable_slomo")
    result = subprocess.run(cmd, cwd=str(args.v2e), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (out_dir / "v2e_1khz.log").write_text(result.stdout, encoding="utf-8", errors="replace")
    return result.returncode == 0 and h5_path.exists()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run upstream v2e on frame directories with 1 ms timestamp resolution.")
    parser.add_argument("--input_frames", required=True, type=Path)
    parser.add_argument("--output_events", required=True, type=Path)
    parser.add_argument("--v2e", required=True, type=Path, help="Path to cloned SensorsINI/v2e repository.")
    parser.add_argument("--slomo-model", type=Path, default=None)
    parser.add_argument("--timestamp-resolution-ms", type=float, default=1.0)
    parser.add_argument("--input-frame-rate", type=float, default=30.0)
    parser.add_argument("--pos-thres", type=float, default=0.12)
    parser.add_argument("--neg-thres", type=float, default=0.12)
    parser.add_argument("--sigma-thres", type=float, default=0.03)
    parser.add_argument("--cutoff-hz", type=float, default=30.0)
    parser.add_argument("--disable-slomo", action="store_true", help="Debug only: disables v2e interpolation, so output is not true 1kHz.")
    parser.add_argument("--limit-sequences", type=int, default=None)
    args = parser.parse_args()

    if args.timestamp_resolution_ms != 1.0:
        raise SystemExit("this dataset version expects --timestamp-resolution-ms 1.0")
    if not (args.v2e / "v2e.py").exists():
        raise SystemExit(f"v2e.py not found under {args.v2e}")
    seq_dirs = sorted(p for p in args.input_frames.iterdir() if p.is_dir())
    if args.limit_sequences is not None:
        seq_dirs = seq_dirs[: args.limit_sequences]
    if not seq_dirs:
        raise SystemExit(f"no frame sequences under {args.input_frames}")

    ok = 0
    failed: list[str] = []
    for seq_dir in tqdm(seq_dirs, desc="v2e 1khz", unit="seq"):
        if run_one(args, seq_dir, args.output_events / seq_dir.name):
            ok += 1
        else:
            failed.append(seq_dir.name)
    if failed:
        (args.output_events / "_failed_sequences.txt").write_text("\n".join(failed) + "\n", encoding="utf-8")
    print(f"v2e 1kHz conversion complete: ok={ok}, failed={len(failed)}, output={args.output_events}")
    if failed:
        raise SystemExit(f"{len(failed)} v2e conversions failed; see _failed_sequences.txt and per-sequence v2e_1khz.log")


if __name__ == "__main__":
    main()
