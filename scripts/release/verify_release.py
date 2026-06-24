from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.evaluation.verify_dataset import verify_marker, verify_slip


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checksums(root: Path) -> dict[str, int]:
    checksum_file = root / "SHA256SUMS.txt"
    if not checksum_file.exists():
        raise FileNotFoundError(f"missing checksum file: {checksum_file}")
    checked = 0
    missing = 0
    mismatched = 0
    for line in checksum_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split(maxsplit=1)
        path = root / rel
        if not path.exists():
            missing += 1
            print(f"MISSING {rel}")
            continue
        actual = sha256_file(path)
        checked += 1
        if actual != expected:
            mismatched += 1
            print(f"BAD {rel}")
    if missing or mismatched:
        raise AssertionError(f"checksum failed: missing={missing}, mismatched={mismatched}")
    return {"files_checked": checked, "missing": missing, "mismatched": mismatched}


def infer_task(root: Path) -> str:
    metadata_path = root / "metadata.json"
    if not metadata_path.exists():
        raise SystemExit("metadata.json not found; please pass --task explicitly")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    task = str(metadata.get("task", ""))
    if task not in {"slip_binary", "marker_displacement"}:
        raise SystemExit(f"cannot infer task from metadata.json: {task}")
    return task


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify a TacSpike release package.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--task", choices=["slip_binary", "marker_displacement"], default=None)
    parser.add_argument("--skip-checksum", action="store_true")
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    root = args.input.resolve()
    if not root.exists():
        raise SystemExit(f"release directory not found: {root}")
    task = args.task or infer_task(root)

    checksum_report = None
    if not args.skip_checksum:
        checksum_report = verify_checksums(root)
        print(f"checksum_ok={checksum_report}")

    if task == "slip_binary":
        schema_report = verify_slip(root, args.max_samples)
    else:
        schema_report = verify_marker(root, args.max_samples)
    print(json.dumps({"task": task, "checksum": checksum_report, "schema": schema_report}, ensure_ascii=False, indent=2))

    if schema_report.get("has_sequence_leakage"):
        raise SystemExit("sequence leakage detected")


if __name__ == "__main__":
    main()
