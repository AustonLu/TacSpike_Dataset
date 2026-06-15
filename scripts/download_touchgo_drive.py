from __future__ import annotations

import argparse
import csv
import re
import sys
import time
import traceback
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spiketac_dataset.io import ensure_dir, sanitize_id, write_json


ENTRY_RE = re.compile(
    r'id="entry-([^"]+)".*?<a href="([^"]+)".*?<div class="flip-entry-title">(.*?)</div>.*?'
    r'<div class="flip-entry-last-modified"><div>(.*?)</div>',
    re.S,
)


def fetch_folder_entries(folder_id: str, retries: int = 5) -> list[tuple[str, str, str, str]]:
    url = f"https://drive.google.com/embeddedfolderview?id={folder_id}#list"
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            html = urllib.request.urlopen(req, timeout=120).read().decode("utf-8", "ignore")
            return [(fid, href, title, modified) for fid, href, title, modified in ENTRY_RE.findall(html)]
        except Exception:
            if attempt == retries:
                raise
            time.sleep(min(60, 2**attempt))
    return []


def download_with_gdown(file_id: str, output: Path, retries: int = 5, overwrite: bool = False) -> None:
    import gdown

    ensure_dir(output.parent)
    if output.exists() and output.stat().st_size > 0 and not overwrite:
        return
    if overwrite and output.exists():
        output.unlink()
    for attempt in range(1, retries + 1):
        try:
            result = gdown.download(id=file_id, output=str(output), quiet=False, use_cookies=False, resume=True)
            if result is None or not output.exists() or output.stat().st_size == 0:
                raise RuntimeError(f"gdown failed for {file_id}")
            return
        except Exception as exc:
            if attempt == retries:
                raise
            wait = min(60, 2**attempt)
            print(f"retry {attempt}/{retries} for {output}: {exc}; sleeping {wait}s", flush=True)
            time.sleep(wait)


def download_direct(file_id: str, output: Path, retries: int = 5, overwrite: bool = False) -> None:
    ensure_dir(output.parent)
    if output.exists() and output.stat().st_size > 0 and not overwrite:
        return
    tmp = output.with_suffix(output.suffix + ".part")
    if overwrite:
        if output.exists():
            output.unlink()
        if tmp.exists():
            tmp.unlink()
    url = f"https://drive.google.com/uc?id={urllib.parse.quote(file_id)}&export=download"
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                content_type = r.headers.get("content-type", "")
                if "text/html" in content_type.lower():
                    raise RuntimeError(f"unexpected HTML response for {file_id}")
                with tmp.open("wb") as f:
                    while True:
                        chunk = r.read(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
            if not tmp.exists() or tmp.stat().st_size == 0:
                raise RuntimeError(f"empty download for {file_id}")
            tmp.replace(output)
            return
        except Exception as exc:
            if "unexpected HTML response" in str(exc):
                raise
            if attempt == retries:
                raise
            wait = min(60, 2**attempt)
            print(f"direct retry {attempt}/{retries} for {output}: {exc}; sleeping {wait}s", flush=True)
            time.sleep(wait)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Touch-and-Go GelSight files from the public Google Drive folder.")
    parser.add_argument("--dataset-folder-id", default="1rGvPowrIsnZYqCrTt0EIwpOgmJRL0IC_")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--targets", nargs="+", default=["gelsight.mp4", "time2.npy"])
    parser.add_argument("--limit-sequences", type=int, default=None)
    parser.add_argument("--only-sequences", nargs="*", default=None)
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--prefer-gdown", action="store_true")
    args = parser.parse_args()

    clip_entries = fetch_folder_entries(args.dataset_folder_id)
    clip_entries = [(fid, href, title, modified) for fid, href, title, modified in clip_entries if "/drive/folders/" in href]
    if args.limit_sequences is not None:
        clip_entries = clip_entries[: args.limit_sequences]
    if args.only_sequences:
        wanted = set(args.only_sequences)
        clip_entries = [(fid, href, title, modified) for fid, href, title, modified in clip_entries if sanitize_id(title) in wanted]
    if not clip_entries:
        raise SystemExit("no clip folders found")

    manifest_rows = []
    failures = []
    for seq_idx, (folder_id, _, title, _) in enumerate(clip_entries, start=1):
        sequence_id = sanitize_id(title)
        print(f"[{seq_idx}/{len(clip_entries)}] {sequence_id}", flush=True)
        file_entries = fetch_folder_entries(folder_id)
        file_by_name = {name: fid for fid, _, name, _ in file_entries}
        seq_dir = ensure_dir(args.output / sequence_id)
        for target in args.targets:
            if target not in file_by_name:
                print(f"  missing {target}", flush=True)
                continue
            out = seq_dir / target
            manifest_rows.append(
                {
                    "sequence_id": sequence_id,
                    "folder_id": folder_id,
                    "file_name": target,
                    "file_id": file_by_name[target],
                    "path": str(out.relative_to(args.output)),
                }
            )
            if not args.metadata_only:
                print(f"  downloading {target}", flush=True)
                try:
                    if args.prefer_gdown:
                        download_with_gdown(file_by_name[target], out, overwrite=args.overwrite)
                    else:
                        try:
                            download_direct(file_by_name[target], out, overwrite=args.overwrite)
                        except Exception:
                            download_with_gdown(file_by_name[target], out, overwrite=args.overwrite)
                except Exception as exc:
                    failures.append(
                        {
                            "sequence_id": sequence_id,
                            "file_name": target,
                            "file_id": file_by_name[target],
                            "path": str(out.relative_to(args.output)),
                            "error": repr(exc),
                        }
                    )
                    print(f"  failed {target}: {exc}", flush=True)
                    if not args.continue_on_error:
                        raise

    ensure_dir(args.output)
    with (args.output / "_drive_manifest.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sequence_id", "folder_id", "file_name", "file_id", "path"])
        writer.writeheader()
        writer.writerows(manifest_rows)
    with (args.output / "_drive_failures.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sequence_id", "file_name", "file_id", "path", "error"])
        writer.writeheader()
        writer.writerows(failures)
    write_json(
        args.output / "_drive_summary.json",
        {
            "dataset_folder_id": args.dataset_folder_id,
            "num_clip_folders": len(clip_entries),
            "targets": args.targets,
            "num_manifest_rows": len(manifest_rows),
            "num_failures": len(failures),
            "metadata_only": bool(args.metadata_only),
        },
    )
    print(f"wrote Touch-and-Go files/manifest to {args.output}")


if __name__ == "__main__":
    main()
