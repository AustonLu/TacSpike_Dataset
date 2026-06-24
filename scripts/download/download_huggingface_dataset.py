from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from spiketac_dataset.io import ensure_dir, write_json


def request_json(url: str) -> object:
    req = urllib.request.Request(url, headers={"User-Agent": "spiketac-dataset-downloader/0.1"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def file_url(repo: str, path: str) -> str:
    quoted = urllib.parse.quote(path)
    return f"https://huggingface.co/datasets/{repo}/resolve/main/{quoted}?download=true"


def download_file(url: str, output: Path, expected_size: int | None, retries: int = 100, timeout: int = 300) -> None:
    ensure_dir(output.parent)
    tmp = output.with_suffix(output.suffix + ".part")
    if output.exists() and expected_size is not None and output.stat().st_size == expected_size:
        return
    if output.exists() and expected_size is None:
        return
    if tmp.exists() and expected_size is not None:
        tmp_size = tmp.stat().st_size
        if tmp_size == expected_size:
            tmp.replace(output)
            return
        if tmp_size > expected_size:
            tmp.unlink()

    for attempt in range(1, retries + 1):
        existing = tmp.stat().st_size if tmp.exists() else 0
        headers = {"User-Agent": "spiketac-dataset-downloader/0.1"}
        mode = "ab" if existing > 0 else "wb"
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                if existing > 0 and getattr(r, "status", None) == 200:
                    mode = "wb"
                with tmp.open(mode) as f:
                    while True:
                        chunk = r.read(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
            size = tmp.stat().st_size
            if expected_size is not None and size == expected_size:
                tmp.replace(output)
                return
            if expected_size is not None and size > expected_size:
                tmp.unlink()
                raise RuntimeError(f"size mismatch for {output}: got {size}, expected {expected_size}")
            if expected_size is None:
                tmp.replace(output)
                return
            raise RuntimeError(f"size mismatch for {output}: got {size}, expected {expected_size}")
        except Exception as exc:
            if attempt == retries:
                raise
            wait = min(60, 2**attempt)
            print(f"retry {attempt}/{retries} for {output.name}: {exc}; sleeping {wait}s", flush=True)
            time.sleep(wait)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download selected files from a HuggingFace dataset repository.")
    parser.add_argument("--repo", default="facebook/digit-force-estimation")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--include", default=".pkl", help="Comma-separated path substrings. Default downloads pkl files.")
    parser.add_argument("--exclude", default="assets/,README.md,.gitattributes,org_", help="Comma-separated path substrings.")
    parser.add_argument("--limit-files", type=int, default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--retries", type=int, default=100)
    parser.add_argument("--timeout", type=int, default=300, help="Per-socket timeout in seconds.")
    args = parser.parse_args()

    tree_url = f"https://huggingface.co/api/datasets/{args.repo}/tree/main?recursive=1"
    items = request_json(tree_url)
    include = [s for s in args.include.split(",") if s]
    exclude = [s for s in args.exclude.split(",") if s]
    files = [
        item
        for item in items
        if item.get("type") == "file"
        and (not include or any(token in item["path"] for token in include))
        and not any(token in item["path"] for token in exclude)
    ]
    files = sorted(files, key=lambda x: x["path"])
    if args.limit_files is not None:
        files = files[: args.limit_files]

    manifest = []
    total = sum(int(item.get("size") or 0) for item in files)
    print(f"downloading {len(files)} files from {args.repo}, total {total / 1e9:.2f} GB")
    if args.workers <= 1:
        for idx, item in enumerate(files, start=1):
            rel = Path(item["path"])
            out = args.output / rel
            size = int(item.get("size") or 0)
            print(f"[{idx}/{len(files)}] {item['path']} ({size / 1e6:.1f} MB)", flush=True)
            download_file(file_url(args.repo, item["path"]), out, size, retries=args.retries, timeout=args.timeout)
            manifest.append({"path": item["path"], "size": size, "url": file_url(args.repo, item["path"])})
    else:
        def fetch(idx: int, item: dict) -> dict:
            rel = Path(item["path"])
            out = args.output / rel
            size = int(item.get("size") or 0)
            download_file(file_url(args.repo, item["path"]), out, size, retries=args.retries, timeout=args.timeout)
            return {"idx": idx, "path": item["path"], "size": size, "url": file_url(args.repo, item["path"])}

        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
            futures = {executor.submit(fetch, idx, item): (idx, item) for idx, item in enumerate(files, start=1)}
            for future in as_completed(futures):
                idx, item = futures[future]
                result = future.result()
                print(f"[{idx}/{len(files)}] done {item['path']} ({result['size'] / 1e6:.1f} MB)", flush=True)
                manifest.append({"path": result["path"], "size": result["size"], "url": result["url"]})

    write_json(args.output / "_download_manifest.json", {"repo": args.repo, "files": manifest, "total_bytes": total})
    print(f"downloaded {len(files)} files to {args.output}")


if __name__ == "__main__":
    main()
