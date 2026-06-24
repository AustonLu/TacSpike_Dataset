from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT_FILES = (
    "summary.json",
    "verification_report.json",
    "baseline_report.json",
)

MANIFEST_FILES = (
    "manifest_sequences.csv",
    "manifest_windows.csv",
)

SPLITS = ("train", "val", "test")

RELEASE_REPO_OWNER = "AustonLu"
CODE_REPOSITORY = "https://github.com/AustonLu/TacSpike_Dataset"
RELEASE_DATE = "2026-06-24"


TASK_CONFIGS: dict[str, dict[str, Any]] = {
    "slip_binary": {
        "dataset_slug": "tacspike-slip-detection-1khz",
        "release_dir_name": "tacspike-slip-detection-1khz-{version}",
        "title": "TacSpike Slip Detection 1kHz",
        "task_name_zh": "滑移二分类",
        "hf_repo": f"{RELEASE_REPO_OWNER}/tacspike-slip-detection-1khz",
        "source_dataset": "TacBench/Sparsh tactile frames",
        "label_description": "当前 1kHz 标签时刻的 slip / no-slip 二分类标签。",
        "label_fields": ["slip"],
        "hf_tags": [
            "tactile-sensing",
            "event-camera",
            "dvs",
            "spiking-neural-networks",
            "slip-detection",
            "hdf5",
        ],
        "notes": [
            "滑移类别不均衡，发布版应同时报告 precision、recall、F1 和 PR-AUC。",
            "当前 CNN baseline 用于验证数据读取和训练流程，不代表最终 SNN 性能。",
        ],
    },
    "marker_displacement": {
        "dataset_slug": "tacspike-marker-displacement-1khz",
        "release_dir_name": "tacspike-marker-displacement-1khz-{version}",
        "title": "TacSpike Marker Displacement 1kHz",
        "task_name_zh": "marker displacement field 回归",
        "hf_repo": f"{RELEASE_REPO_OWNER}/tacspike-marker-displacement-1khz",
        "source_dataset": "Touch-and-Go GelSight videos and marker tracking",
        "label_description": "当前 marker displacement 和相对 20ms 前状态的 incremental displacement。",
        "label_fields": [
            "marker_ref",
            "marker_cur",
            "marker_disp_abs",
            "marker_disp_inc",
            "valid_mask",
        ],
        "hf_tags": [
            "tactile-sensing",
            "event-camera",
            "dvs",
            "spiking-neural-networks",
            "marker-tracking",
            "displacement-field",
            "hdf5",
        ],
        "notes": [
            "不同 sequence 的 marker 数量不同，训练和评估时必须使用 valid_mask。",
            "20ms incremental displacement 中近零运动占比较高，应报告 displacement magnitude 分桶指标。",
        ],
    },
}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def safe_remove_existing(path: Path, output_root: Path, release_name: str) -> None:
    resolved = path.resolve()
    root = output_root.resolve()
    if not str(resolved).startswith(str(root) + os.sep):
        raise RuntimeError(f"refusing to delete path outside output root: {resolved}")
    if resolved.name != release_name:
        raise RuntimeError(f"refusing to delete unexpected release directory: {resolved}")
    shutil.rmtree(resolved)


def copy_or_link(src: Path, dst: Path, mode: str) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "copy":
        shutil.copy2(src, dst)
        return "copy"
    if mode == "symlink":
        os.symlink(src, dst)
        return "symlink"
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return "hardlink"
        except OSError:
            shutil.copy2(src, dst)
            return "copy_fallback"
    raise ValueError(f"unknown copy mode: {mode}")


def rewrite_manifest(src: Path, dst: Path) -> None:
    with src.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    if "sequence_path" in fieldnames:
        for row in rows:
            split = row.get("split", "")
            seq_id = row.get("sequence_id", "")
            original = row.get("sequence_path", "")
            name = Path(original).name if original else f"{seq_id}.h5"
            if not name.endswith(".h5") and seq_id:
                name = f"{seq_id}.h5"
            row["sequence_path"] = str(Path("sequences") / split / name).replace("\\", "/")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_size(path: Path) -> int:
    return int(path.stat().st_size)


def iter_release_files(root: Path) -> list[Path]:
    paths = [p for p in root.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt"]
    return sorted(paths, key=lambda p: p.relative_to(root).as_posix())


def write_checksums(root: Path) -> dict[str, Any]:
    rows: list[str] = []
    files: list[dict[str, Any]] = []
    total_size = 0
    for path in iter_release_files(root):
        rel = path.relative_to(root).as_posix()
        digest = sha256_file(path)
        size = file_size(path)
        total_size += size
        rows.append(f"{digest}  {rel}")
        files.append({"path": rel, "sha256": digest, "size_bytes": size})
    (root / "SHA256SUMS.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return {"num_files": len(files), "total_size_bytes": total_size, "files": files}


def git_commit(repo_root: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        return result.stdout.strip()
    except Exception:
        return ""


def count_sequences(stage_root: Path) -> dict[str, int]:
    return {split: len(list((stage_root / "sequences" / split).glob("*.h5"))) for split in SPLITS}


def build_metadata(
    task: str,
    version: str,
    source_root: Path,
    stage_root: Path,
    summary: dict[str, Any],
    verification: dict[str, Any],
    baseline: dict[str, Any],
    code_commit: str,
) -> dict[str, Any]:
    cfg = TASK_CONFIGS[task]
    metadata: dict[str, Any] = {
        "name": cfg["dataset_slug"],
        "title": cfg["title"],
        "version": version,
        "task": task,
        "task_name_zh": cfg["task_name_zh"],
        "format": summary.get("format"),
        "event_source": summary.get("event_source"),
        "timestamp_resolution_ms": summary.get("timestamp_resolution_ms"),
        "window_ms": summary.get("window_ms"),
        "stride_ms": summary.get("stride_ms"),
        "bins": summary.get("bins"),
        "height": 128,
        "width": 128,
        "voxel_shape": [int(summary.get("bins", 20)), 2, 128, 128],
        "source_dataset": cfg["source_dataset"],
        "huggingface_repo": cfg["hf_repo"],
        "code_repository": CODE_REPOSITORY,
        "source_directory": source_root.name,
        "release_directory": stage_root.name,
        "num_sequences": summary.get("num_sequences"),
        "num_sequences_by_split": count_sequences(stage_root),
        "num_windows": summary.get("num_windows"),
        "split_counts": summary.get("split_counts"),
        "label_fields": cfg["label_fields"],
        "label_description": cfg["label_description"],
        "verification": verification,
        "baseline": baseline,
        "checksums": {
            "sha256_file": "SHA256SUMS.txt",
        },
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "created_with_commit": code_commit,
        "license": "other; see DATA_LICENSE and LICENSE",
        "citation": "see CITATION.cff",
        "data_license_file": "DATA_LICENSE",
        "citation_file": "CITATION.cff",
        "source_license_status": "pending_manual_confirmation_before_public_redistribution",
        "release_status": "hf_staging",
    }
    if task == "slip_binary":
        metadata.update(
            {
                "num_slip_windows": summary.get("num_slip_windows"),
                "num_no_slip_windows": summary.get("num_no_slip_windows"),
                "class_ratio_slip": summary.get("class_ratio_slip"),
            }
        )
    if task == "marker_displacement":
        metadata.update(
            {
                "k_ms": summary.get("k_ms"),
                "mean_valid_marker_ratio": summary.get("mean_valid_marker_ratio"),
                "mean_incremental_epe_px": summary.get("mean_incremental_epe_px"),
            }
        )
    return metadata


def format_split_counts(split_counts: dict[str, Any] | None) -> str:
    split_counts = split_counts or {}
    return " / ".join(f"{split}: {split_counts.get(split, 0)}" for split in SPLITS)


def yaml_list(values: list[str]) -> str:
    return "\n".join(f"- {value}" for value in values)


def json_block(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)


def build_common_schema_section(task: str) -> str:
    label_keys = "\n".join(f"    {key}" for key in TASK_CONFIGS[task]["label_fields"])
    return f"""## HDF5 结构

每个 sequence 文件是一个独立 HDF5 文件，根属性中包含 `sequence_id`、`format`、`height`、`width`、`bins`、`window_ms`、`stride_ms` 等字段。

```text
events/
  t                         # float64, 秒，1ms 网格上的事件时间戳
  x                         # int, [0, width)
  y                         # int, [0, height)
  p                         # int, 0/1 polarity
windows/
  t_start                   # 每个训练窗口起点
  t_end                     # 每个训练窗口终点
  t_label                   # 该窗口对应的标签时刻
  event_count               # 该窗口内事件数
label/
{label_keys}
```

默认输入语义是：对每个 `windows[i]`，取 `[t_start[i], t_end[i]]` 内的事件，动态 voxelize 成 `(20, 2, 128, 128)`；窗口长度为 20ms，stride 为 1ms。
"""


def build_hf_readme(task: str, metadata: dict[str, Any], summary: dict[str, Any]) -> str:
    cfg = TASK_CONFIGS[task]
    notes = "\n".join(f"- {item}" for item in cfg["notes"])
    baseline = metadata.get("baseline", {})
    extra_stats = ""
    if task == "slip_binary":
        extra_stats = f"""
## 类别统计

```text
num_slip_windows: {summary.get("num_slip_windows")}
num_no_slip_windows: {summary.get("num_no_slip_windows")}
class_ratio_slip: {summary.get("class_ratio_slip")}
```
"""
        quickstart_name = "quickstart_slip.py"
    else:
        extra_stats = f"""
## Marker 标签统计

```text
k_ms: {summary.get("k_ms")}
mean_valid_marker_ratio: {summary.get("mean_valid_marker_ratio")}
mean_incremental_epe_px: {summary.get("mean_incremental_epe_px")}
```
"""
        quickstart_name = "quickstart_marker.py"

    return f"""---
pretty_name: {cfg["title"]}
language:
- zh
- en
license: other
size_categories:
- 10M<n<100M
tags:
{yaml_list(cfg["hf_tags"])}
---

# {cfg["title"]}

## 数据集简介

这是 TacSpike 项目的 1kHz 视触觉事件数据集发布版，任务为 **{cfg["task_name_zh"]}**。数据由原始触觉帧/视频经过 `v2e + SuperSloMo` 生成 1kHz DVS-like 事件，再按 20ms window 和 1ms stride 整理成 sequence HDF5。

```text
dataset: {metadata["name"]}
version: {metadata["version"]}
task: {metadata["task"]}
event_source: {metadata["event_source"]}
timestamp_resolution_ms: {metadata["timestamp_resolution_ms"]}
window_ms: {metadata["window_ms"]}
stride_ms: {metadata["stride_ms"]}
bins: {metadata["bins"]}
voxel_shape: {metadata["voxel_shape"]}
source_dataset: {metadata["source_dataset"]}
```

## 文件结构

```text
README.md                         # Hugging Face dataset card
README_DATA.md                    # 数据包内说明
VERSION
metadata.json
SHA256SUMS.txt
summary.json
manifest_sequences.csv
manifest_windows.csv
verification_report.json
baseline_report.json
DATA_LICENSE
LICENSE
CITATION.cff
examples/
  inspect_h5_schema.py
  quickstart_slip.py
  quickstart_marker.py
sequences/
  train/{{sequence_id}}.h5
  val/{{sequence_id}}.h5
  test/{{sequence_id}}.h5
```

## 数据规模

```text
num_sequences: {metadata["num_sequences"]}
num_sequences_by_split: {metadata["num_sequences_by_split"]}
num_windows: {metadata["num_windows"]}
split_counts: {format_split_counts(metadata.get("split_counts"))}
mean_event_count_per_window: {summary.get("mean_event_count_per_window")}
empty_window_ratio: {summary.get("empty_window_ratio")}
```
{extra_stats}
{build_common_schema_section(task)}

## 快速使用

安装最小依赖：

```bash
python -m pip install numpy h5py
```

在下载后的数据集根目录运行：

```bash
python examples/inspect_h5_schema.py --data-root .
python examples/{quickstart_name} --data-root .
```

如果在代码仓库中使用完整工具链，可以运行：

```bash
python scripts/evaluation/verify_dataset.py --input /path/to/dataset --task {task}
python scripts/evaluation/train_baseline.py --input /path/to/dataset --task {task} --max-train-samples 2000 --max-eval-samples 500 --epochs 1
```

## Baseline

`baseline_report.json` 中记录的是轻量 CNN baseline，主要用于验证数据读取、label 对齐和训练流程，不代表最终 SNN 性能。

```json
{json_block(baseline)}
```

## 校验

下载或迁移数据后建议先做校验：

```bash
sha256sum -c SHA256SUMS.txt
python examples/inspect_h5_schema.py --data-root .
```

## 已知限制

{notes}

- 本数据集是由现有触觉数据集派生得到的事件数据，正式公开使用时应同时遵守原始数据集、`v2e`、`SuperSloMo` 及本发布包的许可要求。
- 当前数据标签和事件均按 1ms 时间栅格组织，适合 1kHz 级滑移检测或触觉运动估计实验；如果模型使用不同采样频率，需要显式重新定义 window/stride。

## 许可

本数据集使用 `license: other`。数据文件是派生数据，二次分发和使用须遵守原始数据集及相关工具/模型权重的许可。详见 `DATA_LICENSE` 和 `LICENSE`。在原始数据许可完全确认之前，不应把本发布包标成 MIT、Apache、CC-BY 或 CC0。

## 引用

请引用 `CITATION.cff` 中的 TacSpike 数据集条目，并同时引用对应的原始数据集、`v2e` 和 `SuperSloMo`。后续论文/DOI 确定后，应更新本 dataset card、`CITATION.cff` 和 GitHub README。
"""


def build_data_license(task: str, metadata: dict[str, Any]) -> str:
    cfg = TASK_CONFIGS[task]
    return f"""TacSpike 数据集数据许可说明

数据集：{cfg["title"]}
版本：{metadata["version"]}
Hugging Face repo：{cfg["hf_repo"]}

本发布包中的 HDF5 数据是从现有触觉数据集派生得到的 1kHz DVS-like 事件数据，不是原始采集数据的全新独立版权声明。

使用和再分发本数据集时，用户需要同时遵守：

1. 原始数据集的许可和引用要求：{cfg["source_dataset"]}。
2. v2e 事件模拟工具及其依赖的许可要求。
3. SuperSloMo 插帧代码和模型权重的许可要求。
4. TacSpike 项目后续正式论文、数据集页面和 DOI 中给出的补充条款。

当前 release 使用 Hugging Face 的 `license: other` 标记。除非原始数据集和派生数据再分发许可已经逐项确认，不应将本数据集重新标记为 MIT、Apache、CC-BY、CC0 或其他开放许可。

允许的推荐用途：

- 学术研究和可复现实验。
- 视触觉事件预处理、SNN/CNN baseline、滑移检测和 marker displacement 研究。
- 在论文或项目中引用本数据集及其原始来源。

发布前仍需人工确认的事项：

- 原始数据集是否允许公开再分发派生 HDF5 数据。
- v2e + SuperSloMo 相关代码、模型权重是否允许用于公开派生数据集。
- 最终论文和项目主页的规范引用格式。
"""


def build_license_notice(task: str, metadata: dict[str, Any]) -> str:
    cfg = TASK_CONFIGS[task]
    return f"""TacSpike Dataset Release License Notice

Dataset: {cfg["title"]}
Version: {metadata["version"]}

This release contains derived tactile event data, metadata, manifests, checksums, and minimal usage examples.

The derived data is distributed under `license: other` and is subject to the terms of the original source dataset and the tools used to generate the event streams. See DATA_LICENSE for the Chinese release license notes.

The small example scripts included under examples/ are provided for dataset inspection and reproducibility. They may be reused with attribution to the TacSpike Dataset project.
"""


def build_citation(task: str, metadata: dict[str, Any]) -> str:
    cfg = TASK_CONFIGS[task]
    return f"""cff-version: 1.2.0
message: "如果使用该数据集，请引用 TacSpike 数据集条目，并同时引用原始数据集、v2e 和 SuperSloMo。"
title: "{cfg["title"]}"
version: "{metadata["version"]}"
date-released: "{RELEASE_DATE}"
authors:
  - name: "TacSpike contributors"
repository-code: "{CODE_REPOSITORY}"
url: "https://huggingface.co/datasets/{cfg["hf_repo"]}"
abstract: "1kHz DVS-like tactile event dataset generated with v2e + SuperSloMo for {cfg["task_name_zh"]}."
keywords:
  - tactile sensing
  - event camera
  - DVS
  - spiking neural network
  - HDF5
"""


def quickstart_common() -> str:
    return """from __future__ import annotations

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
"""


def build_quickstart_slip() -> str:
    return quickstart_common() + """
import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Read one TacSpike slip detection window.")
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
        label = int(h5["label/slip"][index])
        print(f"sequence={path.name}")
        print(f"window_index={index}")
        print(f"voxel_shape={voxel.shape}")
        print(f"event_count={len(events['t'])}")
        print(f"slip_label={label}")


if __name__ == "__main__":
    main()
"""


def build_quickstart_marker() -> str:
    return quickstart_common() + """
import argparse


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
"""


def build_inspect_h5_schema() -> str:
    return """from __future__ import annotations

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
"""


def write_release_docs(stage_root: Path, task: str, metadata: dict[str, Any], summary: dict[str, Any]) -> None:
    (stage_root / "README.md").write_text(build_hf_readme(task, metadata, summary), encoding="utf-8")
    (stage_root / "DATA_LICENSE").write_text(build_data_license(task, metadata), encoding="utf-8")
    (stage_root / "LICENSE").write_text(build_license_notice(task, metadata), encoding="utf-8")
    (stage_root / "CITATION.cff").write_text(build_citation(task, metadata), encoding="utf-8")
    examples = stage_root / "examples"
    examples.mkdir(parents=True, exist_ok=True)
    (examples / "quickstart_slip.py").write_text(build_quickstart_slip(), encoding="utf-8")
    (examples / "quickstart_marker.py").write_text(build_quickstart_marker(), encoding="utf-8")
    (examples / "inspect_h5_schema.py").write_text(build_inspect_h5_schema(), encoding="utf-8")


def build_readme(task: str, metadata: dict[str, Any], summary: dict[str, Any]) -> str:
    cfg = TASK_CONFIGS[task]
    notes = "\n".join(f"- {item}" for item in cfg["notes"])
    extra = ""
    if task == "slip_binary":
        extra = f"""
## 类别统计

```text
num_slip_windows: {summary.get("num_slip_windows")}
num_no_slip_windows: {summary.get("num_no_slip_windows")}
class_ratio_slip: {summary.get("class_ratio_slip")}
```
"""
    elif task == "marker_displacement":
        extra = f"""
## Marker 标签统计

```text
k_ms: {summary.get("k_ms")}
mean_valid_marker_ratio: {summary.get("mean_valid_marker_ratio")}
mean_incremental_epe_px: {summary.get("mean_incremental_epe_px")}
```
"""
    return f"""# {cfg["title"]}

## 数据集说明

这是 TacSpike 1kHz 视触觉事件数据的发布 staging 包。

```text
dataset: {metadata["name"]}
version: {metadata["version"]}
task: {metadata["task"]}
event_source: {metadata["event_source"]}
timestamp_resolution_ms: {metadata["timestamp_resolution_ms"]}
window_ms: {metadata["window_ms"]}
stride_ms: {metadata["stride_ms"]}
bins: {metadata["bins"]}
voxel_shape: {metadata["voxel_shape"]}
```

## 文件结构

```text
README_DATA.md
VERSION
metadata.json
SHA256SUMS.txt
summary.json
manifest_sequences.csv
manifest_windows.csv
verification_report.json
baseline_report.json
README.md
DATA_LICENSE
LICENSE
CITATION.cff
examples/
  inspect_h5_schema.py
  quickstart_slip.py
  quickstart_marker.py
sequences/
  train/{{sequence_id}}.h5
  val/{{sequence_id}}.h5
  test/{{sequence_id}}.h5
```

## 样本语义

输入是当前标签时刻之前 20ms 的 DVS 事件窗口。训练时可以根据 `windows/t_start` 和 `windows/t_end` 从 `events/t,x,y,p` 中选取事件，并动态 voxelize 为 `(20, 2, 128, 128)`。

标签：{cfg["label_description"]}

## 规模

```text
num_sequences: {metadata["num_sequences"]}
num_windows: {metadata["num_windows"]}
split_counts: {format_split_counts(metadata.get("split_counts"))}
mean_event_count_per_window: {summary.get("mean_event_count_per_window")}
empty_window_ratio: {summary.get("empty_window_ratio")}
```
{extra}
## 校验

下载或移动数据后，应先执行 SHA256 校验，再运行数据集 schema 校验。

```bash
sha256sum -c SHA256SUMS.txt
python scripts/evaluation/verify_dataset.py --input /path/to/this_release --task {task}
```

## 注意事项

{notes}

## 许可和引用

本发布包使用 Hugging Face `license: other`，因为数据是从现有触觉数据集和 v2e + SuperSloMo 工具链派生得到的。正式公开使用时请阅读 `DATA_LICENSE`、`LICENSE` 和 `CITATION.cff`，并同时引用原始数据集、v2e、SuperSloMo 与 TacSpike 数据集。
"""


def stage_dataset(args: argparse.Namespace, task: str) -> Path:
    cfg = TASK_CONFIGS[task]
    source_root = args.input.resolve()
    if not source_root.exists():
        raise SystemExit(f"input dataset not found: {source_root}")
    output_root = args.output_root.resolve()
    release_name = cfg["release_dir_name"].format(version=args.version)
    stage_root = output_root / release_name
    if stage_root.exists():
        if not args.overwrite:
            raise SystemExit(f"release directory already exists: {stage_root}; pass --overwrite to replace it")
        safe_remove_existing(stage_root, output_root, release_name)
    stage_root.mkdir(parents=True, exist_ok=False)

    for filename in ROOT_FILES:
        src = source_root / filename
        if not src.exists():
            raise SystemExit(f"required file missing: {src}")
        copy_or_link(src, stage_root / filename, args.copy_mode)

    for filename in MANIFEST_FILES:
        src = source_root / filename
        if not src.exists():
            raise SystemExit(f"required manifest missing: {src}")
        rewrite_manifest(src, stage_root / filename)

    link_counts: dict[str, int] = {}
    for split in SPLITS:
        split_src = source_root / "sequences" / split
        if not split_src.exists():
            raise SystemExit(f"required split directory missing: {split_src}")
        for h5_path in sorted(split_src.glob("*.h5")):
            mode_used = copy_or_link(h5_path, stage_root / "sequences" / split / h5_path.name, args.copy_mode)
            link_counts[mode_used] = link_counts.get(mode_used, 0) + 1

    summary = read_json(stage_root / "summary.json")
    verification = read_json(stage_root / "verification_report.json")
    baseline = read_json(stage_root / "baseline_report.json")
    metadata = build_metadata(
        task=task,
        version=args.version,
        source_root=source_root,
        stage_root=stage_root,
        summary=summary,
        verification=verification,
        baseline=baseline,
        code_commit=args.code_commit or git_commit(Path(__file__).resolve().parents[2]),
    )
    metadata["file_materialization"] = link_counts
    write_json(stage_root / "metadata.json", metadata)
    (stage_root / "VERSION").write_text(f"{args.version}\n", encoding="utf-8")
    (stage_root / "README_DATA.md").write_text(build_readme(task, metadata, summary), encoding="utf-8")
    write_release_docs(stage_root, task, metadata, summary)
    checksum_info = write_checksums(stage_root)

    print(
        json.dumps(
            {"release_dir": str(stage_root), "metadata": metadata, "checksum_summary": {k: v for k, v in checksum_info.items() if k != "files"}},
            ensure_ascii=False,
            indent=2,
        )
    )
    return stage_root


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--version", default="v1.0.0")
    parser.add_argument("--copy-mode", choices=["copy", "hardlink", "symlink"], default="hardlink")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--code-commit", default="")


def main_for_task(task: str) -> None:
    parser = argparse.ArgumentParser(description=f"Create release staging package for {task}.")
    add_common_args(parser)
    args = parser.parse_args()
    stage_dataset(args, task)
