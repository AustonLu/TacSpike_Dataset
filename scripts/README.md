# 脚本目录说明

这个目录只保留 TacSpike 数据集复现、验证、发布和集群运行所需的脚本。早期 synthetic/linear event pipeline、一次性调试脚本和远程排障脚本已经从仓库中删除。

## 主线目录

```text
dataset/        # 生成 1kHz sequence HDF5 的主线脚本
evaluation/     # 数据集校验和 CNN baseline
release/        # Hugging Face 发布包整理、checksum、dataset card 和发布校验
cluster/fics/   # fics/makkapakka 集群上可复现运行的 sbatch
download/       # 原始数据或 HF 数据下载辅助脚本
dev/            # 本地 fixture 和开发测试工具
```

## 当前推荐流程

1. 抽取原始触觉帧：

```bash
python scripts/dataset/extract_frames_tacbench.py ...
python scripts/dataset/extract_frames_touchgo.py ...
```

2. 生成 marker tracking：

```bash
python scripts/dataset/run_marker_tracking.py ...
```

3. 使用 v2e + SuperSloMo 生成 1kHz DVS-like 事件：

```bash
python scripts/dataset/run_v2e_1khz_batch.py ...
```

4. 将事件时间戳量化到 1ms 网格：

```bash
python scripts/dataset/quantize_v2e_events_1khz.py ...
```

5. 构建两个 sequence HDF5 数据集：

```bash
python scripts/dataset/build_1khz_sequence_dataset.py --task slip_binary ...
python scripts/dataset/build_1khz_sequence_dataset.py --task marker_displacement ...
```

6. 校验和 baseline：

```bash
python scripts/evaluation/verify_dataset.py --input /path/to/dataset --task slip_binary
python scripts/evaluation/train_baseline.py --input /path/to/dataset --task slip_binary
```

7. 生成 Hugging Face 发布包：

```bash
python scripts/release/package_release_slip.py ...
python scripts/release/package_release_marker.py ...
python scripts/release/verify_release.py --input /path/to/release
```

## 已删除的历史脚本

下列内容不再属于当前 v2e + SuperSloMo 1kHz 主线，已经从仓库删除：

- 早期 synthetic/linear event 生成脚本。
- 早期 per-window/sharded HDF5 构建脚本。
- GPU/CUDA probe、事件计数、远程同步和项目复制等一次性集群排障脚本。
- 旧的远程 shell wrapper。

当前公开数据集只对应 `scripts/dataset/` 中的 v2e + SuperSloMo 1kHz sequence pipeline。
