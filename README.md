# TacSpike Dataset Scripts

这个仓库存放 TacSpike 数据集的生成、整理、验证、baseline 和发布脚本。数据本体不放在 GitHub；已经发布为两个独立的 Hugging Face dataset：

- [TacSpike Slip Detection 1kHz](https://huggingface.co/datasets/AustonLu/tacspike-slip-detection-1khz)
- [TacSpike Marker Displacement 1kHz](https://huggingface.co/datasets/AustonLu/tacspike-marker-displacement-1khz)

## 数据集组成

### TacSpike Slip Detection 1kHz

面向滑移检测的二分类数据集。

- 原始来源：TacBench/Sparsh 触觉帧。
- 事件生成：`v2e + SuperSloMo`，输出 1ms 时间栅格上的 DVS-like 事件。
- 输入窗口：过去 20ms 事件，stride 为 1ms。
- 推荐 voxel shape：`(20, 2, 128, 128)`。
- 标签：当前 1kHz 标签时刻的 `slip / no-slip`。
- 规模：1559 个 sequence，28,952,409 个 window。

### TacSpike Marker Displacement 1kHz

面向 marker displacement field 恢复的回归数据集。

- 原始来源：Touch-and-Go GelSight 视频和 marker tracking。
- 事件生成：`v2e + SuperSloMo`，输出 1ms 时间栅格上的 DVS-like 事件。
- 输入窗口：过去 20ms 事件，stride 为 1ms。
- 推荐 voxel shape：`(20, 2, 128, 128)`。
- 标签：当前 marker displacement，以及相对 20ms 前状态的 incremental displacement。
- 规模：140 个 sequence，39,071,182 个 window。

两个数据集都是 sequence HDF5 格式。每个 sequence 文件包含：

```text
events/t,x,y,p
windows/t_start,t_end,t_label,event_count
label/...
```

训练时通常根据 `windows[i]` 从 `events/` 中取 `[t_start, t_end]` 内的事件，再动态 voxelize 成 `(20, 2, 128, 128)`。

## 仓库结构

```text
spiketac_dataset/             # HDF5、事件 voxelize、split 等 Python 工具
scripts/
  dataset/                    # 1kHz sequence 数据集生成主线
  evaluation/                 # 数据集校验和 CNN baseline
  release/                    # Hugging Face 发布包整理和校验
  cluster/fics/               # fics/makkapakka 集群 sbatch
  download/                   # 下载辅助脚本
  dev/                        # fixture 和开发测试工具
configs/                      # v2e、marker tracking 配置
docs/                         # 数据改造方案、发布计划和结果记录
examples/                     # 下载后可直接运行的 HDF5 读取示例
log/                          # baseline 和实验摘要
```

早期 synthetic/linear pipeline、GPU probe、远程同步、事件计数等一次性脚本已经从仓库中删除；当前仓库只保留 v2e + SuperSloMo 1kHz 主线和发布所需脚本。

## 环境

最小读取和校验环境：

```bash
python -m pip install numpy h5py
```

完整转换和 baseline 环境：

```bash
conda env create -f environment.yml
conda activate spiketac
python -m pip install -r requirements.txt
```

如果运行 CNN baseline，需要额外安装 PyTorch。

## 使用已发布数据集

下载 Hugging Face 数据集：

```bash
python -m pip install -U "huggingface_hub[hf_xet]"

hf download AustonLu/tacspike-slip-detection-1khz \
  --repo-type dataset \
  --local-dir data/tacspike-slip-detection-1khz

hf download AustonLu/tacspike-marker-displacement-1khz \
  --repo-type dataset \
  --local-dir data/tacspike-marker-displacement-1khz
```

检查下载后的结构：

```bash
python examples/inspect_h5_schema.py --data-root data/tacspike-slip-detection-1khz
python examples/quickstart_slip.py --data-root data/tacspike-slip-detection-1khz

python examples/inspect_h5_schema.py --data-root data/tacspike-marker-displacement-1khz
python examples/quickstart_marker.py --data-root data/tacspike-marker-displacement-1khz
```

校验发布包：

```bash
python scripts/release/verify_release.py \
  --input data/tacspike-slip-detection-1khz \
  --task slip_binary

python scripts/release/verify_release.py \
  --input data/tacspike-marker-displacement-1khz \
  --task marker_displacement
```

## 重新生成数据集

主线流程如下：

1. 从原始触觉数据抽取帧和时间戳。
2. 使用 `v2e + SuperSloMo` 生成 1kHz DVS-like 事件。
3. 将事件时间戳量化到 1ms 网格。
4. 根据 slip 或 marker 标签构建 sequence HDF5。
5. 全量校验 schema、split、checksum 和 baseline。
6. 生成 Hugging Face 发布包并上传。

关键脚本：

```bash
python scripts/dataset/extract_frames_tacbench.py ...
python scripts/dataset/extract_frames_touchgo.py ...
python scripts/dataset/run_marker_tracking.py ...
python scripts/dataset/run_v2e_1khz_batch.py ...
python scripts/dataset/quantize_v2e_events_1khz.py ...
python scripts/dataset/build_1khz_sequence_dataset.py ...
python scripts/evaluation/verify_dataset.py ...
python scripts/evaluation/train_baseline.py ...
python scripts/release/package_release_slip.py ...
python scripts/release/package_release_marker.py ...
```

在 fics/makkapakka 集群上可参考：

```text
scripts/cluster/fics/
```

## 发布状态

当前 v1.0.0 发布包已上传到 Hugging Face：

```text
AustonLu/tacspike-slip-detection-1khz
AustonLu/tacspike-marker-displacement-1khz
```

本地和远程发布包都通过了：

- HDF5 schema 校验。
- split/sequence leakage 检查。
- `SHA256SUMS.txt` 校验。
- quickstart 示例读取。
- 轻量 CNN baseline 数据管线测试。

## 许可和引用

TacSpike 是派生数据集，使用 `license: other`。公开使用时需要同时遵守原始触觉数据集、`v2e`、`SuperSloMo` 及本数据集发布页中的许可和引用要求。具体说明见 Hugging Face 数据集中的 `DATA_LICENSE`、`LICENSE` 和 `CITATION.cff`。
