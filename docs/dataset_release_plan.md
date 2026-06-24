# TacSpike 数据集发布整理计划

## 发布目标

当前计划不是把所有内容打成一个混合数据集，而是把两个任务整理成两个独立的 Hugging Face dataset：

1. **TacSpike Slip Detection 1kHz**
   - 任务：基于 DVS 事件窗口的滑移二分类。
   - 数据来源：TacBench/Sparsh 触觉帧，经 `v2e + SuperSloMo` 转换为 1kHz DVS 事件。
   - 当前远程目录：

```text
/lamport/makkapakka/jiajunlu/TacSpike_Dataset/data_processed_v2e_1khz/slip_binary_w20ms
```

2. **TacSpike Marker Displacement 1kHz**
   - 任务：基于 DVS 事件窗口恢复 marker displacement field。
   - 数据来源：Touch-and-Go GelSight 视频和 marker tracking，经 `v2e + SuperSloMo` 转换为 1kHz DVS 事件。
   - 当前远程目录：

```text
/lamport/makkapakka/jiajunlu/TacSpike_Dataset/data_processed_v2e_1khz/marker_displacement_w20ms
```

两个 dataset 可以共享同一个代码仓库、loader 和论文引用，但在 Hugging Face 上应拆成两个 dataset repo，分别维护 dataset card、文件包、统计信息、baseline 和使用示例。

## 当前状态

两个最终数据集已经生成完成，且事件源均为：

```text
event_source: v2e_superslomo_1khz
timestamp_resolution_ms: 1.0
window_ms: 20
stride_ms: 1
bins: 20
voxel_shape: (20, 2, 128, 128)
```

滑移检测：

```text
num_sequences: 1559
num_windows: 28,952,409
split_counts: train 20,293,980 / val 4,173,170 / test 4,485,259
mean_event_count_per_window: 2.989931
empty_window_ratio: 0.332495
class_ratio_slip: 0.274336
```

marker displacement：

```text
num_sequences: 140
num_windows: 39,071,182
split_counts: train 27,694,993 / val 4,426,587 / test 6,949,602
mean_event_count_per_window: 380.849005
empty_window_ratio: 0.004536
mean_valid_marker_ratio: 0.942123
mean_incremental_epe_px: 0.061964
```

现有文档和脚本已经能支持熟悉项目的人复现实验，但还缺少对外发布需要的统一入口、下载方式、校验文件、dataset card、引用信息和最小示例。

## Hugging Face 组织建议

建议建立两个独立 repo，例如：

```text
AustonLu/tacspike-slip-detection-1khz
AustonLu/tacspike-marker-displacement-1khz
```

两个 dataset repo 中都应包含：

```text
README.md                         # Hugging Face dataset card
README_DATA.md                    # 数据包内说明，随压缩包一起发布
SHA256SUMS.txt                    # 文件校验
VERSION                           # 例如 v1.0.0
metadata.json                     # 机器可读元数据
data/
  ...
```

Hugging Face dataset card 应分别描述：

- 数据集任务和适用场景。
- 原始数据来源。
- v2e + SuperSloMo 生成流程。
- 事件格式和时间分辨率。
- split 方式。
- label 定义。
- baseline 结果。
- 已知限制。
- 许可和引用方式。

## 发布包结构

### Slip Detection Dataset

建议发布包内部结构：

```text
tacspike-slip-detection-1khz-v1.0.0/
  README_DATA.md
  VERSION
  metadata.json
  SHA256SUMS.txt
  summary.json
  manifest_sequences.csv
  manifest_windows.csv
  verification_report.json
  baseline_report.json
  sequences/
    train/{sequence_id}.h5
    val/{sequence_id}.h5
    test/{sequence_id}.h5
```

推荐压缩包：

```text
tacspike-slip-detection-1khz-v1.0.0.tar.zst
```

该数据集的样本语义：

```text
输入：过去 20ms 的 DVS 事件窗口
窗口步长：1ms
标签：当前 1kHz label time 的 slip / no-slip 二分类
训练时 voxel shape：(20, 2, 128, 128)
```

需要在 dataset card 中强调：

- 类别比例不均衡，滑移类约 27.43%。
- CNN baseline 当前主要用于验证数据管线，不代表最终 SNN 性能。
- 推荐评估指标除 accuracy 外还包括 precision、recall、F1、PR-AUC。

### Marker Displacement Dataset

建议发布包内部结构：

```text
tacspike-marker-displacement-1khz-v1.0.0/
  README_DATA.md
  VERSION
  metadata.json
  SHA256SUMS.txt
  summary.json
  manifest_sequences.csv
  manifest_windows.csv
  verification_report.json
  baseline_report.json
  sequences/
    train/{sequence_id}.h5
    val/{sequence_id}.h5
    test/{sequence_id}.h5
```

推荐压缩包：

```text
tacspike-marker-displacement-1khz-v1.0.0.tar.zst
```

该数据集的样本语义：

```text
输入：过去 20ms 的 DVS 事件窗口
窗口步长：1ms
标签：当前 marker displacement，以及相对 20ms 前的 incremental displacement
训练时 voxel shape：(20, 2, 128, 128)
```

需要在 dataset card 中强调：

- 不同 sequence 的 marker 数量不同。
- 必须使用 `valid_mask` 过滤无效 marker 和 padding marker。
- 20ms incremental displacement 中近零运动占比较高，zero-motion baseline 很强。
- 推荐分位数或位移幅值分桶评估，而不是只看全局平均 EPE。

## 代码仓库需要补齐的内容

GitHub 代码仓库继续只放代码、文档和小型 fixture，不放大数据本体。建议补齐：

```text
README.md
LICENSE
CITATION.cff
DATASET_CARD_SLIP.md
DATASET_CARD_MARKER.md
RELEASE_NOTES.md
pyproject.toml
examples/
  quickstart_slip.py
  quickstart_marker.py
  inspect_h5_schema.py
scripts/
  package_release_slip.py
  package_release_marker.py
  write_checksums.py
  verify_release.py
  download_slip_dataset.py
  download_marker_dataset.py
tests/
  test_h5_schema.py
  test_loader_smoke.py
  test_voxelize_events.py
```

其中最关键的是：

- `README.md`：外部用户第一入口。
- `pyproject.toml`：支持 `pip install -e .`。
- `examples/quickstart_*.py`：下载后 1 分钟内能读一个 batch。
- `scripts/release/verify_release.py`：下载后能检查 HDF5 schema、split、checksum。
- `CITATION.cff`：发布后别人可以规范引用。

## metadata.json 建议字段

两个数据集分别提供独立 `metadata.json`，建议字段如下：

```json
{
  "name": "tacspike-slip-detection-1khz",
  "version": "1.0.0",
  "task": "slip_binary",
  "event_source": "v2e_superslomo_1khz",
  "timestamp_resolution_ms": 1.0,
  "window_ms": 20.0,
  "stride_ms": 1.0,
  "bins": 20,
  "height": 128,
  "width": 128,
  "format": "sequence_hdf5_1khz_v1",
  "splits": {
    "train": 0,
    "val": 0,
    "test": 0
  },
  "num_sequences": 0,
  "num_windows": 0,
  "created_with_commit": "",
  "created_at": "",
  "license": "",
  "citation": ""
}
```

marker 数据集额外添加：

```json
{
  "k_ms": 20.0,
  "label_fields": [
    "marker_ref",
    "marker_cur",
    "marker_disp_abs",
    "marker_disp_inc",
    "valid_mask"
  ]
}
```

## 校验和发布流程

每个 dataset 分别执行：

1. 从远程最终目录复制到 release staging 目录。
2. 删除不需要发布的大型中间文件，只保留最终 sequence HDF5、manifest、summary、verification、baseline。
3. 写入 `README_DATA.md`、`VERSION`、`metadata.json`。
4. 运行 `scripts/evaluation/verify_dataset.py`。
5. 生成 `SHA256SUMS.txt`。
6. 用 `tar.zst` 或 `zip` 打包。
7. 对压缩包再次计算 SHA256。
8. 在干净目录解压一次，运行 `scripts/release/verify_release.py`。
9. 上传到对应 Hugging Face dataset repo。
10. 在 GitHub README 中加入两个 Hugging Face 下载链接。

建议不要把 `events_v2e_raw.h5` 放进默认发布包。它们适合做可选 provenance 包，因为训练和评估只需要 `data_processed_v2e_1khz/{task}`。

## 发布前必须补的质量检查

滑移检测：

- 抽样可视化事件窗口和 slip label 时间曲线。
- 检查滑移 label 与事件时间轴是否有固定偏移。
- 生成 class balance 表和 split-wise class balance。
- 增加 weighted CE 或 balanced sampler baseline，避免模型全预测滑移类。

marker displacement：

- 抽样可视化事件窗口、marker 位置和 displacement arrow。
- 按 displacement magnitude 分桶统计样本数量。
- 分桶报告 zero-motion baseline 和 CNN/SNN baseline。
- 检查不同 marker count 的 sequence 是否能被 dataloader 正确 padding 和 masking。

两个数据集共同需要：

- `summary.json` 和 `verification_report.json` 与 dataset card 数字一致。
- `manifest_sequences.csv` 中路径改为相对路径，不包含 `/lamport/...` 绝对路径。
- HDF5 attrs 中无本地临时路径或敏感路径。
- 下载后在无集群环境下可以仅用 CPU 读取一个 batch。

## 许可和引用

发布前需要确认原始数据集许可是否允许二次分发：

- TacBench/Sparsh 原始数据许可。
- Touch-and-Go 原始数据许可。
- v2e 和 SuperSloMo 相关代码或模型权重许可。

如果原始许可不允许直接再分发派生数据，则需要只发布转换脚本和索引，或者在 dataset card 中明确要求用户自行获取原始数据后运行转换脚本。

建议最终至少提供：

```text
LICENSE                  # 代码许可
DATA_LICENSE             # 数据许可
CITATION.cff
docs/source_datasets.md  # 原始数据来源、许可和引用
```

## 分阶段任务

### 第一阶段：发布包整理

- 为 slip 和 marker 分别建立 release staging 目录。
- 写 `package_release_slip.py` 和 `package_release_marker.py`。
- 生成两个独立的 `README_DATA.md`、`metadata.json`、`SHA256SUMS.txt`。
- 确保 manifest 只使用相对路径。

### 第二阶段：仓库可用性整理

- 新增根目录 `README.md`。
- 新增 `pyproject.toml`。
- 新增两个 quickstart example。
- 新增 `verify_release.py`。
- 给 `tests/` 增加最小 schema 和 loader 测试。

### 第三阶段：质量报告补齐

- 生成滑移分支 class balance 和可视化 sanity check。
- 生成 marker 分支 displacement magnitude 分桶统计。
- 补充更合理的 baseline 结果，并写入两个 dataset card。

### 第四阶段：Hugging Face 发布

- 创建两个 Hugging Face dataset repo。
- 分别上传压缩包、dataset card、metadata 和 checksum。
- 在 GitHub README 中加入下载命令。
- 给 GitHub 仓库打 tag，例如 `v1.0.0-code`。
- 记录 Hugging Face dataset revision hash。

### 第五阶段：长期归档

- 在 Zenodo 发布 frozen artifact，获取 DOI。
- 将 DOI 写入 GitHub README、Hugging Face dataset card 和 `CITATION.cff`。
- 后续修改通过 `v1.0.1`、`v1.1.0` 等版本管理，不直接覆盖 `v1.0.0`。
