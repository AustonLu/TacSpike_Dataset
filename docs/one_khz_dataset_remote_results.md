# 1kHz 数据集远程生成结果

> 说明：本文档记录的是早期 `data_processed_1khz/` 线性 fallback 版本。当前已完成的正式 1kHz 版本使用真实 `v2e + SuperSloMo`，路径为 `data_processed_v2e_1khz/`，请优先查看 `docs/v2e_superslomo_1khz_dataset.md` 和 `docs/v2e_superslomo_1khz_status.md`。

远程工程根目录：

```text
/lamport/shared/jiajunlu/TacSpike/dataset
```

旧版数据集已经保留在：

```text
data_processed/slip_binary
data_processed/marker_displacement
```

新版 1kHz 数据集生成在新的目录下，没有覆盖旧版：

```text
data_processed_1khz/slip_binary_w20ms
data_processed_1khz/marker_displacement_w20ms
```

## 滑移二分类数据集

数据集路径：

```text
data_processed_1khz/slip_binary_w20ms
```

生成命令：

```bash
python scripts/build_1khz_sequence_dataset.py \
  --task slip_binary \
  --frames data_intermediate/tacbench_t2_frames \
  --output data_processed_1khz/slip_binary_w20ms \
  --window_ms 20 \
  --stride_ms 1 \
  --bins 20 \
  --regenerate-events
```

实际统计：

```text
format: sequence_hdf5_1khz_v1
event_source: linear_interpolated_frame_diff_1khz
num_sequences: 1559
num_windows: 28,952,409
split_counts: train 20,293,980 / val 4,173,170 / test 4,485,259
window_ms: 20
stride_ms: 1
bins: 20
class_ratio_slip: 0.2743358938
mean_event_count_per_window: 0.000011536
empty_window_ratio: 0.9999970641
```

校验报告已通过，未发现同一 sequence 泄漏到不同 split：

```text
data_processed_1khz/slip_binary_w20ms/verification_report.json
```

示例 CNN baseline 报告：

```text
data_processed_1khz/slip_binary_w20ms/baseline_report.json
```

该 baseline 从全量数据集中抽样 20,000 个训练窗口和 5,000 个评估窗口，用来验证读取、动态 voxel 化、标签对齐、训练和评估流程可以端到端跑通。它不是最终 SNN 模型，也不是调参后的性能结果。当前 TacBench 滑移分支在本地线性帧差事件源下极度稀疏，因此这份结果更适合作为数据管线 sanity check。

## Marker 位移场数据集

数据集路径：

```text
data_processed_1khz/marker_displacement_w20ms
```

生成命令：

```bash
python scripts/build_1khz_sequence_dataset.py \
  --task marker_displacement \
  --tracking data_intermediate/touchgo_marker_tracking \
  --raw-video-root data_raw/touch_and_go \
  --output data_processed_1khz/marker_displacement_w20ms \
  --window_ms 20 \
  --stride_ms 1 \
  --k_ms 20 \
  --bins 20 \
  --regenerate-events
```

实际统计：

```text
format: sequence_hdf5_1khz_v1
event_source: linear_interpolated_frame_diff_1khz
num_sequences: 140
num_windows: 39,071,182
split_counts: train 27,694,993 / val 4,426,587 / test 6,949,602
window_ms: 20
stride_ms: 1
k_ms: 20
bins: 20
mean_event_count_per_window: 24.9534552346
empty_window_ratio: 0.8453021462
mean_valid_marker_ratio: 0.942123
mean_incremental_epe_px: 0.061964
```

校验报告已通过，未发现同一 sequence 泄漏到不同 split：

```text
data_processed_1khz/marker_displacement_w20ms/verification_report.json
```

示例 CNN baseline 报告：

```text
data_processed_1khz/marker_displacement_w20ms/baseline_report.json
```

marker 分支不同 sequence 的 marker 数量可能不同。baseline 会在 batch 内 padding 到最大 marker 数，并用 `valid_mask` 屏蔽无效 marker 和 padding marker，因此 loss 和评估指标只统计有效位置。

## 补充说明

原计划中的事件生成路径是上游 v2e 的 SuperSloMo 插值，并通过 `timestamp_resolution = 0.001` 生成 1ms 时间栅格。远程服务器 `miller` 上准备了对应脚本 `scripts/run_v2e_1khz_batch.py`，但实际安装 `dv_processing` 时 pip 进入源码构建并在 metadata generation 阶段失败，同时完整 v2e/SuperSloMo 还需要额外 checkpoint。因此本次已经生成的全量数据集没有使用上游 v2e SuperSloMo，而是使用项目内确定性的 1ms 线性阈值穿越事件插值，记录为：

```text
event_source: linear_interpolated_frame_diff_1khz
```

这和预期的差异主要在事件来源：不是完整 v2e/SuperSloMo 事件。数据集组织、1kHz stride、20ms window、1kHz 标签插值、旧版数据保留、全量生成和校验这些目标已经按要求完成。

Touch-and-Go 分支曾尝试把全部视频帧抽成 PNG 中间文件，但远程文件系统在大量小文件写入时触发 `Errno 28 No space left on device`。最终版本改为直接从原始 `gelsight.mp4` 流式读取并生成 marker 数据集，没有保留 PNG 中间帧；这不影响最终 HDF5 的事件、窗口和标签结构。
