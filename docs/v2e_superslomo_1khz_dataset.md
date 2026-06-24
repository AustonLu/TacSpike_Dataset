# v2e + SuperSloMo 1kHz 数据集说明

## 版本定位

本文档描述当前最终版 1kHz 数据集。该版本使用真实 `v2e + SuperSloMo` 从原始视觉帧或视频生成 DVS 事件，并将事件时间戳量化到 1ms grid。它保留了旧版数据集，不覆盖之前的 `data_processed/` 或线性 fallback 版本。

远程根目录：

```text
/lamport/makkapakka/jiajunlu/TacSpike_Dataset
```

最终输出：

```text
data_processed_v2e_1khz/
  slip_binary_w20ms/
  marker_displacement_w20ms/
```

## 转换原理

### 事件生成

上游输入分为两类：

- TacBench/Sparsh 滑移分支读取已有帧目录 `data_intermediate/tacbench_t2_frames/{sequence_id}`。
- Touch-and-Go marker 分支读取原始 `gelsight.mp4`，并使用 `touchgo_marker_tracking/{sequence_id}/timestamps.npy` 对齐时间轴。

`scripts/dataset/run_v2e_1khz_batch.py` 调用上游 v2e：

- 启用 SuperSloMo 插帧，而不是项目内线性帧差 fallback。
- 输出 v2e 原始 `events_v2e_raw.h5`。
- 转换为统一格式 `events/t, events/x, events/y, events/p`。
- 记录 `event_source = v2e_superslomo_1khz`。

随后 `scripts/dataset/quantize_v2e_events_1khz.py` 将 `events/t` round 到 1ms grid，并按 `(t, p, y, x)` 排序。注意这里的 1ms 是时间戳网格，不表示每 1ms 只能有一个 spike；多个 spike 可以有相同时间戳，正的最小时间间隔为 1ms。

### 窗口与标签

最终样本是 1kHz label grid 上的滑动窗口：

```text
window_ms = 20
stride_ms = 1
bins = 20
```

也就是说，第 `t_label` 个样本读取 `[t_label - 20ms, t_label]` 内的事件，并在训练时动态 voxelize 成 `(20, 2, 128, 128)`。相邻样本的 `t_label` 间隔为 1ms，因此可以用于 1kHz 滑移检测或 1kHz marker displacement 监督。

滑移标签是离散类别，使用 zero-order hold 插值到 1kHz。marker 分支的 `marker_cur` 和 `marker_disp_abs` 是连续量，线性插值到 1kHz；`marker_disp_inc` 定义为当前时刻和 `k_ms = 20` ms 前的 marker displacement 差值。`valid_mask` 使用 zero-order hold，并要求窗口标签时刻和参考时刻同时有效。

## 文件结构

```text
data_intermediate_v2e_1khz/
  tacbench_t2_events/
    {sequence_id}/
      events.h5
      events_v2e_raw.h5
      v2e_config.json
  touchgo_events/
    {sequence_id}/
      events.h5
      events_v2e_raw.h5
      v2e_config.json

data_processed_v2e_1khz/
  slip_binary_w20ms/
    summary.json
    manifest_sequences.csv
    manifest_windows.csv
    verification_report.json
    baseline_report.json
    sequences/
      train/{sequence_id}.h5
      val/{sequence_id}.h5
      test/{sequence_id}.h5

  marker_displacement_w20ms/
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

每个 sequence HDF5 都保存完整事件流、窗口索引和标签：

```text
events/t
events/x
events/y
events/p

windows/t_start
windows/t_end
windows/t_label
windows/frame_index
windows/event_count

label/slip                         # 仅 slip_binary

label/marker_ref                   # 仅 marker_displacement
label/marker_cur
label/marker_disp_abs
label/marker_disp_inc
label/valid_mask
```

常用 root attrs：

```text
format = spiketac_sequence_1khz_v1
event_source = v2e_superslomo_1khz
timestamp_resolution_ms = 1.0
window_ms = 20.0
stride_ms = 1.0
bins = 20
height = 128
width = 128
```

## 全量统计

滑移二分类：

```text
num_sequences: 1559
num_windows: 28,952,409
train / val / test: 20,293,980 / 4,173,170 / 4,485,259
num_slip_windows: 7,942,685
num_no_slip_windows: 21,009,724
class_ratio_slip: 0.274336
mean_event_count_per_window: 2.989931
empty_window_ratio: 0.332495
```

marker displacement：

```text
num_sequences: 140
num_windows: 39,071,182
train / val / test: 27,694,993 / 4,426,587 / 6,949,602
mean_event_count_per_window: 380.849005
empty_window_ratio: 0.004536
mean_valid_marker_ratio: 0.942123
mean_incremental_epe_px: 0.061964
```

事件中间文件统计：

```text
TacBench slip events: 1559 个 events.h5，总事件数 4,166,087
Touch-and-Go marker events: 140 个 events.h5，总事件数 901,905,047
```

## 使用方法

校验数据集：

```bash
python scripts/evaluation/verify_dataset.py \
  --input /lamport/makkapakka/jiajunlu/TacSpike_Dataset/data_processed_v2e_1khz/slip_binary_w20ms \
  --task slip_binary

python scripts/evaluation/verify_dataset.py \
  --input /lamport/makkapakka/jiajunlu/TacSpike_Dataset/data_processed_v2e_1khz/marker_displacement_w20ms \
  --task marker_displacement
```

运行示例 CNN baseline：

```bash
python scripts/evaluation/train_baseline.py \
  --input /lamport/makkapakka/jiajunlu/TacSpike_Dataset/data_processed_v2e_1khz/slip_binary_w20ms \
  --task slip_binary \
  --epochs 1 \
  --max-train-samples 20000 \
  --max-eval-samples 5000

python scripts/evaluation/train_baseline.py \
  --input /lamport/makkapakka/jiajunlu/TacSpike_Dataset/data_processed_v2e_1khz/marker_displacement_w20ms \
  --task marker_displacement \
  --epochs 1 \
  --max-train-samples 20000 \
  --max-eval-samples 5000
```

如果需要重新构建最终 sequence HDF5，但复用已经生成好的 v2e 事件：

```bash
python scripts/dataset/build_1khz_sequence_dataset.py \
  --task slip_binary \
  --frames /lamport/shared/jiajunlu/TacSpike/dataset/data_intermediate/tacbench_t2_frames \
  --events /lamport/makkapakka/jiajunlu/TacSpike_Dataset/data_intermediate_v2e_1khz/tacbench_t2_events \
  --output /lamport/makkapakka/jiajunlu/TacSpike_Dataset/data_processed_v2e_1khz/slip_binary_w20ms \
  --window_ms 20 \
  --stride_ms 1 \
  --bins 20

python scripts/dataset/build_1khz_sequence_dataset.py \
  --task marker_displacement \
  --tracking /lamport/shared/jiajunlu/TacSpike/dataset/data_intermediate/touchgo_marker_tracking \
  --events /lamport/makkapakka/jiajunlu/TacSpike_Dataset/data_intermediate_v2e_1khz/touchgo_events \
  --output /lamport/makkapakka/jiajunlu/TacSpike_Dataset/data_processed_v2e_1khz/marker_displacement_w20ms \
  --window_ms 20 \
  --stride_ms 1 \
  --k_ms 20 \
  --bins 20
```

## 已知注意事项

- 登录节点上 `/lamport/makkapakka` 挂载可能不可用；如果读取时报 `Transport endpoint is not connected`，应在 `makkapakka01` 或 `makkapakka03` 计算节点侧通过 Slurm 作业读取。
- 由于采用 sequence-level HDF5，训练时会按窗口动态选择事件并 voxelize，不会把每个 20ms window 预展开为独立 dense HDF5。
- marker 分支不同 sequence 的 marker 数量不同，训练时需要使用 `valid_mask`，并在 batch 内处理 padding 或按 marker 数量筛选。
