# Touch-and-Go marker displacement 数据集转换说明

## 转换目标

该分支把 Touch-and-Go GelSight marker video 转换为 event-window 回归样本：

```text
event window -> marker displacement
```

每个样本同时保存 absolute displacement 和 incremental displacement。第一版训练建议优先使用 incremental displacement：

```text
D_marker[i] = marker_cur[i] - marker_ref
Delta D_marker[i] = D_marker[i] - D_marker[i-k]
```

其中 `k` 由 `--k_ms` 或 `--window_ms` 对应的历史 timestamp 自动确定。

## 转换原理

1. `extract_frames_touchgo.py` 查找每个 raw clip 下的 `gelsight.mp4` 和 `time2.npy`，解帧为 PNG，并保留与 timestamp 一一对应的顺序。
2. `run_marker_tracking.py` 使用 OpenCV dark-marker 检测 + LK 光流进行第一版 marker tracking。
3. reference frame 默认是每个 clip 的第 0 帧，`marker_ref[n] = [x_ref, y_ref]`。
4. 清洗规则来自 `configs/marker_tracking.yaml`：最大位移、最大相邻帧 jump、单帧最小有效 marker 比例。raw tracking 和 cleaned valid mask 都会保存。
5. `run_v2e_batch.py` 使用与 tracking 相同的 frame/timestamp 生成 synthetic events，保证 event-label 对齐。
6. `build_marker_dataset.py` 对每个当前时刻 `t_i` 构造 event window，并保存 `marker_disp_abs`、`marker_disp_inc`、`valid_mask`、`marker_ref` 和 `marker_cur`。

## 中间文件结构

```text
data_intermediate/touchgo_frames/{sequence_id}/
    000000.png
    000001.png
    ...
    frames_original/       # optional, --keep-original 时保存
    timestamps.npy
    meta.json

data_intermediate/touchgo_marker_tracking/{sequence_id}/
    marker_ref.npy         # [N,2]
    marker_cur.npy         # [T,N,2]
    marker_disp.npy        # [T,N,2]
    valid_mask.npy         # [T,N], cleaned
    timestamps.npy
    raw_marker_cur.npy
    raw_valid_mask.npy
    discarded_frame_mask.npy
    tracking_meta.json
    cleaning_log.json

data_intermediate/touchgo_events/{sequence_id}/
    events.h5              # events/t, events/x, events/y, events/p
    timestamps.npy
    meta.json
    v2e_config.json
```

## 最终文件结构

```text
data_processed/marker_displacement/
    train/*.h5
    val/*.h5
    test/*.h5
    manifest.csv
    summary.json
    verification_report.json
```

每个 sample HDF5 包含：

```text
input/event_voxel          # [B,2,H,W]
events/t
events/x
events/y
events/p
label/marker_disp_abs      # [N,2]
label/marker_disp_inc      # [N,2]
label/valid_mask           # [N]
label/marker_ref           # [N,2]
label/marker_cur           # [N,2]
meta attrs:
    dataset_name
    sequence_id
    sensor_type
    task
    event_source
    v2e_config_path
    window_ms
    stride_ms
    k_ms
    bins
    representation
    processing_version
    t_start
    t_end
    t_label
    frame_index
    prev_frame_index
    reference_frame_id
```

## 使用命令

```bash
python scripts/extract_frames_touchgo.py \
  --input data_raw/touch_and_go \
  --output data_intermediate/touchgo_frames \
  --keep-original \
  --resize 128 128

python scripts/run_marker_tracking.py \
  --input_frames data_intermediate/touchgo_frames \
  --output data_intermediate/touchgo_marker_tracking \
  --config configs/marker_tracking.yaml

python scripts/run_v2e_batch.py \
  --input_frames data_intermediate/touchgo_frames \
  --output_events data_intermediate/touchgo_events \
  --config configs/v2e_default.yaml

python scripts/build_marker_dataset.py \
  --frames data_intermediate/touchgo_frames \
  --events data_intermediate/touchgo_events \
  --tracking data_intermediate/touchgo_marker_tracking \
  --output data_processed/marker_displacement \
  --window_ms 50 \
  --stride_ms 10 \
  --bins 10 \
  --target incremental

python scripts/verify_dataset.py \
  --input data_processed/marker_displacement \
  --task marker_displacement
```

`summary.json` 记录 marker sample 数、平均 event count、空 window 比例、平均有效 marker 比例、incremental displacement 的 EPE 统计和 split map。`verification_report.json` 会检查 HDF5 字段、shape、有效 mask、voxel shape，以及 train/val/test 是否存在 sequence 泄漏。

## 远程全量生成结果

远程目录：

```text
/lamport/shared/jiajunlu/TacSpike/dataset
```

本次 Touch-and-Go 分支已经在远程完成全量转换：

```text
raw:        data_raw/touch_and_go
events:     data_intermediate/touchgo_events
tracking:   data_intermediate/touchgo_marker_tracking
processed:  data_processed/marker_displacement
logs:       logs/touchgo_full_rerun.log
            logs/touchgo_build_1s.log
```

说明：全 140 条序列都完成了解帧、marker tracking 和 synthetic event 生成。中间 `touchgo_frames` 解帧目录包含大量 PNG，已在最终构建后清理以释放远程共享盘小文件配额；必要时可从 raw mp4 重新生成。

实际参数：

```yaml
num_sequences: 140
resolution: [128, 128]
event_source: synthetic_frame_diff
window_ms: 50
k_ms: 50
stride_ms: 1000
bins: 10
target: incremental
```

最初按 10 ms stride 构建会生成大量 per-sample HDF5，小文件配额不足。最终保留全 140 条序列，但使用 1000 ms stride 输出第一版可训练数据集。

最终结构：

```text
data_processed/marker_displacement/
    train/*.h5
    val/*.h5
    test/*.h5
    manifest.csv
    summary.json
    verification_report.json
    baseline_report.json
    baseline_report_10ep.json
```

样本数量：

```text
train: 27245
val:   4349
test:  6825
total: 38419
```

全量验证结果：

```text
num_sequences:                 140
num_samples_total:             38419
voxel_shape:                   (10, 2, 128, 128)
sequence_leakage:              false
mean_event_count/window:       69.1481
empty_window_ratio:            0.7920
mean_valid_marker_ratio:       0.9423
zero_motion_baseline_epe_px:   0.1991
```

marker count 在当前 OpenCV tracker 下不稳定，验证报告中的分布为：

```text
1: 3870, 2: 7208, 3: 2161, 4: 4191, 5: 2785, 6: 4056,
7: 2161, 8: 25, 9: 84, 10: 2537, 11: 3576, 12: 1724,
13: 246, 14: 869, 15: 1935, 16: 991
```

示例 CNN baseline 已在 A100 上运行。由于 batch 内 marker 数必须一致，baseline 自动选择最常见的 2-marker 子集训练和测试：

```text
3 epochs:
  train_samples: 4647
  eval_samples:  1383
  cnn_epe_px:    0.3087
  cnn_mae_px:    0.1995
  zero_epe_px:   0.2788
  zero_mae_px:   0.1795

10 epochs check:
  cnn_epe_px:    0.4382
  cnn_mae_px:    0.2825
  zero_epe_px:   0.2788
  zero_mae_px:   0.1795
```

这说明数据集可以读取并训练，但当前 marker tracking 的 marker 数不稳定，且 event window 空窗比例较高，简单 CNN 没有超过 zero-motion baseline。后续建议优先改进 marker association，使每条序列 marker 数稳定；其次调整 event 生成阈值或使用完整 v2e 后端。
