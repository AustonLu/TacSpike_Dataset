# 1kHz Sequence HDF5 数据集说明

> 说明：本文档描述的是早期 1kHz sequence HDF5 组织方式，其中包含线性 fallback 版本的历史说明。当前已完成的正式 1kHz 数据集使用真实 `v2e + SuperSloMo`，请优先查看 `docs/v2e_superslomo_1khz_dataset.md`。

这一版数据集在远程目录中新增 `data_processed_1khz/`，不会覆盖已有的 `data_processed/` 旧版数据。

## 转换原则

1kHz 版本统一使用 1ms 时间栅格：

- `stride_ms = 1`：相邻训练窗口的标签时刻相差 1ms。
- `window_ms = 20`：每个样本输入过去 20ms 的事件；构建脚本会限制 window 在 10-20ms 范围内。
- `bins = 20`：20ms window 被动态 voxel 化为 20 个 1ms bin。
- 滑移标签是离散类别，按 zero-order hold 插值到 1kHz。
- marker 坐标和位移是连续量，线性插值到每个 1ms 标签时刻。
- marker 有效性使用 zero-order hold；incremental displacement 使用当前标签时刻前 `k_ms` 的状态作为参考。

理想路径是使用上游 v2e，并通过 `timestamp_resolution = 0.001` 得到 1ms 分辨率事件。远程脚本 `scripts/run_v2e_1khz_batch.py` 已经按这个接口准备，参数名为 `--timestamp-resolution-ms 1.0`。由于 `miller` 上 `dv_processing` 安装失败，本次全量生成采用项目内确定性的 1ms 线性阈值穿越插值器，仍然保持同样的 1ms 事件时间栅格。

最终数据集采用 sequence-level HDF5，而不是把每个 window 都展开成一个独立 dense HDF5 文件。原因是 1ms stride 会产生数千万个高度重叠的 20ms 窗口，如果直接保存每个窗口的 voxel，会造成巨大的重复存储。当前格式保存完整 sequence 的事件流、窗口索引和 1kHz 标签，训练时由 loader 按需读取对应时间段并动态 voxel 化。

## 输出结构

```text
data_processed_1khz/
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

每个 sequence HDF5 包含：

```text
events/t, events/x, events/y, events/p
windows/t_start, windows/t_end, windows/t_label
windows/frame_index, windows/event_count, windows/sample_id
label/slip                                      # 滑移二分类数据集
label/marker_ref
label/marker_cur
label/marker_disp_abs
label/marker_disp_inc
label/valid_mask                               # marker 位移场数据集
```

文件属性 `format` 为：

```text
spiketac_sequence_1khz_v1
```

## 生成命令

滑移二分类：

```bash
python scripts/build_1khz_sequence_dataset.py \
  --task slip_binary \
  --frames data_intermediate/tacbench_t2_frames \
  --events data_intermediate_1khz/tacbench_t2_events_v2e \
  --output data_processed_1khz/slip_binary_w20ms \
  --window_ms 20 \
  --stride_ms 1 \
  --bins 20
```

如果需要用项目内线性事件插值器重新生成事件，可使用：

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

marker 位移场：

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

Touch-and-Go 分支建议使用 `--raw-video-root` 直接读取原始 `gelsight.mp4`，避免生成大量 PNG 中间文件。如果已经提前生成了 v2e 事件，则可以传入 `--events` 并去掉 `--regenerate-events`。

## 校验和示例 baseline

校验命令：

```bash
python scripts/verify_dataset.py \
  --input data_processed_1khz/slip_binary_w20ms \
  --task slip_binary

python scripts/verify_dataset.py \
  --input data_processed_1khz/marker_displacement_w20ms \
  --task marker_displacement
```

示例 CNN baseline 会动态读取每个 20ms event window，并转换成 `[bins, 2, H, W]` voxel 后输入一个小型 CNN：

```bash
python scripts/train_baseline.py \
  --input data_processed_1khz/slip_binary_w20ms \
  --task slip_binary \
  --epochs 1 \
  --max-train-samples 20000 \
  --max-eval-samples 5000

python scripts/train_baseline.py \
  --input data_processed_1khz/marker_displacement_w20ms \
  --task marker_displacement \
  --epochs 1 \
  --max-train-samples 20000 \
  --max-eval-samples 5000
```

baseline 的作用是验证数据读取、窗口索引、标签对齐、动态 voxel 化、mask 处理和训练循环可以端到端运行。它不是最终 SNN 模型，也不代表可投稿的最终精度。
