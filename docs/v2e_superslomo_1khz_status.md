# v2e + SuperSloMo 1kHz 全量生成状态

## 当前结论

新版 1kHz 数据集已经在 FICS/makkapakka GPU 上全量生成完成，并且确认事件源为真实 `v2e + SuperSloMo`，不是之前的线性插值 fallback。

远程根目录：

```text
/lamport/makkapakka/jiajunlu/TacSpike_Dataset
```

最终数据集目录：

```text
/lamport/makkapakka/jiajunlu/TacSpike_Dataset/data_processed_v2e_1khz/slip_binary_w20ms
/lamport/makkapakka/jiajunlu/TacSpike_Dataset/data_processed_v2e_1khz/marker_displacement_w20ms
```

中间事件目录：

```text
/lamport/makkapakka/jiajunlu/TacSpike_Dataset/data_intermediate_v2e_1khz/tacbench_t2_events
/lamport/makkapakka/jiajunlu/TacSpike_Dataset/data_intermediate_v2e_1khz/touchgo_events
```

数据规模：

```text
data_intermediate_v2e_1khz: 6.4G
data_processed_v2e_1khz:    6.2G
```

## 运行资源

`miller` 的 A100 节点当时因为 `nvidia-fabricmanager.service failed`、`nvidia-smi` 超时和 PyTorch `cudaGetDeviceCount Error 802` 无法继续使用。全量生成已经改在 FICS 的 `makkapakka03` 上完成，使用 `makkapakka` 分区和 RTX 3090 GPU。

登录节点上 `/lamport/makkapakka` 挂载偶发返回 `Transport endpoint is not connected`，因此结果文件读取和校验主要通过 Slurm 作业或 `srun --nodelist=makkapakka03` 在计算节点侧完成。

## v2e 链路修复

这次完成并使用的链路包括：

- 上传 `SuperSloMo39.ckpt` 到 `external/v2e/input/SuperSloMo39.ckpt`。
- 使用上游 `v2e` 仓库执行 SuperSloMo 插帧和 DVS 事件生成。
- 仅使用 `--dvs_h5` 输出，绕过不需要的 AEDAT4 路径。
- 修复 headless OpenCV 退出时报错的问题。
- 修复 v2e folder reader 会把 `.npy` / `.json` 误当帧的问题。
- 将 v2e 原始 HDF5 转成项目统一格式 `events/t, events/x, events/y, events/p`。
- 将事件时间戳量化到 1ms grid，并在 HDF5 attrs 中记录 `timestamp_resolution_ms = 1.0` 和 `event_timestamp_quantized = True`。

事件源统计：

```text
TacBench slip: 1559 个 events.h5，总事件数 4,166,087，event_source 全部为 v2e_superslomo_1khz
Touch-and-Go marker: 140 个 events.h5，总事件数 901,905,047，event_source 全部为 v2e_superslomo_1khz
```

## 构建结果

滑移二分类：

```text
num_sequences: 1559
num_windows: 28,952,409
split_counts: train 20,293,980 / val 4,173,170 / test 4,485,259
window_ms: 20
stride_ms: 1
bins: 20
timestamp_resolution_ms: 1
event_source: v2e_superslomo_1khz
mean_event_count_per_window: 2.989931
empty_window_ratio: 0.332495
class_ratio_slip: 0.274336
```

marker displacement：

```text
num_sequences: 140
num_windows: 39,071,182
split_counts: train 27,694,993 / val 4,426,587 / test 6,949,602
window_ms: 20
stride_ms: 1
k_ms: 20
bins: 20
timestamp_resolution_ms: 1
event_source: v2e_superslomo_1khz
mean_event_count_per_window: 380.849005
empty_window_ratio: 0.004536
mean_valid_marker_ratio: 0.942123
zero_motion_baseline_epe_px: 0.061964
```

两份数据集均通过 `scripts/evaluation/verify_dataset.py` 全量校验：

```text
has_sequence_leakage: false
voxel_shapes: (20, 2, 128, 128)
window_ms_values: 20.0
stride_ms_values: 1.0
```

## 示例 baseline

`scripts/cluster/fics/fics_baseline_v2e_1khz.sbatch` 已经在 `makkapakka03` 上完成两个分支的端到端 baseline。

滑移二分类，1 epoch，训练抽样 20,000 个窗口，评估抽样 5,000 个窗口：

```text
device: cuda
accuracy: 0.2776
precision: 0.2776
recall: 1.0
f1: 0.434565
majority_baseline_accuracy: 0.7224
```

marker displacement，1 epoch，训练抽样 20,000 个窗口，评估抽样 5,000 个窗口：

```text
device: cuda
num_markers: 16
cnn_epe_px: 0.087054
cnn_mae_px: 0.055520
zero_motion_baseline_epe_px: 0.070069
zero_motion_baseline_mae_px: 0.044689
```

这两个 baseline 的作用是验证 HDF5 读取、窗口索引、动态 voxelization、标签对齐、mask 处理和训练循环可以端到端运行。它不是最终 SNN 模型，也不是调参后的性能结论。
