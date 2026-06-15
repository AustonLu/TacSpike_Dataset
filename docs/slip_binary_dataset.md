# TacBench/Sparsh 滑移二分类数据集转换说明

## 转换目标

该分支把 TacBench T2 / Sparsh force-slip 的 tactile frame trajectory 转换为 event-window 二分类样本：

```text
event window -> slip label
label/slip: 0 = no_slip, 1 = slip
```

划分单位是 trajectory/sequence，而不是单帧或单个 window，避免同一条运动轨迹同时出现在 train 和 test。

## 转换原理

1. `extract_frames_tacbench.py` 读取原始 `dataset_slip_forces.pkl` 和相邻的 `dataset_digit_*.pkl` / `dataset_gelsight_*.pkl`。
2. 每条 trajectory 根据 `indexes` 从 tactile frame pickle 中取帧，按原始时间顺序导出 PNG。
3. `timestamps.npy` 在原数据没有显式时间戳时由 `--fps` 推断，默认 30 FPS。
4. `run_v2e_batch.py` 从 frame sequence 生成 synthetic events。当前默认后端是 `synthetic_frame_diff`：对相邻帧的 log intensity 差分做正/负阈值触发，生成 `events/t,x,y,p`。该后端用于可复现预处理和 smoke test；后续可替换为完整 v2e CLI，但 frame/timestamp 对齐接口保持不变。
5. `build_slip_dataset.py` 对每个 label 时刻 `t_i` 构造 `[t_i-window_ms, t_i]` event window，并保存 raw events 和 `[bins,2,H,W]` event voxel。

## 中间文件结构

```text
data_intermediate/tacbench_t2_frames/{sequence_id}/
    000000.png
    000001.png
    ...
    timestamps.npy
    slip_labels.npy
    force.npy              # optional
    meta.json

data_intermediate/tacbench_t2_events/{sequence_id}/
    events.h5              # events/t, events/x, events/y, events/p
    timestamps.npy
    slip_labels.npy
    force.npy              # optional
    meta.json
    v2e_config.json
```

## 最终文件结构

```text
data_processed/slip_binary/
    train/*.h5
    val/*.h5
    test/*.h5
    manifest.csv
    summary.json
    verification_report.json
```

每个 sample HDF5 包含：

```text
input/event_voxel         # [B,2,H,W]
events/t                  # window 内 raw event timestamps
events/x
events/y
events/p
label/slip                # scalar, 0/1
meta attrs:
    dataset_name
    sequence_id
    sensor_type
    task
    event_source
    v2e_config_path
    window_ms
    stride_ms
    bins
    representation
    processing_version
    t_start
    t_end
    t_label
    frame_index
```

## 使用命令

```bash
python scripts/extract_frames_tacbench.py \
  --input data_raw/tacbench_t2 \
  --output data_intermediate/tacbench_t2_frames \
  --resize 128 128 \
  --fps 30

python scripts/run_v2e_batch.py \
  --input_frames data_intermediate/tacbench_t2_frames \
  --output_events data_intermediate/tacbench_t2_events \
  --config configs/v2e_default.yaml

python scripts/build_slip_dataset.py \
  --frames data_intermediate/tacbench_t2_frames \
  --events data_intermediate/tacbench_t2_events \
  --output data_processed/slip_binary \
  --window_ms 50 \
  --stride_ms 10 \
  --bins 10

python scripts/verify_dataset.py \
  --input data_processed/slip_binary \
  --task slip_binary
```

`summary.json` 记录 sequence 数、sample 数、类别比例、平均 event count、空 window 比例和 split map。`verification_report.json` 会检查 sample 可读性、label 是否为 0/1、voxel shape，以及 train/val/test 是否存在 sequence 泄漏。

## 远程全量生成结果

远程目录：

```text
/lamport/shared/jiajunlu/TacSpike/dataset
```

本次 TacBench/Sparsh 分支已经在远程完成全量转换：

```text
raw:        data_raw/tacbench_t2_digit
frames:     data_intermediate/tacbench_t2_frames
events:     data_intermediate/tacbench_t2_events
processed:  data_processed/slip_binary
logs:       logs/tacbench_full.log
            logs/tacbench_sharded_build.log
```

实际参数：

```yaml
num_sequences: 1559
resolution: [128, 128]
event_source: synthetic_frame_diff
window_ms: 50
stride_ms: 10
bins: 10
format: sharded_hdf5_v1
samples_per_shard: 512
```

因为 10 ms stride 会产生 867,920 个样本，逐 sample HDF5 在远程共享盘触发了 `No space left on device` 的小文件/配额问题。最终产物改为 sharded HDF5，样本定义不变，只改变物理存储布局。

最终结构：

```text
data_processed/slip_binary/
    shards/
        train/shard_00000.h5 ...
        val/shard_00000.h5 ...
        test/shard_00000.h5 ...
    manifest.csv
    summary.json
    verification_report.json
    baseline_report.json
```

shard 数量：

```text
train: 1189
val:   245
test:  263
```

每个 shard HDF5 包含：

```text
input/event_voxel    # [N, 10, 2, 128, 128]
label/slip           # [N]
meta/event_count     # [N]
meta/sequence_id     # [N]
meta/sample_id       # [N]
meta/t_start         # [N]
meta/t_end           # [N]
meta/t_label         # [N]
meta/frame_index     # [N]
```

全量验证结果：

```text
num_samples_total:       867920
split_counts:            train 608363, val 125097, test 134460
num_slip_samples:        239630
num_no_slip_samples:     628290
class_ratio_slip:        0.2761
voxel_shape:             (10, 2, 128, 128)
sequence_leakage:        false
mean_event_count/window: 3.69e-05
empty_window_ratio:      0.999993
```

示例 CNN baseline 已在 A100 上运行：

```text
train_samples: 608363
eval_samples:  134460
epochs:        3
device:        cuda

CNN:
  accuracy:  0.2693
  precision: 0.2693
  recall:    1.0000
  f1:        0.4244

majority baseline:
  accuracy:  0.7307
  f1:        0.0000
```

该 baseline 说明数据可以被完整读取并训练，但当前 `synthetic_frame_diff` 在 TacBench DIGIT 帧上产生的事件过稀疏，模型退化为全预测 slip。后续正式训练 SNN 前，建议优先调整事件生成后端或阈值，而不是先调分类器结构。

## Sharded 读取示例

```python
from pathlib import Path
import h5py

root = Path("/lamport/shared/jiajunlu/TacSpike/dataset/data_processed/slip_binary")
shard = sorted((root / "shards" / "train").glob("*.h5"))[0]

with h5py.File(shard, "r") as h5:
    x = h5["input/event_voxel"][0]  # [10, 2, 128, 128]
    y = int(h5["label/slip"][0])
    seq = h5["meta/sequence_id"][0]
```
