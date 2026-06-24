# 两个分支的数据集改造规范

版本：v0.1  
目的：把 TacBench T2 / Sparsh force-slip 和 Touch-and-Go GelSight’17 marker 视频改造成适用于 event-based / SNN 训练的数据集。

---

## 0. 总体改造目标

最终得到两个 processed dataset：

```text
processed_slip_binary/
    用于滑移二分类：event window → no_slip/slip
```

```text
processed_marker_displacement/
    用于 marker displacement 回归：event window → sparse marker displacement
```

两个数据集都应该统一成可直接训练的 HDF5 / NPZ 格式，并保留完整 metadata，确保后续可复现。

---

# 1. Branch A 数据集改造：TacBench T2 / Sparsh force-slip

## 1.1 原始数据

目标数据：

```text
TacBench T2 / Sparsh force-slip
```

原始信息应包含：

```text
tactile frames or tactile frame sequence
force sequence, optional
slip labels
trajectory id
sensor type, e.g. DIGIT or GelSight Mini
```

原始 slip label：

```text
0 = no_slip
1 = slip
```

---

## 1.2 改造后的任务

```text
event window → binary slip classification
```

标签保持二分类：

```text
y ∈ {0, 1}
0 = no_slip
1 = slip
```

不做三分类，不构造 incipient slip。

---

## 1.3 改造步骤

## Step A1：读取原始 trajectory

输入：

```text
dataset_slip_forces.pkl or equivalent raw files
```

输出内部结构：

```python
trajectory = {
    "sequence_id": str,
    "frames": np.ndarray or List[str],      # [T,H,W,C] or frame paths
    "timestamps": np.ndarray,               # [T]
    "slip_labels": np.ndarray,              # [T]
    "force": np.ndarray | None,             # [T,3] optional
    "sensor_type": str,
}
```

需要检查：

```text
T 是否一致
timestamps 是否单调递增
slip_labels 是否只包含 0/1
frame 数量是否与 label 数量对齐
```

---

## Step A2：导出 tactile frame sequence

如果原始数据已经是 frame path，直接建立索引。

如果原始数据是 pickle / tensor，导出为：

```text
data_intermediate/tacbench_t2_frames/{sequence_id}/
    000000.png
    000001.png
    ...
    timestamps.npy
    slip_labels.npy
    force.npy, optional
    meta.json
```

建议统一图像尺寸：

```text
128×128 first version
```

注意：

```text
不要改变时间顺序
不要随机打乱同一条 trajectory 内的帧
```

---

## Step A3：用 v2e 转 synthetic events

输入：

```text
frame sequence or reconstructed mp4
```

输出：

```text
data_intermediate/tacbench_t2_events/{sequence_id}/
    events.h5
    v2e_config.json
    timestamps.npy
    slip_labels.npy
    meta.json
```

事件格式：

```text
events.t: [Ne]
events.x: [Ne]
events.y: [Ne]
events.p: [Ne]
```

推荐 v2e 参数第一版：

```yaml
resolution: [128, 128]
slomo_factor: 4
pos_thres: 0.2
neg_thres: 0.2
sigma_thres: 0.03
cutoff_hz: 30
leak_rate_hz: 0.1
shot_noise_rate_hz: 0.1
```

---

## Step A4：构建 event window samples

对每个标签时刻 `t_i`：

```text
event_window_i = events[t_i - window_ms, t_i]
label_i = slip_labels[i]
```

推荐初始参数：

```yaml
window_ms: 50
stride_ms: 10
representation: event_voxel
bins: 10
```

输出：

```text
processed_slip_binary/{split}/{sample_id}.h5
```

字段：

```text
events/t
events/x
events/y
events/p
label/slip
meta/sequence_id
meta/t_start
meta/t_end
meta/t_label
meta/sensor_type
```

如果保存 event voxel：

```text
input/event_voxel: [B,2,H,W]
label/slip: scalar
```

---

## Step A5：数据划分

推荐按 trajectory 划分，不要按 frame 随机划分，避免泄漏：

```text
train: 70%
val: 15%
test: 15%
```

约束：

```text
同一 trajectory 只能出现在一个 split 中
尽量保持 slip/no_slip 比例接近
尽量保持 object / sensor 分布均衡
```

---

## 1.4 Branch A 质量检查

必须检查：

```text
slip/no_slip 类别比例
每条 trajectory 的 slip 时间分布
event rate 是否异常
空 event window 比例
event frame 可视化是否合理
label 与 frame/event 是否对齐
```

建议输出统计：

```text
num_sequences
num_samples
num_slip_samples
num_no_slip_samples
class_ratio
mean_event_count_per_window
empty_window_ratio
```

---

## 1.5 Branch A 最小可用 baseline

在正式训练 SNN 前，先做：

```text
event voxel → small CNN → slip/no_slip
```

如果 CNN baseline 都跑不起来，说明数据改造、label 对齐或 event 转换可能有问题。

---

# 2. Branch B 数据集改造：Touch-and-Go GelSight’17 marker video

## 2.1 原始数据

目标数据：

```text
Touch-and-Go GelSight’17 marker videos
```

典型文件：

```text
gelsight.mp4
time2.npy
gelsight_frame/, optional
```

原始数据不直接提供 marker displacement 标签，需要自己生成。

---

## 2.2 改造后的任务

建议第一版做：

```text
event window → marker displacement increment
```

标签为：

```text
ΔD_marker[i] = D_marker[i] - D_marker[i-k]
```

其中：

```text
D_marker[i] = marker_cur[i] - marker_ref
```

也就是说，保存两种标签：

```text
absolute displacement: D_marker[i]
incremental displacement: ΔD_marker[i]
```

训练第一版优先使用 incremental displacement，因为更符合 event 输入的动态性质。

---

## 2.3 改造步骤

## Step B1：视频解帧

输入：

```text
gelsight.mp4
time2.npy
```

输出：

```text
data_intermediate/touchgo_frames/{sequence_id}/
    000000.png
    000001.png
    ...
    timestamps.npy
    meta.json
```

注意：

```text
帧编号必须和 timestamp 一一对应
尽量保留原始分辨率版本
另存 128×128 或 224×224 训练版本
```

---

## Step B2：marker tracking

使用：

```text
GelSight/tracking
```

对每条视频逐帧跟踪 marker。

目标输出：

```text
data_intermediate/touchgo_marker_tracking/{sequence_id}/
    marker_ref.npy       # [N,2]
    marker_cur.npy       # [T,N,2]
    marker_disp.npy      # [T,N,2]
    valid_mask.npy       # [T,N]
    timestamps.npy       # [T]
    tracking_meta.json
```

字段定义：

```text
marker_ref[n] = [x_ref, y_ref]
marker_cur[t,n] = [x_cur, y_cur]
marker_disp[t,n] = marker_cur[t,n] - marker_ref[n]
valid_mask[t,n] = 1 if marker n is valid at frame t else 0
```

---

## Step B3：reference frame 选择

第一版：

```text
reference frame = first frame of each clip
```

后续增强：

```text
reference frame = first stable no-contact frame
```

自动 reference 选择规则可以是：

```text
取前 K 帧
计算 marker motion 或 image difference
选择 motion 最小的一帧作为 reference
```

推荐第一版先不要复杂化。

---

## Step B4：tracking 结果清洗

建议初始规则：

```yaml
max_disp_px: 30
max_frame_jump_px: 10
min_valid_markers_ratio: 0.7
```

处理逻辑：

```text
若单 marker 位移超过 max_disp_px → valid_mask=0
若相邻帧 marker jump 超过 max_frame_jump_px → valid_mask=0
若一帧有效 marker 比例低于 min_valid_markers_ratio → 丢弃该帧样本
```

需要保存：

```text
raw tracking result
cleaned tracking result
cleaning log
```

不要覆盖原始 tracking 输出。

---

## Step B5：用 v2e 转 synthetic events

输入：

```text
同一段 gelsight.mp4 或同一批 extracted frames
```

输出：

```text
data_intermediate/touchgo_events/{sequence_id}/
    events.h5
    v2e_config.json
    timestamps.npy
    meta.json
```

注意：

```text
v2e 输入必须和 marker tracking 使用的 frame/timestamp 一致
否则 event-label 对齐会出错
```

---

## Step B6：构建 event-window displacement samples

对每个当前时刻 `t_i`，构造：

```text
event_window_i = events[t_i - window_ms, t_i]
label_abs_i = marker_disp[i]
label_inc_i = marker_disp[i] - marker_disp[i-k]
valid_mask_i = valid_mask[i] & valid_mask[i-k]
```

推荐：

```yaml
window_ms: 50
k: 对应 50 ms 前的 frame index
representation: event_voxel
bins: 10
```

输出：

```text
processed_marker_displacement/{split}/{sample_id}.h5
```

字段：

```text
events/t
events/x
events/y
events/p
input/event_voxel, optional
label/marker_disp_abs      # [N,2]
label/marker_disp_inc      # [N,2]
label/valid_mask           # [N]
label/marker_ref           # [N,2]
label/marker_cur           # [N,2]
meta/sequence_id
meta/t_start
meta/t_end
meta/t_label
meta/reference_frame_id
```

---

## Step B7：数据划分

同样按 sequence 划分：

```text
train: 70%
val: 15%
test: 15%
```

不要把同一段视频切出来的窗口同时放进 train 和 test。

---

## 2.4 Branch B 质量检查

必须检查：

```text
每条视频 marker 数量 N 是否稳定
valid marker ratio
tracking failure rate
位移分布 dx/dy histogram
最大位移是否合理
event count 是否与运动强度相关
event window 与 marker displacement 是否同步
```

建议可视化：

```text
原始 GelSight frame
marker reference points
marker current points
marker displacement arrows
event count image
valid/invalid marker mask
```

---

## 2.5 Branch B 最小可用 baseline

先做：

```text
event voxel → CNN regressor → marker displacement increment
```

评价：

```text
MAE_px
EPE_px
zero-motion baseline comparison
temporal smoothness
```

如果模型不能超过 zero-displacement baseline，需要检查：

```text
event 是否太稀疏
label 是否对齐
marker tracking 是否噪声太大
window 是否过短
```

---

# 3. 两个数据集的统一 sample 命名

建议 sample id：

```text
{dataset}_{sequence_id}_{t_start_ms}_{t_end_ms}.h5
```

例子：

```text
tacbenchT2_seq00012_001200_001250.h5
touchgo_seq00345_004000_004050.h5
```

---

# 4. 通用 metadata 规范

每个 processed sample 都保存：

```json
{
  "dataset_name": "tacbench_t2" or "touch_and_go",
  "sequence_id": "...",
  "sensor_type": "...",
  "task": "slip_binary" or "marker_displacement",
  "event_source": "v2e_synthetic",
  "v2e_config_path": "...",
  "window_ms": 50,
  "representation": "event_voxel",
  "processing_version": "v0.1"
}
```

---

# 5. 建议脚本接口

## 5.1 extract_frames_tacbench.py

```bash
python scripts/dataset/extract_frames_tacbench.py \
  --input data_raw/tacbench_t2 \
  --output data_intermediate/tacbench_t2_frames \
  --resize 128 128
```

---

## 5.2 extract_frames_touchgo.py

```bash
python scripts/dataset/extract_frames_touchgo.py \
  --input data_raw/touch_and_go \
  --output data_intermediate/touchgo_frames \
  --keep-original \
  --resize 128 128
```

---

## 5.3 run_v2e_1khz_batch.py

```bash
python scripts/dataset/run_v2e_1khz_batch.py \
  --input_frames data_intermediate/tacbench_t2_frames \
  --output_events data_intermediate/tacbench_t2_events \
  --v2e external/v2e \
  --slomo-model external/v2e/input/SuperSloMo39.ckpt
```

```bash
python scripts/dataset/run_v2e_1khz_batch.py \
  --input_frames data_intermediate/touchgo_frames \
  --output_events data_intermediate/touchgo_events \
  --v2e external/v2e \
  --slomo-model external/v2e/input/SuperSloMo39.ckpt
```

---

## 5.4 run_marker_tracking.py

```bash
python scripts/dataset/run_marker_tracking.py \
  --input_frames data_intermediate/touchgo_frames \
  --output data_intermediate/touchgo_marker_tracking \
  --config configs/marker_tracking.yaml
```

---

## 5.5 build_1khz_sequence_dataset.py：滑移二分类

```bash
python scripts/dataset/build_1khz_sequence_dataset.py \
  --task slip_binary \
  --frames data_intermediate/tacbench_t2_frames \
  --events data_intermediate/tacbench_t2_events \
  --output data_processed_v2e_1khz/slip_binary_w20ms \
  --window_ms 20 \
  --stride_ms 1 \
  --bins 20
```

---

## 5.6 build_1khz_sequence_dataset.py：marker displacement

```bash
python scripts/dataset/build_1khz_sequence_dataset.py \
  --task marker_displacement \
  --frames data_intermediate/touchgo_frames \
  --events data_intermediate/touchgo_events \
  --tracking data_intermediate/touchgo_marker_tracking \
  --output data_processed_v2e_1khz/marker_displacement_w20ms \
  --window_ms 20 \
  --stride_ms 1 \
  --k_ms 20 \
  --bins 20
```

---

## 5.7 verify_dataset.py

```bash
python scripts/evaluation/verify_dataset.py \
  --input data_processed/slip_binary \
  --task slip_binary
```

```bash
python scripts/evaluation/verify_dataset.py \
  --input data_processed/marker_displacement \
  --task marker_displacement
```

---

# 6. 数据改造验收标准

## 6.1 Slip binary dataset

必须满足：

```text
能随机读取 sample
能恢复 event frame / event voxel
label 为 0/1
train/val/test 无 sequence 泄漏
class ratio 统计正常
空 event window 比例可接受
```

最低验收：

```text
CNN baseline F1 > majority baseline
```

---

## 6.2 Marker displacement dataset

必须满足：

```text
能随机读取 sample
能恢复 event frame / event voxel
marker_disp_abs / marker_disp_inc shape 正确
valid_mask shape 正确
marker arrows 可视化合理
train/val/test 无 sequence 泄漏
```

最低验收：

```text
CNN baseline EPE < zero-displacement baseline
```

---

# 7. 需要特别记录的实验变量

## v2e 变量

```text
resolution
slomo_factor
pos_thres
neg_thres
sigma_thres
noise settings
```

## event representation 变量

```text
raw events
event count image
event voxel grid
time surface
```

## window 变量

```text
window_ms
stride_ms
bins
```

## marker tracking 变量

```text
reference frame selection
valid marker threshold
max displacement threshold
max frame jump threshold
```

---

# 8. 最终开发优先级

推荐顺序：

```text
1. TacBench T2 → v2e → slip/no_slip CNN baseline
2. TacBench T2 → v2e → slip/no_slip SNN baseline
3. Touch-and-Go → GelSight/tracking → marker displacement label
4. Touch-and-Go → v2e → marker displacement CNN baseline
5. Touch-and-Go → v2e → marker displacement SNN baseline
6. 两个分支共享 event encoder / representation
```

---

# 9. 主要外部资源

- Sparsh / TacBench GitHub: https://github.com/facebookresearch/sparsh
- Sparsh project page: https://sparsh-ssl.github.io/
- Touch-and-Go project page: https://touch-and-go.github.io/
- Touch-and-Go paper: https://arxiv.org/abs/2211.12498
- GelSight marker tracking: https://github.com/GelSight/tracking
- GelSight SDK marker tracker demo: https://github.com/gelsightinc/gsrobotics
- v2e GitHub: https://github.com/SensorsINI/v2e
- v2e project page: https://sites.google.com/view/video2events/home
