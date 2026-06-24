# v2e + SuperSloMo 1kHz 示例 baseline 记录

## 运行目的

这次 baseline 的目的不是追求最终精度，而是验证新版数据集可以被训练代码端到端消费：

- 读取 sequence-level HDF5。
- 根据 `windows/t_start` 和 `windows/t_end` 动态截取事件。
- 将事件 voxelize 成 `(20, 2, 128, 128)`。
- 读取 1kHz 标签并与窗口对齐。
- 在 GPU 上完成一次训练和评估循环。

运行作业：

```text
SLURM job: 83323
node: makkapakka03
script: scripts/fics_baseline_v2e_1khz.sbatch
device: cuda
epochs: 1
train_samples: 20,000
eval_samples: 5,000
```

## 使用的模型

`scripts/train_baseline.py` 使用一个小型 CNN。输入不是 SNN spike state，而是从事件窗口临时生成的 dense voxel：

```text
input shape: (channels, height, width)
channels = bins * polarity = 20 * 2 = 40
height = 128
width = 128
```

滑移分支输出二分类 logits，使用 cross entropy。marker 分支输出每个 marker 的二维位移，使用 `valid_mask` 只在有效 marker 上计算误差。

## 滑移二分类结果

```text
task: slip_binary
device: cuda
train_samples: 20,000
eval_samples: 5,000
epochs: 1

CNN:
  accuracy: 0.2776
  precision: 0.2776
  recall: 1.0000
  f1: 0.434565

majority_baseline:
  accuracy: 0.7224
  precision: 0.0000
  recall: 0.0000
  f1: 0.0000
```

这个结果说明训练循环跑通了，但模型在 1 epoch 小样本设置下基本倾向于预测滑移类。由于评估抽样中的非滑移类更多，多数类 baseline 的 accuracy 更高。这里不应把该数值当作最终滑移检测性能。

## Marker displacement 结果

```text
task: marker_displacement
device: cuda
train_samples: 20,000
eval_samples: 5,000
epochs: 1
num_markers: 16

CNN:
  epe_px: 0.087054
  mae_px: 0.055520

zero_motion_baseline:
  epe_px: 0.070069
  mae_px: 0.044689
```

marker 分支的 CNN 在这次短训练中没有超过 zero-motion baseline。原因主要是训练只跑 1 epoch、抽样很小，并且大部分 20ms incremental displacement 本身接近 0。这个结果仍然完成了数据读取、marker padding、`valid_mask` 和回归 loss 的端到端验证。

## 结论

两条 baseline 都已经证明新版 `data_processed_v2e_1khz` 可以被训练脚本读取并完成 GPU 训练。后续真正评估 SNN 或更强 baseline 时，应至少处理以下问题：

- 滑移分支需要处理类别不均衡，不能只看 accuracy。
- marker 分支需要针对近零位移占比高的问题设计更合适的采样或 loss。
- 训练时应优先实现高效 dataloader 或缓存策略，因为 marker 分支动态 voxelization 明显慢于 GPU 前向本身。
