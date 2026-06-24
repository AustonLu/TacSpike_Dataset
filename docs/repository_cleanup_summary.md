# 仓库可用性整理说明

## 整理目标

这个 Git 仓库定位为 TacSpike 数据集的代码仓库，主要保存：

- 数据集生成脚本。
- 数据集校验脚本。
- baseline 训练脚本。
- Hugging Face 发布包整理脚本。
- fics/makkapakka 集群运行脚本。
- 数据集说明和发布文档。

数据本体不放在 GitHub，已经拆成两个 Hugging Face dataset：

- `AustonLu/tacspike-slip-detection-1khz`
- `AustonLu/tacspike-marker-displacement-1khz`

## 当前目录

```text
spiketac_dataset/  # HDF5、事件、voxelize、split 等可复用工具
scripts/
  dataset/        # 1kHz v2e + SuperSloMo sequence 数据生成主线
  evaluation/     # verify_dataset 和 CNN baseline
  release/        # 发布包生成、dataset card、checksum、release 校验
  cluster/fics/   # fics/makkapakka 上可复现运行的 sbatch
  download/       # 原始数据或 HF 数据下载辅助
  dev/            # fixture 和开发工具
configs/          # v2e 与 marker tracking 配置
examples/         # 数据集下载后的读取示例
docs/             # 改造规范、最终数据说明、发布流程和整理记录
log/              # baseline 与实验摘要
```

## 删除内容

本轮整理删除了不再属于当前 v1.0 发布主线的历史内容：

- 早期 synthetic/linear event pipeline。
- 早期 per-window/sharded HDF5 构建脚本。
- 旧远程 shell wrapper。
- GPU/CUDA probe。
- 远程同步、事件计数、项目复制等一次性集群排障脚本。
- 描述旧 synthetic/linear 流程的过时说明文档。

保留内容只覆盖当前已经用于生成和发布 TacSpike v1.0.0 的主线：v2e + SuperSloMo 1kHz 事件生成、sequence HDF5 构建、校验、baseline、release package 和 Hugging Face 发布。

## 本地忽略

`.local_hf_upload/` 是 Hugging Face 上传时的本地中转目录，已经加入 `.gitignore`，不进入仓库。其他原始数据、中间结果、处理后数据、外部 v2e 仓库和 Python 缓存也由 `.gitignore` 排除。
