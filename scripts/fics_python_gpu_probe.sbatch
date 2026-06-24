#!/bin/bash
#SBATCH --job-name=tac_pyprobe
#SBATCH --partition=makkapakka
#SBATCH --nodelist=makkapakka03
#SBATCH --gres=gpu:nvidia_geforce_rtx_3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=/capsule/home/jiajunlu/work/TacSpike_Dataset/fics_jobs/python_gpu_probe_%j.out
#SBATCH --error=/capsule/home/jiajunlu/work/TacSpike_Dataset/fics_jobs/python_gpu_probe_%j.err

set -euxo pipefail

hostname
date
source /capsule/home/jiajunlu/miniconda3/etc/profile.d/conda.sh
conda activate a100-torch
python - <<'PY'
import os
import torch

print("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("torch", torch.__version__)
print("cuda runtime", torch.version.cuda)
print("is_available", torch.cuda.is_available())
print("device_count", torch.cuda.device_count())
if torch.cuda.is_available():
    x = torch.randn(8, device="cuda")
    print("device_name", torch.cuda.get_device_name(0))
    print("tensor_sum", float(x.sum()))
PY

cd /capsule/home/jiajunlu/work/TacSpike_Dataset/external/v2e
python v2e.py --help >/tmp/tac_v2e_help.txt
tail -20 /tmp/tac_v2e_help.txt
