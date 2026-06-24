#!/bin/bash
#SBATCH --job-name=tac_base_1k
#SBATCH --partition=makkapakka
#SBATCH --nodelist=makkapakka03
#SBATCH --gres=gpu:nvidia_geforce_rtx_3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/capsule/home/jiajunlu/work/TacSpike_Dataset/fics_jobs/baseline_v2e_1khz_%j.out
#SBATCH --error=/capsule/home/jiajunlu/work/TacSpike_Dataset/fics_jobs/baseline_v2e_1khz_%j.err

set -euxo pipefail

ROOT=/lamport/makkapakka/jiajunlu/TacSpike_Dataset
OUT="$ROOT/data_processed_v2e_1khz"

cd "$ROOT"
hostname
date
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"

source /capsule/home/jiajunlu/miniconda3/etc/profile.d/conda.sh
conda activate a100-torch

python scripts/evaluation/train_baseline.py \
  --input "$OUT/slip_binary_w20ms" \
  --task slip_binary \
  --epochs 1 \
  --max-train-samples 20000 \
  --max-eval-samples 5000

python scripts/evaluation/train_baseline.py \
  --input "$OUT/marker_displacement_w20ms" \
  --task marker_displacement \
  --epochs 1 \
  --max-train-samples 20000 \
  --max-eval-samples 5000
