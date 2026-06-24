#!/bin/bash
#SBATCH --job-name=tac_v2e_marker
#SBATCH --partition=makkapakka
#SBATCH --gres=gpu:nvidia_geforce_rtx_3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=36:00:00
#SBATCH --array=0-4%5
#SBATCH --output=/capsule/home/jiajunlu/work/TacSpike_Dataset/fics_jobs/v2e_touchgo_%A_%a.out
#SBATCH --error=/capsule/home/jiajunlu/work/TacSpike_Dataset/fics_jobs/v2e_touchgo_%A_%a.err

set -euxo pipefail

ROOT=/lamport/makkapakka/jiajunlu/TacSpike_Dataset
SHARD_OFFSET=${SHARD_OFFSET:-0}
NUM_SHARDS=${NUM_SHARDS:-5}
SHARD_INDEX=$((SLURM_ARRAY_TASK_ID + SHARD_OFFSET))

cd "$ROOT"
hostname
date
echo "SLURM_JOB_ID=$SLURM_JOB_ID"
echo "SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID"
echo "SHARD_INDEX=$SHARD_INDEX"
echo "NUM_SHARDS=$NUM_SHARDS"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"

source /capsule/home/jiajunlu/miniconda3/etc/profile.d/conda.sh
conda activate a100-torch

python scripts/dataset/run_v2e_1khz_batch.py \
  --input_videos /lamport/shared/jiajunlu/TacSpike/dataset/data_raw/touch_and_go \
  --sequence-root /lamport/shared/jiajunlu/TacSpike/dataset/data_intermediate/touchgo_marker_tracking \
  --timestamps-root /lamport/shared/jiajunlu/TacSpike/dataset/data_intermediate/touchgo_marker_tracking \
  --video-name gelsight.mp4 \
  --output_events "$ROOT/data_intermediate_v2e_1khz/touchgo_events" \
  --v2e "$ROOT/external/v2e" \
  --slomo-model "$ROOT/external/v2e/input/SuperSloMo39.ckpt" \
  --timestamp-resolution-ms 1.0 \
  --output-width 128 \
  --output-height 128 \
  --batch-size 1 \
  --num-shards "$NUM_SHARDS" \
  --shard-index "$SHARD_INDEX" \
  --skip-existing
