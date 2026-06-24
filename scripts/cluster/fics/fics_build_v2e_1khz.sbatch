#!/bin/bash
#SBATCH --job-name=tac_build_1k
#SBATCH --partition=makkapakka
#SBATCH --nodelist=makkapakka03
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=/capsule/home/jiajunlu/work/TacSpike_Dataset/fics_jobs/build_v2e_1khz_%j.out
#SBATCH --error=/capsule/home/jiajunlu/work/TacSpike_Dataset/fics_jobs/build_v2e_1khz_%j.err

set -euxo pipefail

ROOT=/lamport/makkapakka/jiajunlu/TacSpike_Dataset
SRC=/lamport/shared/jiajunlu/TacSpike/dataset
OUT="$ROOT/data_processed_v2e_1khz"

cd "$ROOT"
hostname
date

source /capsule/home/jiajunlu/miniconda3/etc/profile.d/conda.sh
conda activate a100-torch

python scripts/dataset/quantize_v2e_events_1khz.py \
  --root "$ROOT/data_intermediate_v2e_1khz/tacbench_t2_events" \
  --resolution-ms 1.0

python scripts/dataset/quantize_v2e_events_1khz.py \
  --root "$ROOT/data_intermediate_v2e_1khz/touchgo_events" \
  --resolution-ms 1.0

python scripts/dataset/build_1khz_sequence_dataset.py \
  --task slip_binary \
  --frames "$SRC/data_intermediate/tacbench_t2_frames" \
  --events "$ROOT/data_intermediate_v2e_1khz/tacbench_t2_events" \
  --output "$OUT/slip_binary_w20ms" \
  --window_ms 20 \
  --stride_ms 1 \
  --bins 20

python scripts/dataset/build_1khz_sequence_dataset.py \
  --task marker_displacement \
  --tracking "$SRC/data_intermediate/touchgo_marker_tracking" \
  --events "$ROOT/data_intermediate_v2e_1khz/touchgo_events" \
  --output "$OUT/marker_displacement_w20ms" \
  --window_ms 20 \
  --stride_ms 1 \
  --k_ms 20 \
  --bins 20

python scripts/evaluation/verify_dataset.py \
  --input "$OUT/slip_binary_w20ms" \
  --task slip_binary

python scripts/evaluation/verify_dataset.py \
  --input "$OUT/marker_displacement_w20ms" \
  --task marker_displacement
