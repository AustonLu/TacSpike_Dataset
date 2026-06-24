#!/bin/bash
#SBATCH --job-name=tac_pkg_rel
#SBATCH --partition=makkapakka
#SBATCH --nodelist=makkapakka03
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/capsule/home/jiajunlu/work/TacSpike_Dataset/fics_jobs/package_release_1khz_%j.out
#SBATCH --error=/capsule/home/jiajunlu/work/TacSpike_Dataset/fics_jobs/package_release_1khz_%j.err

set -euxo pipefail

CODE=/capsule/home/jiajunlu/work/TacSpike_Dataset
ROOT=/lamport/makkapakka/jiajunlu/TacSpike_Dataset
RELEASE_ROOT="$ROOT/releases/hf_v1.0.0_ready"

cd "$CODE"
CODE_COMMIT="6e9f46247734e228b3c421549a8fb08088353899-with-uncommitted-release-docs-20260624"
hostname
date

source /capsule/home/jiajunlu/miniconda3/etc/profile.d/conda.sh
conda activate a100-torch

python scripts/release/package_release_slip.py \
  --input "$ROOT/data_processed_v2e_1khz/slip_binary_w20ms" \
  --output-root "$RELEASE_ROOT" \
  --version v1.0.0 \
  --copy-mode hardlink \
  --code-commit "$CODE_COMMIT"

python scripts/release/package_release_marker.py \
  --input "$ROOT/data_processed_v2e_1khz/marker_displacement_w20ms" \
  --output-root "$RELEASE_ROOT" \
  --version v1.0.0 \
  --copy-mode hardlink \
  --code-commit "$CODE_COMMIT"

du -sh "$RELEASE_ROOT"/*
find "$RELEASE_ROOT" -maxdepth 2 -type f | sort
