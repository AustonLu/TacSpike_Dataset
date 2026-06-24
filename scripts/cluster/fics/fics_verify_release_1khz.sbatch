#!/bin/bash
#SBATCH --job-name=tac_ver_rel
#SBATCH --partition=makkapakka
#SBATCH --nodelist=makkapakka03
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=/capsule/home/jiajunlu/work/TacSpike_Dataset/fics_jobs/verify_release_1khz_%j.out
#SBATCH --error=/capsule/home/jiajunlu/work/TacSpike_Dataset/fics_jobs/verify_release_1khz_%j.err

set -euxo pipefail

CODE=/capsule/home/jiajunlu/work/TacSpike_Dataset
REL=/lamport/makkapakka/jiajunlu/TacSpike_Dataset/releases/hf_v1.0.0_ready

cd "$CODE"
hostname
date

source /capsule/home/jiajunlu/miniconda3/etc/profile.d/conda.sh
conda activate a100-torch

python scripts/evaluation/verify_dataset.py \
  --input "$REL/tacspike-slip-detection-1khz-v1.0.0" \
  --task slip_binary

python scripts/evaluation/verify_dataset.py \
  --input "$REL/tacspike-marker-displacement-1khz-v1.0.0" \
  --task marker_displacement

cd "$REL/tacspike-slip-detection-1khz-v1.0.0"
sha256sum -c SHA256SUMS.txt
python - <<'PY'
import csv
from pathlib import Path
with open("manifest_sequences.csv", newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
assert rows, "empty manifest_sequences.csv"
assert all(not row["sequence_path"].startswith("/") for row in rows), "absolute path found"
assert all(Path(row["sequence_path"]).parts[0] == "sequences" for row in rows), "unexpected sequence_path"
print("slip manifest relative paths ok", len(rows))
PY

cd "$REL/tacspike-marker-displacement-1khz-v1.0.0"
sha256sum -c SHA256SUMS.txt
python - <<'PY'
import csv
from pathlib import Path
with open("manifest_sequences.csv", newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
assert rows, "empty manifest_sequences.csv"
assert all(not row["sequence_path"].startswith("/") for row in rows), "absolute path found"
assert all(Path(row["sequence_path"]).parts[0] == "sequences" for row in rows), "unexpected sequence_path"
print("marker manifest relative paths ok", len(rows))
PY

du -sh "$REL"/*
