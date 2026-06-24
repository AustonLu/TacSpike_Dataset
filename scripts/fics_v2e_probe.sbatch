#!/bin/bash
#SBATCH --job-name=tac_v2e_probe
#SBATCH --partition=makkapakka
#SBATCH --nodelist=makkapakka03
#SBATCH --gres=gpu:nvidia_geforce_rtx_3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/capsule/home/jiajunlu/work/TacSpike_Dataset/fics_jobs/v2e_probe_%j.out
#SBATCH --error=/capsule/home/jiajunlu/work/TacSpike_Dataset/fics_jobs/v2e_probe_%j.err

set -euxo pipefail

ROOT=/lamport/makkapakka/jiajunlu/TacSpike_Dataset
cd "$ROOT"

hostname
date
source /capsule/home/jiajunlu/miniconda3/etc/profile.d/conda.sh
conda activate a100-torch

python scripts/run_v2e_1khz_batch.py \
  --input_frames /lamport/shared/jiajunlu/TacSpike/dataset/data_intermediate/tacbench_t2_frames \
  --output_events "$ROOT/data_probe_v2e/tacbench_t2_events" \
  --v2e "$ROOT/external/v2e" \
  --slomo-model "$ROOT/external/v2e/input/SuperSloMo39.ckpt" \
  --timestamp-resolution-ms 1.0 \
  --input-frame-rate 30 \
  --output-width 128 \
  --output-height 128 \
  --batch-size 1 \
  --limit-sequences 1 \
  --skip-existing

python - <<'PY'
import h5py
from pathlib import Path

root = Path("/lamport/makkapakka/jiajunlu/TacSpike_Dataset/data_probe_v2e/tacbench_t2_events")
paths = sorted(root.glob("*/events.h5"))
print("num_event_files", len(paths))
for p in paths[:3]:
    with h5py.File(p, "r") as h5:
        n = h5["events/t"].shape[0]
        print(p, "events", n, "event_source", h5.attrs.get("event_source"))
PY
