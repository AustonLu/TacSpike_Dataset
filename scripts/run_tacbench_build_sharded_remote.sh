#!/usr/bin/env bash
set -euo pipefail

cd /lamport/shared/jiajunlu/TacSpike/dataset
PY=.conda/envs/spiketac/bin/python

date
hostname

"$PY" scripts/build_slip_dataset_sharded.py \
  --frames data_intermediate/tacbench_t2_frames \
  --events data_intermediate/tacbench_t2_events \
  --output data_processed/slip_binary \
  --window_ms 50 \
  --stride_ms 10 \
  --bins 10 \
  --samples-per-shard 512

"$PY" scripts/verify_dataset.py \
  --input data_processed/slip_binary \
  --task slip_binary \
  --output data_processed/slip_binary/verification_report.json

date
