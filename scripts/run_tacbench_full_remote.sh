#!/usr/bin/env bash
set -euo pipefail

cd /lamport/shared/jiajunlu/TacSpike/dataset
PY=.conda/envs/spiketac/bin/python

date
hostname

"$PY" scripts/extract_frames_tacbench.py \
  --input data_raw/tacbench_t2_digit \
  --output data_intermediate/tacbench_t2_frames \
  --resize 128 128 \
  --fps 30

"$PY" scripts/run_v2e_batch.py \
  --input_frames data_intermediate/tacbench_t2_frames \
  --output_events data_intermediate/tacbench_t2_events \
  --config configs/v2e_default.yaml

"$PY" scripts/build_slip_dataset.py \
  --frames data_intermediate/tacbench_t2_frames \
  --events data_intermediate/tacbench_t2_events \
  --output data_processed/slip_binary \
  --window_ms 50 \
  --stride_ms 10 \
  --bins 10 \
  --no-store-events

"$PY" scripts/verify_dataset.py \
  --input data_processed/slip_binary \
  --task slip_binary \
  --output data_processed/slip_binary/verification_report.json

date
