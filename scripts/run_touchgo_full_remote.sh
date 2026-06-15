#!/usr/bin/env bash
set -euo pipefail

cd /lamport/shared/jiajunlu/TacSpike/dataset
PY=.conda/envs/spiketac/bin/python

date
hostname

"$PY" scripts/extract_frames_touchgo.py \
  --input data_raw/touch_and_go \
  --output data_intermediate/touchgo_frames \
  --resize 128 128

"$PY" scripts/run_marker_tracking.py \
  --input_frames data_intermediate/touchgo_frames \
  --output data_intermediate/touchgo_marker_tracking \
  --config configs/marker_tracking.yaml

"$PY" scripts/run_v2e_batch.py \
  --input_frames data_intermediate/touchgo_frames \
  --output_events data_intermediate/touchgo_events \
  --config configs/v2e_default.yaml

"$PY" scripts/build_marker_dataset.py \
  --frames data_intermediate/touchgo_frames \
  --events data_intermediate/touchgo_events \
  --tracking data_intermediate/touchgo_marker_tracking \
  --output data_processed/marker_displacement \
  --window_ms 50 \
  --stride_ms "${TOUCHGO_STRIDE_MS:-200}" \
  --bins 10 \
  --target incremental \
  --no-store-events

"$PY" scripts/verify_dataset.py \
  --input data_processed/marker_displacement \
  --task marker_displacement \
  --output data_processed/marker_displacement/verification_report.json

date
