#!/usr/bin/env bash
set -euo pipefail

cd /lamport/shared/jiajunlu/TacSpike/dataset
PY=.conda/envs/spiketac/bin/python

date

"$PY" scripts/build_marker_dataset.py \
  --frames data_intermediate/touchgo_frames \
  --events data_intermediate/touchgo_events \
  --tracking data_intermediate/touchgo_marker_tracking \
  --output data_processed/marker_displacement \
  --window_ms 50 \
  --stride_ms "${TOUCHGO_STRIDE_MS:-1000}" \
  --bins 10 \
  --target incremental \
  --no-store-events

"$PY" scripts/verify_dataset.py \
  --input data_processed/marker_displacement \
  --task marker_displacement \
  --output data_processed/marker_displacement/verification_report.json

date
