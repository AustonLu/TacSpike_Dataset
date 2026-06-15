# 1kHz Dataset Generation Results

Remote root:

```text
/lamport/shared/jiajunlu/TacSpike/dataset
```

The previous dataset version remains under:

```text
data_processed/slip_binary
data_processed/marker_displacement
```

The new 1kHz version is under:

```text
data_processed_1khz/slip_binary_w20ms
data_processed_1khz/marker_displacement_w20ms
```

## Slip Binary

Path:

```text
data_processed_1khz/slip_binary_w20ms
```

Generation command:

```bash
python scripts/build_1khz_sequence_dataset.py \
  --task slip_binary \
  --frames data_intermediate/tacbench_t2_frames \
  --output data_processed_1khz/slip_binary_w20ms \
  --window_ms 20 \
  --stride_ms 1 \
  --bins 20 \
  --regenerate-events
```

Actual summary:

```text
format: sequence_hdf5_1khz_v1
event_source: linear_interpolated_frame_diff_1khz
num_sequences: 1559
num_windows: 28,952,409
split_counts: train 20,293,980 / val 4,173,170 / test 4,485,259
window_ms: 20
stride_ms: 1
bins: 20
class_ratio_slip: 0.2743358938
```

Verification passed with no sequence leakage:

```text
data_processed_1khz/slip_binary_w20ms/verification_report.json
```

Example CNN baseline report:

```text
data_processed_1khz/slip_binary_w20ms/baseline_report.json
```

The baseline used 20,000 train and 5,000 eval windows sampled across sequences.
The event stream is extremely sparse for TacBench under the current
frame-difference event source, so this report is a loader/model sanity check
rather than a final performance result.

## Marker Displacement

Path:

```text
data_processed_1khz/marker_displacement_w20ms
```

Generation command:

```bash
python scripts/build_1khz_sequence_dataset.py \
  --task marker_displacement \
  --tracking data_intermediate/touchgo_marker_tracking \
  --raw-video-root data_raw/touch_and_go \
  --output data_processed_1khz/marker_displacement_w20ms \
  --window_ms 20 \
  --stride_ms 1 \
  --k_ms 20 \
  --bins 20 \
  --regenerate-events
```

Actual summary:

```text
format: sequence_hdf5_1khz_v1
event_source: linear_interpolated_frame_diff_1khz
num_sequences: 140
num_windows: 39,071,182
split_counts: train 27,694,993 / val 4,426,587 / test 6,949,602
window_ms: 20
stride_ms: 1
k_ms: 20
bins: 20
mean_valid_marker_ratio: 0.942123
mean_incremental_epe_px: 0.061964
```

Verification passed with no sequence leakage:

```text
data_processed_1khz/marker_displacement_w20ms/verification_report.json
```

Example CNN baseline report:

```text
data_processed_1khz/marker_displacement_w20ms/baseline_report.json
```

The marker baseline pads sequences to the maximum marker count in the sampled
batch and masks invalid/padded markers during loss and evaluation.

## Notes

The upstream v2e path was prepared in `scripts/run_v2e_1khz_batch.py`, but on
`miller` the v2e dependency `dv_processing` failed to install from pip because
it attempted a source build and exited during build metadata generation. The
generated dataset therefore uses the project-local deterministic 1ms
linear-threshold event interpolator. Labels and window indices are still on the
required 1kHz grid.

Touch-and-Go frame extraction to PNG was also attempted, but the remote file
system hit `Errno 28` during many-small-file writes. The final marker dataset
was generated directly from raw `gelsight.mp4` files without storing extracted
PNG frames.
