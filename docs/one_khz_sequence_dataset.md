# 1kHz Sequence Dataset

This version keeps the existing processed datasets unchanged and writes a new
version under `data_processed_1khz/`.

## Conversion Principle

The 1kHz version uses a 1 ms time grid:

- `stride_ms = 1`: every adjacent training window endpoint is 1 ms apart.
- `window_ms = 20` by default, and the builder enforces the requested 10-20 ms range.
- `timestamp_resolution_ms = 1`: event timestamps are quantized to 1 ms.
- Slip labels are interpolated with zero-order hold, because the label is a discrete class.
- Marker positions and displacements are linearly interpolated to each 1 ms label time.
- Marker validity is zero-order held, and incremental displacement uses `k_ms` before the label time.

When upstream v2e is available, run `scripts/run_v2e_1khz_batch.py` with
`--timestamp_resolution 0.001` through its `--timestamp-resolution-ms 1.0`
argument. If the full v2e/SuperSloMo stack is unavailable on the server, the
builder can regenerate events with a deterministic linear threshold-crossing
interpolator that preserves the same 1 ms event timestamp grid.

The dataset is sequence-level HDF5 rather than per-window dense HDF5. This avoids
storing millions of almost identical overlapping 20 ms windows. Each window is
represented by its 1 ms endpoint and label; loaders voxelize the corresponding
event interval on demand.

## Output Layout

```text
data_processed_1khz/
  slip_binary_w20ms/
    summary.json
    manifest_sequences.csv
    manifest_windows.csv
    verification_report.json
    baseline_report.json
    sequences/
      train/{sequence_id}.h5
      val/{sequence_id}.h5
      test/{sequence_id}.h5

  marker_displacement_w20ms/
    summary.json
    manifest_sequences.csv
    manifest_windows.csv
    verification_report.json
    baseline_report.json
    sequences/
      train/{sequence_id}.h5
      val/{sequence_id}.h5
      test/{sequence_id}.h5
```

Each sequence HDF5 has:

```text
events/t, events/x, events/y, events/p
windows/t_start, windows/t_end, windows/t_label
windows/frame_index, windows/event_count, windows/sample_id
label/slip                                      # slip dataset
label/marker_ref
label/marker_cur
label/marker_disp_abs
label/marker_disp_inc
label/valid_mask                               # marker dataset
```

The file attribute `format` is `spiketac_sequence_1khz_v1`.

## Build Commands

Slip binary:

```bash
python scripts/build_1khz_sequence_dataset.py \
  --task slip_binary \
  --frames data_intermediate/tacbench_t2_frames \
  --events data_intermediate_1khz/tacbench_t2_events_v2e \
  --output data_processed_1khz/slip_binary_w20ms \
  --window_ms 20 \
  --stride_ms 1 \
  --bins 20
```

Marker displacement:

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

For Touch-and-Go, `--raw-video-root` avoids writing hundreds of thousands of
intermediate PNG frames. If v2e events are already present, pass `--events`
instead and omit `--regenerate-events`.

## Verification And Baselines

```bash
python scripts/verify_dataset.py \
  --input data_processed_1khz/slip_binary_w20ms \
  --task slip_binary

python scripts/verify_dataset.py \
  --input data_processed_1khz/marker_displacement_w20ms \
  --task marker_displacement
```

Example CNN baselines dynamically voxelize each 20 ms event window:

```bash
python scripts/train_baseline.py \
  --input data_processed_1khz/slip_binary_w20ms \
  --task slip_binary \
  --epochs 1 \
  --max-train-samples 20000 \
  --max-eval-samples 5000

python scripts/train_baseline.py \
  --input data_processed_1khz/marker_displacement_w20ms \
  --task marker_displacement \
  --epochs 1 \
  --max-train-samples 20000 \
  --max-eval-samples 5000
```
