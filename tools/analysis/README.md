# Snapshot analysis tools

## Matched-ID drift speed (`drift_speed.py`)

Compare cell-center positions between PhysiCell snapshots. Cells are matched by
exact ID, independent of row order. The drift vector is the mean displacement of
the matched cells divided by elapsed time. Drift speed is its magnitude. The
coherence ratio compares the magnitude of the mean displacement with the mean
of the individual displacement magnitudes.

### CLI usage

Run from the repository root with `numpy` and the Python API available. Set
`PYTHONPATH=src/python` if you have not installed `physicell`.

```bash
python tools/analysis/drift_speed.py run_directory/
python tools/analysis/drift_speed.py initial.json output00000002.json final.json --cell-type Tumor
python tools/analysis/drift_speed.py run_directory/ --cell-type 2 -o drift.json
```

Pass snapshot manifests or run directories. The optional type filter accepts
a name or integer ID and must match at both endpoints. Output is JSON on stdout
unless you set `--output`. Invalid input exits nonzero.

### Matching and validation

- Frames are sorted by simulation time. At duplicate times, the first frame
  is retained and the others are listed in `skipped_frames`. Pair comparisons
  require increasing times.
- Compared frames must have consistent units and mesh metadata. Missing
  required columns, duplicate IDs, invalid times, and ambiguous cell types
  are rejected. Exact-ID sidecars preserve IDs larger than 2^53.
- The matched cohort excludes cells absent from either frame, dead at either
  endpoint, filtered out by type, or missing a finite endpoint position.
  Counts are reported by cause. No matches or fewer than two distinct frames
  yields undefined drift rather than a numerical zero.

### Output

The result includes `schema_version`, `assumptions`, unit and filter metadata,
`frames`, `skipped_frames`, `intervals`, `net_drift`, and `undefined`.
Intervals describe consecutive distinct-time frames. Net drift compares the
first and last retained frames directly. It does not average interval speeds.

Each interval and the net result contain endpoint times, matched and excluded
counts, mean displacement, the drift vector and speed, mean endpoint path
speed, coherence, and any reason the results are undefined. Speeds use
snapshot units. `drift_speed_um_per_min` is provided when both unit aliases
are recognized. Undefined measurements are `null`.

### Limitations

This measures direct 3D endpoint displacement. It does not use saved velocity,
track motion between snapshots, correct periodic wrapping, or estimate
statistical uncertainty. A cell that returns to its start contributes zero
displacement. Review the cohort counts and excluded cells when comparing
conditions.
