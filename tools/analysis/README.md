# Snapshot analysis tools

## Matched-ID drift speed (`drift_speed.py`)

`drift_speed.py` performs a read-only, matched-cell drift measurement between
PhysiCell snapshot manifests. It compares endpoints only; it does not use the
saved `velocity` column or inspect trajectories between frames.

### Metric definition

For a set of matched cells with starting positions $p_0$ and ending positions
$p_1$ in consecutive or endpoint frames separated by $\Delta t$:

- Per-cell displacement: $\Delta p_i = p_{1,i} - p_{0,i}$.
- Mean displacement: $\bar{\Delta p} = \frac{1}{N}\sum_i \Delta p_i$, an
  unweighted mean of cell-center displacements.
- Drift speed: $\lVert\bar{\Delta p}\rVert / \Delta t$, the magnitude of the
  mean displacement divided by the elapsed time.
- Drift vector: $\bar{\Delta p} / \Delta t$.
- Mean path speed: $\frac{1}{N}\sum_i \lVert\Delta p_i\rVert / \Delta t$.
- Coherence ratio: $\lVert\bar{\Delta p}\rVert / \frac{1}{N}\sum_i \lVert\Delta p_i\rVert$
  (undefined when mean path length is zero).

The tool reports each interval between consecutive distinct-time frames and a
`net_drift` result computed directly from the first and last distinct-time
frames. Net drift is not an average of interval speeds.

### Units

Results use the snapshot's native `space_units / time_units` (for example
`micron/min` or `um/s`). An additional `drift_speed_um_per_min` field converts
recognized space and time unit aliases to micrometers per minute; it is `null`
when either unit is unrecognized. Unrecognized units are still analyzed in
their native units.

### Geometry

Positions are treated as 3D world Cartesian cell-center coordinates. Displacement
is the direct endpoint difference in three dimensions, with no projection onto
an axis or plane and no boundary wrapping or periodic-image correction. Frames
must have matching space units, time units, and mesh geometry/metadata.

### Measurement procedure

1. Accept snapshot manifest paths or run directories. Directories are expanded
   in order to `initial.json`, sorted `outputN.json` frames, and `final.json`.
2. Sort frames by `simulation_time`. If multiple frames share the same
   `simulation_time`, keep the first and record the rest in `skipped_frames`.
3. Require strictly increasing times for pair comparisons and compute
   consecutive intervals plus the overall first-to-last net drift window.
4. Match cells by exact ID across frames, preserving IDs above 2^53 when exact
   ID sidecar files are present. Duplicate IDs within a frame are rejected as
   making drift undefined.
5. Resolve an optional cell-type filter once, by type name or integer ID, and
   record it in `cell_type_filter`.
6. Select the matched cohort and compute displacement, drift, and coherence
   statistics for each interval and for net drift.

### Exclusions

A cell ID present in both frames is excluded from the matched cohort if any of
the following applies, in the order counted by the tool:

- `dead`: the cell is marked dead (non-zero `dead` value) in either frame.
- `cell_type`: a cell-type filter is active and the cell's finite type ID does
  not match it in both frames.
- `non_finite_position`: either endpoint position has a non-finite component.

IDs present in only one frame are counted separately as `absent` (split into
`absent_in_start_frame` and `absent_in_end_frame`). `excluded.total` is the sum
of absent, dead, cell-type, and non-finite-position counts. If no cells remain
matched, drift fields are `null` and `undefined` explains why; zero drift is not
substituted. When a cell-type filter is requested, the `cell_type` column is
required in every retained and compared frame; duplicate-time frames skipped
before validation are not checked for it.

### CLI usage

Run from the repository root with the Python API on `PYTHONPATH` (for example
`PYTHONPATH=src/python`), or with an installed `physicell` package. The tool
requires importable `numpy` and `physicell`. Typical invocations:

```bash
python tools/analysis/drift_speed.py run_directory/
python tools/analysis/drift_speed.py initial.json output00000002.json final.json --cell-type Tumor
python tools/analysis/drift_speed.py run_directory/ --cell-type 2 -o drift.json
```

The positional arguments are snapshot manifests or run directories.
`--cell-type` accepts a cell type name or integer ID. Output is JSON on stdout
unless `-o/--output` is given. On success the CLI exits with status 0; invalid
input or other handled failures call `argparse`'s `parser.error` and exit
nonzero without writing JSON.

### Output

The CLI and `analyze_snapshots` return one JSON object with these root fields:

- `schema_version`: output schema version (currently `1`).
- `assumptions`: object repeating the metric definition, cohort selection,
  displacement convention, unused `velocity` column, weighting, interval and
  net-drift rules, and unit behavior.
- `space_units`, `time_units`, `drift_speed_units`: native snapshot units and
  the combined `space/time` label for speeds.
- `unit_conversion`: note stating whether `um/min` conversion used recognized
  aliases or is unavailable for unrecognized units.
- `cell_type_filter`: `null` without a filter, otherwise `{"id", "name"}`.
- `frames`: retained distinct-time frames in sorted order, each with `path`,
  `time`, and `cell_count`.
- `skipped_frames`: duplicate-time frames omitted after sorting, each with
  `path`, `time`, and `reason`.
- `intervals`: consecutive distinct-time comparisons (see below). Empty when
  fewer than two frames remain.
- `net_drift`: direct first-to-last distinct-time comparison with the interval
  fields below; not an average of interval speeds. With fewer than two frames it
  still includes all interval fields, including `matched_count_detail` and
  `mean_displacement_units`: `time_start` and `time_end` are the single frame's
  time, `dt` is `0.0`, counts and `excluded` entries are zero, metric fields are
  `null`, and `undefined` is `"fewer than two distinct-time frames"`.
- `undefined`: root reason when fewer than two distinct-time frames remain or
  net drift has no matched cells; otherwise `null`.

Each interval record includes `time_start`, `time_end`, `dt`, `time_units`,
`space_units`, `drift_speed_units`, `cell_type_id`, `matched_count`,
`matched_count_detail`, `present_both_count`, `excluded`, `mean_displacement`,
`mean_displacement_units`, `drift_vector`, `drift_speed`,
`mean_displacement_magnitude`, `mean_path_speed`, `coherence_ratio`,
`drift_speed_um_per_min`, and `undefined`. `matched_count_detail` and
`mean_displacement_units` are present in every interval record, including empty
intervals. The `excluded` object contains `absent`, `absent_in_start_frame`,
`absent_in_end_frame`, `dead`, `cell_type`, `non_finite_position`, and `total`.
When `matched_count` is zero, the drift and displacement fields are `null` and
`undefined` is `"no matched cells"`; `null` is not replaced with zero.

### Errors and edge cases

- Duplicate cell IDs within a frame are rejected. Missing `ID`, `position`, or
  `dead` columns, malformed column shapes, and non-finite `dead` or
  `simulation_time` values are also rejected.
- A `--cell-type` filter requires the `cell_type` column in every retained and
  compared frame; duplicate-time skipped frames are not validated. Unknown type
  names or IDs, a numeric name/ID ambiguity, and a type ID mapped to conflicting
  names across frames are rejected.
- Compared frames must share `space_units`, `time_units`, and mesh
  geometry/metadata; mismatches are rejected.
- Pair comparisons require strictly increasing times. `analyze_snapshots` sorts
  frames by `simulation_time`, keeps the first frame for each time, records the
  rest in `skipped_frames`, and computes net drift from the first and last
  retained frames.
- Fewer than two distinct-time frames yields an empty `intervals` list and
  undefined `net_drift`/root `undefined`. No matched cohort yields `null` drift
  fields plus an `undefined` reason. Empty inputs, nonexistent paths, and
  directories without `initial.json`/`outputN.json`/`final.json` manifests are
  rejected.
- Positions are not required to be finite for frame loading: cells with a
  non-finite endpoint position are excluded and counted under
  `non_finite_position`.
- When `cells.exact_ids` sidecar files are present, the tool matches by exact ID
  and preserves identifiers above 2^53; matching is by exact ID value, not row
  order.
- Unit alias tables live in `drift_speed.py` (`SPACE_TO_UM`, `TIME_TO_MIN`).
  Keep this README in sync if the alias lists change.

### Limitations

- Uses endpoints only and ignores saved velocity and intermediate motion, so
  cells that move and return appear as zero displacement over the window.
- Cell matching relies on unique, stable exact IDs; reused IDs or duplicate IDs
  invalidate matched-ID drift.
- No periodic wrapping, projection, or image-based motion correction is
  applied; direct Cartesian displacement is assumed to be meaningful.
- Drift is an unweighted population statistic and is sensitive to excluding or
  including subsets of cells, especially dead, absent, or type-mismatched cells.
- Short intervals and small matched cohorts can be noisy; the tool reports
  counts and exclusions but does not estimate uncertainty or statistical
  significance.
- Output is JSON only; there is no CSV output option.
- Unit conversion is limited to the listed aliases in `drift_speed.py`;
  unrecognized units receive no `um/min` conversion. Matching also depends on
  manifest metadata, mesh identity, and exact-ID sidecars being consistent
  across frames.
