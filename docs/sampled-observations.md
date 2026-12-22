# Sampled field observations

`ObservationPlan.mode: sampled_fields` writes field samples alongside the
existing whole-well rows. The mode reads snapshots and event logs after the
native run. It does not alter cell rates, viability, or bath material.
Leaving `mode` unset keeps the existing output layout.

Pass a YAML file with the following observation overrides to
`gross_study.py --observation`. Each window uses finite half-open bounds.

```yaml
observation:
  mode: sampled_fields
  fields:
    - {name: F1, x: [0, 1000], y: [0, 1000]}
    - {name: F2, x: [1000, 2000], y: [0, 1000]}
  sample_times_min: [0, 30, 60]
  baseline_rule: treatment_pre
  field_weights: {F1: 1, F2: 1}
  count_denominator: visible_nuclei
  phase_denominator: classified_nuclei
```

Coordinates use microns and include the low edge, but exclude the high edge.
`sample_times_min` is measured from treatment. The simulation keeps its
regular clock. A requested time appears only when an exact saved frame exists.
An unavailable time has `available=false` and empty measurements instead of
being moved to a neighboring frame. When omitted, all saved frames are
reported. The default `treatment_pre` baseline is the frame immediately before
the treatment exchange. `pre_dose_mean` averages the sampled count before
treatment. To average the first three available images at or after dosing,
use `baseline_rule: first_frames` and `baseline_frames: 3`. This uses the
requested sample times and requires all three usable images. A zero or
incomplete baseline produces an empty relative value.

`exchange_sides` can mark an exact sample as `post_exchange`, for example
`exchange_sides: {0: post_exchange}`. Post-exchange samples must coincide with
a declared replacement. The receipt supplies the immediate bath value as a
derived measurement. Cell counts remain unavailable by default, including
in the pooled row. For a field-only replacement, `carry_exchange_cells: true`
uses the cell observations from the exact exchange frame when a matching
receipt exists. These rows have `cells_carried=true` and `bath_derived=true`.
Leave this off if cells can move or be lost during a wash. Pre-exchange
samples retain the native snapshot and bath values.

The per-field rows report living cells, visible nuclei (including visible
corpses), classified living nuclei, invalid reporter readings, and a count for
each declared phase bin. `count_denominator` selects `live_cells` or
`visible_nuclei` for the raw relative population. `phase_denominator` selects
`live_cells`, `visible_nuclei`, or `classified_nuclei` for phase fractions.
Invalid reporter readings remain in the visible denominator and never enter a
phase count. A `sampled` row combines declared fields using `field_weights`.
The raw relative population and phase fractions are computed from weighted
counts and their matching denominators. Control-normalized scoring remains a
separate operation from this per-well series.

When nuclear and ring channels are available, declare the two scalar snapshot
columns, channel backgrounds, and ratio direction. Use either disjoint
half-open `ranges` for every phase bin or a finite `threshold` and
`threshold_bins: {below: sg2, at_or_above: g1}`. A missing channel, negative
background-corrected intensity, or zero denominator is invalid. Without
channels, the recorded phase bins use true model phase as an explicitly
labeled `phase_proxy`.

`lifetimes.csv` continues to record physical lineage and fate by stable ID and
generation. `observed_lifetimes_<field>.csv` separately records sampled
visibility for the initial eligible field cohort and its observed descendants.
An exit ends observation and is censored. Death onset, first sampled visible
death, and later corpse removal have separate columns. Excluded initial IDs
retain an exclusion reason. A track still visible at the last sampled image
ends as `last_usable_frame`. Missing images do not create exits or deaths.
Reprocessing the same saved snapshots and event logs rebuilds the same
observed cohort.

With daughter follow-up enabled, `observed_first_daughters.csv` tracks
the daughters of the first visible cohort. Birth is the first image
showing a daughter at the observed division. The observed record keeps
the last G1 call before the first S-bin call, both in minutes. The
fixed-age outcome uses the bin at the requested age or an earlier
visible death or division. A field exit, missing endpoint image or
invalid endpoint reading yields `unknown`. An event after exit cannot
change that outcome. The field name distinguishes tracks. Use disjoint
fields for pooled counts.

Gross sampled scoring reads these observed daughters. The whole-well
diagnostic stays in `first_daughters.csv`. Older sampled runs need
reprocessing from their saved frames and event logs to create the observed
file before daughter scoring.

The Gross scorer labels released microscopy targets as `field: sampled` when
the manifest explicitly uses `sampled_fields`. Whole-well targets retain
`field: well`. AU565 four-location aggregation, field positions, optical
calibration, and the choice between a treatment frame and a multi-frame
baseline still require source confirmation before they can be treated as
measured model inputs.
