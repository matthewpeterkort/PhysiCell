# Run a matched variation experiment

Use the [64-cell starting plate](../examples/flat_well/variation_plate.csv) and
[comparison recipe](../examples/flat_well/variation.yaml) to ask whether
differences arise at plating, division, or during a cell's lifetime. The
plate contains synthetic positions and cell-cycle states. The rates, spreads
and shares exercise the software. They are unverified for AU565.

## Prepare and run the comparison

Set `SOURCE` to the [Gross concentration table directory](gross-inputs.md).
Use an empty output path for each run. From the repository root, run the
following on a compute node with a built CLI.

```sh
export PYTHONPATH=python
EX=examples/flat_well
python "$EX/variation.py" "$SOURCE" "$EX/variation_plate.csv" build/bax \
  --challenge bax --seed 17 --backend cuda --executable ./project_gpu
```

Each arm runs paired vehicle and 10 nM wells. Omit `--seed` to use all
`simulation_seeds`. Change `plate_seed` separately to sample another plate.
Use `--temporary-snapshots "$TMPDIR"` with node-local storage to retain the
analysis tables and native logs after the full snapshots expire.

| Input | Intervention |
| --- | --- |
| `--arm constant_mean-equal` | Same starting amount and equal daughter shares |
| `--arm constant_mean-empirical` | Same starting amount and a sampled pair of complementary shares |
| `--arm lognormal-equal` | Variable amounts at plating and equal shares |
| `--arm lognormal-empirical` | Variable amounts and sampled shares |
| Append `-blocked` to a BAX arm | Set the recruitment rate to zero |

Pass multiple `--arm` flags to select a subset. The example's `empirical`
mode samples a table of **synthetic** 55/45 and 60/40 shares. Replace that
table with paired observations when available.

- Use `--challenge capture` to include BCL-2 binding and membrane insertion.
- Use `--challenge transcript` to vary the maternal cyclin D1 transcript.
  Both comparison plates start at 0.001 fmol per cell on average. The
  original committed profile starts with zero transcript.
- Compare `--challenge withdrawn` with `--challenge restored` using the
  same seed and arm. These runs use the p27 profile with
  [switching and inherited capacity](../examples/flat_well/profiles/components/production-variation.yaml).
  They withdraw mitogen at dosing. Only the restored arm replaces it at minute 4320.
- Run the [neighborhood controls](../examples/flat_well/neighborhood.yaml)
  to change local supply, cell density, medium depth or position assignment.
  For 25,000 founders set `--cells 25000 --capacity 65000` and select one
  layout, density, depth, assignment and uptake policy before running the matrix.

## Separate caspase turnover from replication recovery

Use the same variable BAX plate for the four combinations. The commands
below use the source directory and executable introduced above. Each arm
saves both vehicle and 10 nM wells. Choose a fresh output directory.

```sh
for arm in bax caspase_timer dormant recovery
do
  python "$EX/variation.py" "$SOURCE" "$EX/variation_plate.csv" "build/recovery-compare/$arm" \
    --challenge "$arm" --arm lognormal-empirical --seed 17 \
    --backend cuda --executable ./project_gpu --temporary-snapshots "${TMPDIR:-/tmp}"
done
```

- `bax` preserves the existing variable-plate model.
- `caspase_timer` adds [bound caspase-9 release and XIAP-associated caspase-3 inactivation](../examples/flat_well/profiles/components/caspase-turnover.yaml).
  Compare `chemical_pool_active9`, `chemical_pool_released9`,
  `chemical_pool_inactive3` and `cleaved_target_fraction` with death events.
- `dormant` adds [local origin firing](../examples/flat_well/profiles/components/dormant-origins.yaml).
  Compare `fired_dormant_origins`, `restarted_forks`, `analog_blocked_forks`
  and `replication_progress` in the same lifetime.
- `recovery` includes both components. The activation and repair inputs
  stay fixed across all four arms.

To vary drug activation and repair separately, add the optional
[drug recovery enzymes profile](../examples/flat_well/profiles/components/drug-recovery-enzymes.yaml)
after `fork-recovery` in a study. Supply `pool_fmol.active_dCK` and
`pool_fmol.active_MRE11` in the plating CSV for cell-specific initial amounts.
The saturating factors scale the maximum effective first phosphorylation
and excision rates. These are synthetic reduced kinetics. Both active pools
are inherited, with no renewal in this example. The natural nucleotide
competes with the active drug through the existing `analog_weight` and
finite pools. Check `chemical_pool_dFdCTP`, `dna_analog`,
`chemical_pool_excised_gemcitabine` and `analog_blocked_forks`.

```python
from pathlib import Path
from physicell.study import WellStudy

root = Path("examples/flat_well")
study = WellStudy.from_yaml(root / "study.yaml")
for name in ("fork-recovery", "drug-recovery-enzymes", "dormant-origins", "caspase-turnover"):
    study = study.with_profile(root / "profiles/components" / f"{name}.yaml")
vehicle, treated = study.resolve()
```

The [input reference](settings-reference.md#dormant-origins-during-s-phase)
describes the units and conservation rules. See the
[matched results](variation-results.md#recovery-controls) for the limits of this comparison.

## Inspect what changed

Compare `outcomes.csv` and `generations.csv` before interpreting fractions.
The set of mothers that divide before the birth cutoff can change between arms.
Each well directory includes native lifetimes and the preselected daughter cohort.
`first_differences.csv` gives the earliest common frame where the stored
values differ. It covers all observed divisions. The recorded difference can
be as small as one floating-point increment. A blank entry means no difference
was observed during the shared follow-up. The common frame columns expose
missing observations. Use `transitions.csv` to bracket division and first copying.

For BAX, inspect `inventory.csv`. It sums monomer equivalents across chemical
forms and removed cells using the model's inventory tags. The residual is
relative to the initial amount in fmol. This check assumes a closed inventory
with no later additions or external losses.

The native `synthesis_min` records DNA incorporation. An HDHB crossing
is an observation of reporter localization. A positive first frame gives
an upper bound on the crossing time. Re-score stored channel means without
rerunning the biology.

```sh
CASE=build/bax/lognormal-empirical/variant-000/R1-T6/seed-17
python "$EX/rescore_hdhb.py" "$CASE" --output build/hdhb.csv \
  --threshold 0.8 --sample-interval-min 60
python "$EX/au565_sister_analysis.py" "$INTERVALS" "$CASE" build/sisters \
  --dose-nm 10 --treatment-minutes 1440 --variant lognormal-empirical \
  --replicate R1 --well R1-T6 --simulation-seed 17
```

Set `INTERVALS` to the [exported lineage intervals](../examples/flat_well/README.md).
The sister analysis separates division, death and survival without division.
It reports censored records, within-field comparisons, shuffled labels and
uncertainty from resampling founder families within plates. The interval
archive cannot identify the cause of every loss to follow-up. Re-segmenting
an image requires the underlying pixels or masks.
