# Explore mechanisms in a flat well

The [paired well study](../examples/flat_well/study.yaml) defines the whole
experiment in one YAML file. It lists the wells and schedule under
`protocol`, readouts under `observation`, and sweep values under
`condition.parameters`. Use `environment` for extracellular fields,
`numerics` for time steps, `plates` for cell positions and initial state,
and `pathways` for named groups of intracellular mechanisms. The coefficients
in the paired study are synthetic.

Use the [paired study](../examples/flat_well/study.yaml) for a single
protocol, or select a study set below. The shared CLI accepts YAML files.
The [input reference](settings-reference.md) covers individual mechanisms.

| File | What varies |
| --- | --- |
| [Drug pilot](../examples/flat_well/profiles/pilot/experiment.yaml#gemcitabine), [second compound](../examples/flat_well/profiles/pilot/experiment.yaml#palbociclib), [damage](../examples/flat_well/profiles/pilot/experiment.yaml#damage) | Single studies with fixed 64-cell plates |
| [AU565 gemcitabine dose series](../examples/flat_well/profiles/pilot/experiment.yaml#au565-gemcitabine-series) | Eight published dose levels and three replicate seeds at either 64 or 25,000 starting cells |
| [Renewal](../examples/flat_well/profiles/renewal/experiment.yaml#paired), [generations](../examples/flat_well/profiles/renewal/experiment.yaml#generation) | Protein and precursor supply |
| [Controls](../examples/flat_well/study.yaml#controls) | Drug transport, activation, replication and death |
| [Baseline](../examples/flat_well/study.yaml#baseline-experiment) | Vehicle handling, density, depth and seeds |
| [Attachment](../examples/flat_well/study.yaml#plate-controls), [spreading](../examples/flat_well/study.yaml#spreading-controls), [liquid](../examples/flat_well/study.yaml#liquid-controls) | Surface state, medium exchange and wash losses |
| [Neighborhood](../examples/flat_well/study.yaml#neighborhood) | Uptake, mesh, density, depth and cell positions |
| [G1 reentry](../examples/flat_well/study.yaml#reentry_study), [rechallenge](../examples/flat_well/study.yaml#rechallenge) | Timing and duration of exposure |
| [Spindle licensing](../examples/flat_well/study.yaml#spindle_licensing) | Attachment, chromosome errors and cytokinesis |

Edit the experiment YAML when setting up a study. The study runner resolves
each well and seed to a native model YAML with `domain` and
`cell_definitions` at its root. Pass that model directly to the executable
to reproduce the case. Native regression models and recipes live in
[`tests/fixtures/wells`](../tests/fixtures/wells).

## Define the environment and pathways

`environment.substrates` lists the fields in solver order, with their
concentration units, starting concentrations, diffusivities in µm²/min and
decay rates in 1/min. The optional `options`, `buffer_model`, `matrix` and
`vascular_supply` blocks use the [native field settings](settings-reference.md).
An arm can replace the environment in full. A profile can patch individual
fields through its own `environment` section and the usual `replaces` paths.

```yaml
numerics: {diffusion_step_min: 1, mechanics_step_min: 1, phenotype_step_min: 1}
pathways:
  epithelial:
    precursor-turnover:
      reactions:
        - name: precursor_conversion
          law: first_order
          driver: precursor
          rate: {parameter: conversion_rate, units: 1/min}
          reactants: {precursor: 1}
          products: {product: 1}
```

An arm may override individual time steps. In `pathways`, the first key
selects the cell type and the second names the pathway. Each group accepts
intracellular chemistry settings such as species, reactions and transport.
Declaring a group activates it for that cell type. Groups share the cell’s
intracellular pools and must agree on ownership of each setting. Declare
referenced parameters such as `conversion_rate` under `condition.parameters`.
The paired study groups seven existing reactions under
`pathways.epithelial.mitochondrial-apoptosis`.

For a file with named records, top-level `environment`, `numerics` and
`pathways` supply defaults for the studies in that file. A record can
replace any of these sections.

## Resolve the AU565 dose series

```sh
PYTHONPATH=python python -m physicell validate \
  examples/flat_well/profiles/pilot/experiment.yaml#au565-gemcitabine-series --arm pilot
```

Choose an arm in the same experiment file. Each seed is shared by its
vehicle and treated wells. The seeds measure simulation variability.
The observed biological replicates are separate experimental units.

| Arm | Wells | Use |
| --- | --- | --- |
| `pilot` or `pilot-trio` | 64 cells, all 24 cases or three doses in replicate 1 | Check input wiring and output. |
| `opening` or `template-load` | 25,000 cells, 0, 5 and 10 nM with three seeds for 12 h | Test the first divisions with the original or increased DNA template. |
| `diagnostic` or `full` | 25,000 cells, three or eight doses with three seeds for 96 h | Run the original model through the 48 h refresh. |
| `vehicle-fit` | 25,000 cells, three doses with three seeds | Evaluate a joint fit to two untreated replicates. |
| `expanded` | 25,000 cells, three doses with three seeds | Test the additional signaling, synthesis, drug metabolism and replication hypotheses together. |

For the larger wells, `protocol.positions.distribution: asynchronous`
samples a synthetic starting plate in a 0.8 mL disk. Change `g1_min` and
`s_min` to vary the mixture of starting ages. Only the starting state
uses these two times. Licensing and fork progression govern later cycles.
The same generator is available as `physicell.AsynchronousPlate`.

The simulator captures the native treatment frame before withdrawal.
For the first image, `observation.exchange_sides: {'0': post_exchange}`
uses the wash census to remove discarded cells, projects the retained
nuclei again, and reads the committed bath. The first usable image sets
the denominator. A same-time cell insertion requires positions that the
pre-exchange frame lacks. The observer rejects that combination. Raw
material and population summaries keep the native frame timing.
Field bounds, reporter calibration and kinetic inputs are provisional.
[Published methods and data](https://www.nature.com/articles/s41467-023-39122-z)

The [AU565 reproduction plan](au565-gemcitabine-execution-plan.md) defines
the published readouts, comparison tolerances, and stages for closing
the gap between the experiment and the simulator.

## Run a parameter grid without Python scripts

Start with the [entry experiment](../examples/flat_well/study.yaml#entry).
It defines the schedule and parameter grid inline. It reuses the cell and
compound sections of the paired well study from the same YAML file. The example uses four synthetic cells and
invented observations.

Select an experiment or profile inside `records` with `path.yaml#name`.
The manifest records the fingerprint of the whole YAML file. The paired
study and the pilot and renewal files each provide a default experiment
when you pass the filename alone.

| File | What to edit |
| --- | --- |
| [study.yaml#entry](../examples/flat_well/study.yaml#entry) | Model inputs, plating, schedule, readouts and the grid under `condition.parameters` |
| [observations.csv](../examples/flat_well/entry/observations.csv) | Measurements keyed by well, field, minutes since dosing and metric |

Use the installed `physicell` command, or set `PYTHONPATH=python` and run
`python -m physicell` from the checkout. Give each run and score a fresh output directory.

```sh
physicell validate 'examples/flat_well/study.yaml#entry'
physicell explore 'examples/flat_well/study.yaml#entry'
physicell run 'examples/flat_well/study.yaml#entry' build/entry-run --diagnostic \
  --executable ./project_gpu --backend cuda --capacity 64 --revision "$(git rev-parse HEAD)"
physicell calibrate build/entry-run examples/flat_well/entry/observations.csv build/entry-score --metric drug_nM
```

`validate` checks the resolved models in Python. `explore` prints one JSON
record per variant. Three influx values and two activation values give six
variants. Each uses the same vehicle, exposure and reserved well. `run`
validates all 18 inputs with the executable before simulation. It never reads
the observation CSV. Use `--diagnostic` for synthetic inputs.

`calibrate` checks the saved results and ranks the simulated variants in
`ranking.csv`. It averages predictions over seeds, then computes the root
mean squared error in the selected metric's units. Each eligible observation
has equal weight. A blank observed value, a quality flag other than blank or
`ok`, or a reserved well excludes that row from ranking. These rows remain in
`comparison.csv`. Missing predictions for eligible observations stop ranking.

To compare against another observation table, rerun only `calibrate` with a
fresh score directory. To try additional parameter values, edit the grid and
run a new simulation. The commands also accept a study file such as
`examples/flat_well/study.yaml` wherever a study directory is used.

## Reuse a protocol across named arms

A study set refers to one base study. Use it when arms change the schedule,
plating, profiles or readouts. Use a [matched comparison](biological-systems/workflows.md)
when the same wells, plates, seeds and volumes must match across interventions.

```yaml
study: study.yaml
common:
  observation: {interval_min: 5}
arms:
  reference: {}
  closed:
    parameters: {influx: [0, um/min], efflux: [0, um/min]}
  empty:
    protocol: {plated_cells: 0, positions: null}
```

The study path is relative to the set. Inside an arm, paths use the base
study directory. Each arm starts from the base plus `common`. Protocol and
observation fields replace whole values, including lists. Use `append_readouts`
and `remove_readouts` for individual columns. `profiles` appends ordinary
profile files or inline records. Within a profile, an explicit `replaces`
path with a null field removes that field. The [controls](../examples/flat_well/study.yaml#controls)
show both fork routes and a compound change.

Use `validate`, `explore` or `run` on the set file. Repeat `--arm` to select a
subset. A run validates every selected input before executing the first well.
Each arm has its own output directory. `comparison.json` indexes the saved runs.
Use `StudySet.from_yaml(path).studies()` from `physicell.experiments` to
inspect the same pairs of names and studies in Python.

## Distinguish drug entry from activation

Two changes can leave a cell with no active drug. To tell them apart,
measure how much unconverted drug remains inside the cells. Run these controls
with a built CUDA executable and a new output directory.

```sh
export PYTHONPATH=python
python -m physicell run examples/flat_well/study.yaml#controls build/entry-check --capacity 64 --diagnostic \
  --executable ./project_gpu --backend cuda --revision "$(git rev-parse HEAD)" \
  --arm closed --arm no_activation --arm full
python -m physicell read build/entry-check/comparison.json --time-min 120 \
  --quantity membrane_drug --quantity chemical_pool_dFdCTP
```

Read the `exposure` rows in the JSON output. These columns
sum intracellular amounts over the well at minute 120, before washout.

| Case | Parent drug in `membrane_drug_fmol` | Active metabolite in `chemical_pool_dFdCTP_fmol` |
| --- | --- | --- |
| `closed` | Zero | Zero |
| `no_activation` | Present | Zero |
| `full` | Present | Present |

Check the matching `vehicle` rows for zero drug in both columns. Use
`material.csv` for the time course and `bath.csv` for the whole-well balance.
In `cell_readouts.csv`, `intracellular_drug` is a concentration in mM
and `chemical_pool_dFdCTP` is an amount in fmol. To recover parent drug
in fmol for a single cell, include `total_volume` in the readouts and
multiply its concentration by the cell volume in µm³ and divide by 1000.

To vary one rate, change `condition.parameters.influx.values` in the
[study](../examples/flat_well/study.yaml) from `[20]` to `[0, 10, 20]` in
µm/min. Each value produces a separate vehicle and exposure. The
`compound` section connects that input to `kin`.
Use the resolved `model.yaml` to check the applied rates for each variant.

## Run a matched pair

From the repository root with a built CLI, choose an unused output directory.

```sh
export PYTHONPATH=python
EX=examples/flat_well
python -m physicell run "$EX/study.yaml" build/pulse \
  --executable ./project_gpu --backend cuda --capacity 64 \
  --revision "$(git rev-parse HEAD)" --diagnostic --checkpoint-interval 100
```

List optional settings fragments under `additional_profiles` in study YAML,
or load them in the same order using `WellStudy.with_profile(path)`. Each
fragment can add settings or explicitly replace settings with `replaces`.
The manifest retains its source hash and parameter evidence.

For the Python API use `WellStudy.from_yaml(path)` in
[physicell.study](../python/physicell/study.py). Iterating `study.resolve()`
returns every condition, volume, parameter combination and seed. Each has a
normal `Model` that can run through the CLI or bindings. The batch driver
validates all resolved YAML with the same executable before starting any well.

## Validate an experiment file

```sh
physicell validate examples/flat_well/study.yaml --all-records
physicell validate 'examples/flat_well/study.yaml#neighborhood' --arm mixed-density-1-fixed-enabled --executable ./project_gpu
```

The first command checks every named record, every plate, and all resolved
model inputs in the file. Standalone profile fragments receive schema checks.
The second command narrows the check to one arm and adds native model
validation during host setup. Add `--executable` to the whole-file command
to check every resolved case against the engine. The runner performs this
native check before starting a simulation.

The example YAMLs link to the [experiment schema](../python/physicell/schemas/experiment-v1.schema.json)
or the [native model schema](../python/physicell/schemas/model-v1.schema.json) for editor checks.
The experiment schema includes protocols, partial arm overrides, observations,
and [mechanism profiles](../python/physicell/schemas/profile-v1.schema.json).
Profiles can use parameter references and `null` overrides. Each resolved
model must supply the sections required by the native executable.

The [plate schema](../python/physicell/schemas/plates-v1.schema.json) is
shared by experiments and native models. The validator checks input shape
while C++ setup resolves model references and checks numerical constraints.
If you edit the plate schema or native settings keys, run
`python scripts/generate_config_fields.py` to refresh the field tables.

Use descriptive YAML anchor names for values shared by multiple records.

## Specify the cells at plating

Use named cell records for a starting plate. An experiment can define shared
plates at the top level and select one by name in a protocol or replicate.
A single-use plate can put `defaults` and `cells` directly under
`protocol.positions`. The cell type is the only plate default. Omitted state
fields use the cell definition. An explicit zero applies an override.

```yaml
plates:
  starting-plate:
    defaults: {cell_type: epithelial}
    cells:
      - {position_um: [20, 20, 0], phase_index: 0}
      - {position_um: [80, 80, 0], phase_index: 1, pools_fmol: {dCTP: 0.08}}
protocol:
  plated_cells: 2
  positions: {plate: starting-plate}
```

Use the same plate format for timed additions. An arm can clear the base
schedule with `protocol.cell_insertions: []`.

```yaml
protocol:
  cell_insertions:
    - {time_min: 60, positions: {plate: second-batch}}
```

An external CSV path relative to the study is also accepted. The first four
columns must be `x,y,z,type`. For empirical founder sampling,
`protocol.founders.table_csv` embeds the donor table using the same columns
as the external `table` option.

## Interpret the readouts

Declare phase codes in live-cycle index order. The example groups S, G2
and M in a reporter proxy, with G1 and rest sharing one bin. A measured
nuclear and cytoplasmic reporter can replace that proxy via `reporter`
with `nuclear` and `ring` scalar column names, a `calibration` containing
`ratio`, `nuclear_background`, `ring_background`, and nonoverlapping
`ranges` by bin. Use half-open ranges. A zero denominator or missing
channel leaves the reading unclassified. A phase proxy can use a measured
`phase_lag_min`. A reporter-positive dead cell must still be visible after
`death_lag_min`. Raw readings and event times stay separate.

[Microscopy functions](../python/physicell/microscopy.py) accept raw image
masks, calibrated pixels, registered marker coordinates and timed reporter
tracks. A projected spherical nucleus is an explicit optical approximation.
The density observation counts the foreground union within a complete disk,
subtracts the focal area and excludes borders. Contacts use sphere
intersection and pressure comes from mechanics. For sister comparisons
set `sisters` to `{window_min: 180, birth_bin_min: 60, density_bin: 0.025,
age_min: 1440}` with an appropriate density window and frames. A complete
maternal interval and different founder families are required for matched
comparisons. Keep unresolved foci distinct from DNA breaks.

## Optional comparison with measurements

The [scorer](../python/physicell/study_scoring.py) takes a completed
directory, a separate CSV and a new output path. Its columns are `well`,
`field`, `minutes_since_dosing`, `metric`, `observed`, and optional
`quality`. Use `well` for whole-well fields. Blank measurements, missing
frames and flags are preserved. The scorer verifies the frozen fingerprints,
keeps every parameter combination and reports the envelope, seed variation
and biological replicate variation separately. No outcome changes model
settings. A measured tolerance band and a prospective holdout must be
specified before any claim of predictive agreement.

## Regulatory history

The [G1 schedule](../examples/flat_well/study.yaml#reentry_study)
lists the starting and replacement concentrations in nM. Use the same physical
exchange times for all five arms. Hold the p16 production switch off. The
burst run adds the [two-state promoter](../examples/flat_well/profiles/pilot/experiment.yaml#ccnd1-promoter).
Here CCND1 transcription and ATP recharge are explicitly external sources.
Use the [finite reporter in `records.gene_expression`](../tests/fixtures/wells/experiment.yaml) for an
NTP and ATP balance across a division.

```sh
export PYTHONPATH=python
EX=examples/flat_well
run_set() {
  python -m physicell run "$@" --diagnostic --capacity 2048 \
    --executable ./project_gpu --backend "$BACKEND" --revision "$(git rev-parse HEAD)"
}
run_set "$EX/study.yaml#reentry_study" "$OUT/continuous"
run_set "$EX/study.yaml#reentry_study" "$OUT/burst" --profile "$EX/profiles/pilot/experiment.yaml#ccnd1-promoter" \
  --readout promoter_on_CCND1_mRNA --readout transcript_molecules_CCND1_mRNA \
  --readout transcription_active_time_CCND1_mRNA_min
run_set "$EX/study.yaml#rechallenge" "$OUT/interruptions" --arm chromatin-240 --arm chromatin-1680
run_set "$EX/study.yaml#spindle_licensing" "$OUT/licensed"
```

Read each arm's `lifetimes.csv` and `cell_readouts.csv` for the native
transitions and requested pool amounts. The paired rechallenge arms
also report the declared follow-up in `withdrawal.csv`.

## Summarize a well without retaining each cell measurement

Set `observation.summary` to request distributions from each saved frame. Omit it to keep the previous output set. The following settings assume a threshold-based reporter, declared G1 and S phases, a total volume column and an oxygen field.

```yaml
summary:
  columns: [total_volume]
  substrates: [oxygen]
  phases: [G1, S]
  thresholds: [0.8]
```

Use the same settings from Python with `dataclasses.replace`.

```python
from dataclasses import replace
from physicell.study import SummaryPlan

summary = SummaryPlan(columns=("total_volume",), substrates=("oxygen",),
                      phases=("G1", "S"), thresholds=(0.8,))
study = replace(study, observation=replace(study.observation, summary=summary))
```

Each well directory contains the selected tables. Their clock starts at plating. Cells are live and respect the exclusion list. Native summary rows cover saved frames even when the acquisition schedule omits an observation. Use `predictions.csv` for the requested image schedule.

| File | Meaning |
| --- | --- |
| `native_phases.csv` | Counts by native phase in the well and each field. For a threshold reporter, valid signals are split below and at or above the primary cutoff and each additional cutoff. Each cutoff repeats the native denominator. The cutoffs operate on the same signals. |
| `population.csv` | Distributions of scalar columns over all live cells and each selected phase. `positive` counts values strictly above zero. Empty groups have zero members and blank means and quantiles. Use `lifetimes.csv` for actual DNA synthesis onset and S exit. |
| `exposure.csv` | Volume-weighted bulk, floor and surface concentrations, plus distributions at live cell centers. `n` counts cells with a valid sampling location. Units come from the field. The concentration at a center can differ from the integrated membrane flux. |

The summary stores scalar statistics per frame. Enabling a reporter still writes raw channels. Per-cell readouts, event traces and permanent native snapshots each have their own storage cost.
