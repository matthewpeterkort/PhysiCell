# Flat-well drug-response assay

For a new study, start with the [three-file parameter grid](../../docs/well-study.md#run-a-parameter-grid-without-python-scripts).
The scripts here cover specialized diagnostics, data import and analysis.
Edit the [assay presets](profiles/components/assays.yaml) for `run.py` or the
[named interventions](profiles/components/controls.yaml) for `study_controls.py`.

See [the composition and comparison commands](../../docs/biological-systems/workflows.md) to assemble a model, preview changes and read matched results.

To explore a mechanism, start with [drug entry and activation](../../docs/well-study.md#distinguish-drug-entry-from-activation).
Change the inward permeability or block phosphorylation. Inspect the parent
drug and the active metabolite separately in the same well.

Run a planar culture at several doses and compare live-cell counts with zero-dose
vehicle wells. The included model is a numerical example with synthetic response
parameters. For an experimental comparison, supply the actual cell-line model,
starting positions or count, compound response rules, and sampling schedule.

```sh
python examples/flat_well/run.py output/flat-well
```

Use `--executable ./project_gpu` to run an existing standalone engine on a machine
where it can execute. Validate the base YAML from the repository root with
`./project_gpu --validate examples/flat_well/model.yaml`. The runner saves an ordinary engine
`model.yaml` in each well directory for replay with the standalone CLI.

## Compare molecular checkpoints

Run a matched pair of synthetic wells with the [checkpoint model](checkpoint.yaml).

```sh
python examples/flat_well/run.py output/checkpoint --checkpoint --executable ./project_gpu
```

Both wells receive a growth signal at 60 minutes. One also receives a
60-minute pulse of a damaging agent. The runner samples every 10 minutes
through minute 900. Each `dose-*/seed-17/cell_readouts.csv` gives the
cell ID, type, death flag and selected molecular values. Check the exact
time of entry into phase 1 in `cell_fate.csv`. Use `lineage.csv` to split
the history of the ID retained across division. A resting cell stays
in G1 and has `quiescent=1`.

The example separates two routes that influence the same decision.

- A pulse creates an expected number of lesions. Damage slows p53
  turnover. p53 induces p21, which binds active cyclin E–CDK2.
  Repair can lower p53 and release the inhibition over time.
- Mitogen promotes cyclin D production and suppresses p27 synthesis.
  Relative pressure inhibits cyclin D production. Cyclin D activity
  promotes Rb phosphorylation, freeing E2F to induce cyclin E. Cyclin E
  binds CDK2. Active CDK2 reinforces E2F release, while p27 can bind
  and inhibit the complex.

The free active complex controls entry into S. The concentrations of
free p21 and CDK2-bound p21 are different measurements. For total p21
in this network, sum `chemical_pool_p21` and `chemical_pool_p21_CDK2`.
Convert amounts to mM with `1000 * amount_fmol / total_volume`.
Select any scalar snapshot quantities with `FlatWellAssay(cell_readouts=...)`.
The runner writes one row per cell per sample, including dead cells
that have yet to be removed. An empty selection skips this file.

### Change a study without rebuilding

This example disables one production reaction while retaining all other
coefficients. The reference network is unchanged.

```python
from dataclasses import replace
from pathlib import Path
from physicell import Model

model = Model.from_yaml("examples/flat_well/checkpoint.yaml", input_root=Path.cwd())
cell = model.get_cell_type("cancer")
base = cell.phenotype.intracellular_chemistry
variant = base.with_reaction_rates({"p21_synthesis": 0})
cell.configure(intracellular_chemistry=variant)
Path("without-p21-induction.yaml").write_text(model.to_yaml())

# A separate control varies repair alone.
slow_repair = replace(base.dna_damage, repair_per_min=base.dna_damage.repair_per_min / 4)
cell.configure(intracellular_chemistry=replace(base, dna_damage=slow_repair))
Path("slower-repair.yaml").write_text(model.to_yaml())
```

Use the [settings reference](../../docs/settings-reference.md#binding-and-regulation)
to replace the reactions, species names, field inputs and threshold
measurements for another study. Each model can use a different set of
reactions per cell type. The initial example uses one cell, uniform
extracellular signals, deterministic lesion partition, effective protein
production and turnover, and a concentration threshold for commitment.
It does not resolve individual DNA lesions, receptor binding, transcriptional
bursts, or the nutrient cost of producing each protein. The nucleotide,
CDK2, Rb and E2F balances can be checked independently.

The mechanism draws on [Heldt et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5877942/),
[Arora et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5533606/) and
[Fan and Meyer](https://pmc.ncbi.nlm.nih.gov/articles/PMC8924979/).
Reaction rates, lesion yields and thresholds here are synthetic. No
published AU565 response was used to select them. For validation, measure
each pathway in the chosen line and reserve independent controls and
perturbations to check the prediction.

## Define an assay

```python
from pathlib import Path

from physicell import Model
from physicell.assay import FlatWellAssay

model = Model.from_yaml("examples/flat_well/model.yaml", input_root=Path.cwd())
assay = FlatWellAssay(
    model=model,
    drug="demo_compound",
    concentrations=(0, 0.25, 1, 4),
    dose_times=(30,),
    seeds=(17, 25, 108),
    sample_interval=30,
)
counts = assay.run("output/flat-well")
```

- Set `domain.use_2D` and define well bounds, the initial population, cell-cycle
  and death parameters, and any nutrient fields in the base model. The assay
  maker uses the same inputs in every well. It varies the dose and random seed.
- Declare the drug as a substrate with concentration units and zero initial
  concentration. Author its effects with the existing
  [cell rules](../../docs/settings-reference.md#cell-behavior-rules), or another mechanism
  in the supplied model that responds to the drug. Dose and washout events
  replace the drug concentration uniformly. Drug uptake or decay between doses
  follows the base model. The zero-dose wells represent the vehicle reference
  at zero active compound. Any shared vehicle effect belongs in the base model.
- Set duration, dose and optional `washout_times` on the diffusion step grid.
  Set the sampling interval to divide the duration. A sample at an intervention
  time represents the state just before the new exposure takes effect.

## Compare with measurements

- `counts.csv` reports live cells, dead cells still present, and live count
  divided by the zero-dose well's live count at the same seed and time. A zero
  vehicle count produces a blank ratio. Dead cells already removed do not
  contribute to the dead count. The `gr` column reports growth-rate inhibition
  relative to the matched vehicle well. It uses counts at the first dose as
  the baseline. It is blank when that time was not sampled, either baseline
  was zero, the vehicle did not grow, or the ratio exceeds floating-point
  range. Growth arrest gives 0 and complete
  loss of live cells gives −1 when the vehicle grew.
- `summary.csv` reports replicate means and sample standard deviations. Counts
  are per simulated well. Simulated seeds capture stochastic model variation;
  biological and technical replicates in an experiment have their own sources
  of variation.
- `assay.json` records the dose and time units, schedules and seeds. Compare raw
  counts or normalize lab measurements using the same reference and time origin.
  Well-wide luminescence or confluence needs a corresponding measurement model.

One published comparison target is the OHSU and UCLA breast-cancer study by
Gross et al. Its AU565 single-drug measurements include cell counts over time
and cell-cycle information. The numerical example above uses its own compound
and parameters. The paper links the individual datasets and the authors'
population model. [Study and data availability](https://pmc.ncbi.nlm.nih.gov/articles/PMC10257663/)

### Import measured AU565 observations

Save `concentrations.csv` and both `Gemcitabine*.csv` tables for each of
replicates 1, 2, and 3 from the
[authors' AU565 data directory](https://github.com/meyer-lab/DrugResponseModel.jl/tree/377638d2adde53065f995255a8636bd17b1a6cf4/data/AU565_round1).
Point the importer at the directory containing those seven files.

```sh
python examples/flat_well/au565_observations.py /path/to/AU565_round1 au565-observed.csv
```

The output retains the eight concentrations in nM, three replicates, and
the actual sample times in minutes since dosing. It reports the published
relative population, S/G2 fraction, and derived relative G1 and S/G2
populations. It preserves missing values and time gaps without applying
the authors' fitting-time smoothing. The source tables contain relative
population measurements. Compare them with simulated observations using
the same normalization, initial conditions, and sampling.

### Reproduce the AU565 checks

Use the pinned [study data](https://github.com/meyer-lab/DrugResponseModel.jl/tree/377638d2adde53065f995255a8636bd17b1a6cf4/data)
and a built CLI. The commands below run from the PhysiCell root. On ARC
run them inside a [Slurm compute allocation](../../docs/arc.md).
Set `DATA` to the authors' `data` directory and choose a fresh `OUT` path.

```sh
export PYTHONPATH=python
EX=examples/flat_well
OUT=build/au565
python "$EX/au565_delivery.py" "$DATA/AU565_round1" "$OUT/delivery" --executable ./project_gpu
python "$EX/au565_phase_comparison.py" "$DATA/AU565_round1" "$DATA/CCDurations.xlsx" \
  "$OUT/vehicle" --clock erlang --executable ./project_gpu
python "$EX/au565_field_controls.py" "$DATA/AU565_round2and3_model_subset_level2.csv" \
  "$DATA/CCDurations.xlsx" "$OUT/fields" --executable ./project_gpu
```

- `delivery.csv` checks each medium change in a cell-free well. The two
  labels distinguish fresh material from material that should have left.
- `population_comparison.csv` compares live counts and reporter fractions.
  The script checks the event history against snapshots and saves the
  starting assumptions in `inputs.json`. Use `--clock fixed`, `--clock
  stochastic`, `--clock erlang --phase-age zero`, or `--timestep-minutes 15`
  with the Erlang clock to repeat the timing checks. Use `--seed 29` and
  `--seed 53` to repeat the seed-17 controls with different random draws.
- The default `--drug Gemcitabine` selects the corresponding vehicle.
  Repeat with `Doxorubicin`, `Lapatinib`, `Paclitaxel` and `Palbociclib`.
  The observation importer accepts the same arm names. For a conditional
  timing check, add `--phase-only-dose` in nM. The workbook provides
  gemcitabine 5 and 10, lapatinib 25 and 50, and paclitaxel 2 and 3.
  Those runs use treated phase durations as inputs. They cannot test
  whether a drug produces the measured delay.
- `fields.csv` groups descendants by exact founder ID and checks later
  vehicle fields using each field's own initial count and phase fraction.
  It assumes no cell exchange between fields.

For the lineage check, point `THMM` to a trusted local checkout of the
[published tracking code](https://github.com/meyer-lab/tHMM/tree/5efb3ea1d8c00733d34ff8bb80ca71772495c3e0).
The exporter imports that checkout's spreadsheet reader, which needs pandas
and openpyxl. Run the comparison against the gemcitabine vehicle above.

```sh
python "$EX/au565_lineage_intervals.py" "$THMM" "$OUT/intervals.csv"
python "$EX/au565_lineage_comparison.py" "$DATA/AU565_round1" "$OUT/intervals.csv" \
  "$OUT/vehicle" "$OUT/lineages" --dose-nm 0
```

`events.csv` keeps observed division, death and censoring counts by plate.
`exits.csv` separates cells already in a phase at dosing from cells observed
entering it. `daughters_48h.csv` compares division, death and continued
G1 or S/G2 occupancy at the same daughter age. `sisters.csv` compares sister pairs with other families born
in the same window and generation. Combine rates across plates by weighting
each by its number of eligible pairs. See the
[results and unresolved mechanisms](../../docs/au565-gemcitabine.md#what-the-paper-check-established).

## Compare sister outcomes

Use the released interval file and a saved run with `first_daughters.csv`,
`lifetimes.csv`, and `channels.csv`. Select the same dose in both sources.
Pass the absolute treatment time when the run has no study manifest.

```sh
python "$EX/au565_sister_analysis.py" "build/renewal/recheck-intervals.csv" \
  "build/renewal/multigeneration-results/committed/R1-T6" "$OUT/sisters-10nM" \
  --dose-nm 10 --treatment-minutes 1440 --variant committed --replicate R1 \
  --well R1-T6 --simulation-seed 17
```

The command writes pair outcomes, denominators by generation, timing
differences, matched unrelated comparisons, family-label shuffles, and
founder-family bootstrap intervals. The reporter threshold defaults to 1.

For a test of the spatial model, the
[HMS LINCS seeding-density dataset](https://lincs.hms.harvard.edu/hafner-natmethods-2016/)
reports cell counts and growth-rate inhibition across starting densities. Use
one cell line and compound, establish a reference at one density, and compare
predictions at held-out densities with a model using only population growth.
Final live counts alone cannot distinguish crowding from nutrient depletion.
A comparison of those mechanisms needs measurements that distinguish them,
such as nutrient measurements or independent variation in medium volume.

## Mechanistic dose and washout

[`mechanistic.yaml`](mechanistic.yaml) is a synthetic one-cell check for the
same dose and washout workflow. The input declares a reversible membrane
transport law, drug activation and clearance, inhibition of nucleotide
production, and competition between the natural nucleotide and an analog
during replication. The cell's stress gates its S-phase exit and can drive
apoptosis when a stress-to-death coefficient is supplied. All reaction and
replication coefficients in this file are synthetic.

Run from the repository root.

```sh
./project_gpu examples/flat_well/mechanistic.yaml \
  --run-dir build/mechanistic-flat-well --snapshot-format compact --capacity 8
```

The cell snapshots show the membrane concentration, chemical amounts,
reaction rates and extents, DNA-bound amounts, and checkpoint status at
each sample time. The fate log records the committed phase transition.
`Snapshot.well_material_fmol()` reports the bath and resident amounts,
reaction turnover, and the cumulative removed amounts recorded by the
simulator.

For dose sweeps, `FlatWellAssay` can also write `observations.csv` for
configurable fields of view and reporter phase bins. For the separated
flow cytometry cycle, the OHSU-style bins use phase code 4 for G1 and 10
and 12 for S/G2. The assay preserves an `unmapped` bin, and its visibility
counts use exact cell IDs. Enable `record_material` for `material.csv`
and `record_lineage` to request committed division, death-onset, phase
change, and removal events from the simulator.

The matched vehicle and treated wells use the same synthetic model.

```sh
PYTHONPATH=python python examples/flat_well/run.py build/mechanistic-sweep \
  --mechanistic --executable ./project_gpu
```

## Populated protocol, profiles and independent comparisons

See the [study guide](../../docs/well-study.md) for the input contracts,
reductions and numerical assumptions. Run these examples from the repository
root. Each command uses a fresh output path.

```sh
export PYTHONPATH=python
EX=examples/flat_well
REV=$(git rev-parse HEAD)
python -m physicell.study "$EX/study.yaml" build/well-pair --diagnostic \
  --executable ./project_gpu --backend cuda --revision "$REV" --capacity 64
python "$EX/study_controls.py" build/well-controls \
  --executable ./project_gpu --backend cuda --revision "$REV"
python "$EX/fork_pulse.py" build/fiber-pulse \
  --executable ./project_gpu --backend cuda --revision "$REV"
python "$EX/density_study.py" build/well-spacing \
  --executable ./project_gpu --backend cuda --revision "$REV"
```

The controls include a zero bath, zero transport, uptake alone, efflux
alone, blocked activation, both target branches, independent kinase routes,
a second compound, clock and mesh changes. The density example varies
repulsion independently of initial spacing. The pulse assay labels the
initially active population and measures restart separately from new origins.

To generate a [Gross study](https://pmc.ncbi.nlm.nih.gov/articles/PMC10257663/)
use the [AU565 trial table](https://github.com/meyer-lab/DrugResponseModel.jl/tree/377638d2adde53065f995255a8636bd17b1a6cf4/data/AU565_round1)
or the [HCC1143 release](https://www.synapse.org/Synapse:syn51239126).
For HCC1143, place the HC00701, HC00901 and HC01301 metadata workbooks
and corresponding level-2 CSVs in one input directory. Model generation
only needs the workbooks. The released tables give 30-minute timestamps,
while the methods say two hours. Use `--methods-cadence` to restrict the
comparison to the two-hour subset.

```sh
python "$EX/gross_study.py" "$DATA/AU565_round1" build/gross.yaml
python "$EX/gross_study.py" "$DATA/AU565_round1" build/palbociclib.yaml --drug Palbociclib
python "$EX/gross_study.py" "$HCC" build/hcc1143.yaml --line HCC1143
python "$EX/gross_study.py" "$DATA/AU565_round1" build/au565-run --well R1-T7 \
  --run-diagnostic --executable ./project_gpu --backend cuda --revision "$REV"
python "$EX/score_gross.py" build/au565-run "$DATA/AU565_round1" build/au565-score
```

The selected exposure includes its matched vehicle at both candidate fill
volumes. Each well starts with 25,000 cells by default. Pass
`--plating-cells cells.csv` to supply a
[population at plating](../../docs/well-study.md#specify-the-cells-at-plating).
Allow substantial
space for compact snapshots. The diagnostic transfer uses synthetic cell
profiles. Review `coverage.json` for missing measurements. The study's
initial image is immediately after treatment. PhysiCell samples before
the exchange at that instant, which preserves resident cell counts and
avoids mistaking old medium for newly delivered drug.

For independent observation checks, use the extracted
[Fan data](https://zenodo.org/records/4960626) with SciPy,
[Upadhya A008](https://zenodo.org/records/19927106) with h5py and
[Ferrick source workbook](https://www.nature.com/articles/s42003-026-09590-2)
with the standard library. These studies use different lines and reporter
conventions. Their values remain outside the study's kinetic inputs.

```sh
python "$EX/checkpoint_references.py" fan "$FAN/sample_data/Data" build/fan-reference
python "$EX/checkpoint_references.py" upadhya "$A008" build/kinase-reference
python "$EX/checkpoint_references.py" ferrick "$FERRICK_XLSX" build/mitogen-reference
```

## Neighborhood controls

`neighborhood.yaml` supplies a labeled synthetic mitogen pulse, uptake rate,
diffusion coefficient, density and depth ranges. `neighborhood.py` repeats the
four existing `study_cells.csv` states evenly to make 64 synthetic rows, then
replays the same starting rows with a one-voxel mixed field or a resolved field,
then crosses density, depth, within-phase position assignment and uptake on or
off. The default 64-cell matrix has 32 matched runs. Four image fields cover
the well. The position control rotates coordinates among cells with the same
starting phase while preserving each phase's positions and starting values.

```sh
export PYTHONPATH=python:examples/flat_well
python examples/flat_well/neighborhood.py build/neighborhood-64 \
  --executable ./project_gpu --backend cuda --revision "$REV"
```

Each run saves whole-well and four-field counts in `predictions.csv`, native
per-cell local mitogen in `local_fields.csv` (converted to mM), projected
coverage and contacts in `density.csv`, and uptake plus downstream mediator,
licensing and fate readouts in `cell_readouts.csv` and `lifetimes.csv`. The
zero-uptake control sets `metabolism.uptake` to an empty list; compare its
uniform local field trace with the enabled uptake condition.

Select a single 25,000-cell geometry when checking scale-up. The input
templates are repeated to create a synthetic plate, and mesh spacing remains
50 µm in the resolved case.

```sh
python examples/flat_well/neighborhood.py build/neighborhood-25k \
  --executable ./project_gpu --backend cuda --revision "$REV" --cells 25000 \
  --capacity 65000 --layout resolved --density-factor 1 --depth-um 100 \
  --position-assignment fixed --uptake enabled
```

These examples test configured behavior. Their rates and starting rows are
synthetic and do not estimate AU565 neighborhood effects.

## Compare starting abundance and inheritance

The [variation guide](../../docs/biological-variation.md) uses the
[frozen plate](variation_plate.csv) to cross founder distributions with
division rules. The [results](../../docs/variation-results.md) report DNA
synthesis, HDHB observations, and paired outcomes separately.

## Reproduce the integrated well test

[The culture recipe](profiles/components/culture.yaml) freezes a plate once for a vehicle and a treated well. The pilot uses 64 synthetic founders. It scales floor area and liquid volume by 64/25,000 so nominal density and depth match the reference design. It preserves the 24 h pretreatment, replacement 48 h after dosing, 96 h exposure, four synthetic fields and 30 min output cadence. Pressure, attachment, reporter and kinetic assumptions are experimental inputs. This exercise tests software behavior.

With a built CLI, run from the repository root. The two-dose table below is a synthetic input. It does not require study outcomes or a download.

```sh
export PYTHONPATH=python
WORK=$(mktemp -d)
printf 'Gemcitabine,0,10\n' > "$WORK/concentrations.csv"
python examples/flat_well/culture_study.py "$WORK" "$WORK/frozen" \
  --size pilot --replicate 1 --well R1-T2 --drug Gemcitabine \
  --program response --condition medium

python -m physicell.study "$WORK/frozen/study.yaml" "$WORK/pair" \
  --executable ./project_gpu --backend cuda --revision "$(git rev-parse HEAD)" \
  --capacity 4096 --diagnostic --checkpoint-interval 4320 --temporary-snapshots "$WORK"
```

Use the appropriate backend name for the installed executable. Drop `--temporary-snapshots` to retain every native frame. To replay only the exposed well from its standalone YAML, keep the CSV next to it and run from that directory.

```sh
ENGINE="$PWD/project_gpu"
(cd "$WORK/frozen" && "$ENGINE" R1-T2.yaml --run-dir "$WORK/replay" \
  --capacity 4096 --snapshots on --snapshot-format compact)
```

For the [original assignment table](https://github.com/meyer-lab/DrugResponseModel.jl/blob/377638d2adde53065f995255a8636bd17b1a6cf4/data/AU565_round1/concentrations.csv), point the builder at the directory containing the table. There 10 nM gemcitabine is `R1-T6`. Use a new output directory for each preparation. The program adds the matching vehicle automatically. The three seed pairs represent numerical repeats. The study's measured initial distributions, optical calibration and treatment-specific rates remain unknown.

- `--condition medium` uses transferred glucose diffusivity, estimated oxygen diffusivity and free delivery. `medium_bound` enables a deliberately strong binding and adsorption challenge. `pilot` reproduces the original slow-transport challenge.
- `--condition pulse` replaces the second dose with fresh drug-free medium. `fine_depth`, `fine_floor` and `fine_time` change one numerical resolution. The frozen plate must be valid on each requested floor grid.
- Use `--program transfer` with each compound for a common cell background. Choose `--program alternate` to change the p27 coupling independently. Supply a Palbociclib dose row for a separate test. The response program has gemcitabine-specific components.
- `--size reference` prepares 25,000 cells. The [full reference pair](../../docs/well-progress.md#full-reference-pair) completed 120 simulated hours per arm. Verify scratch space and capacity before using that setting for long runs.

The [summary tables](../../docs/well-study.md#summarize-a-well-without-retaining-each-cell-measurement) distinguish exposure, live cell state and optical classification. Check `bath.csv`, `exchanges.csv`, `wash_census.csv` and `reconciliation.csv` in each well before interpreting counts. Use `first_daughters.csv` and `lifetimes.csv` to separate native fates, wash loss and DNA synthesis. The field-restricted cohorts in `observed_first_daughters.csv` can be much smaller. See the [integration record](../../docs/well-progress.md#w12--integrated-release-checks).
