# Flat-well drug-response assay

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
