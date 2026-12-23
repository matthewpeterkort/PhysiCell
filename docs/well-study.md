# Explore mechanisms in a flat well

A [study](../examples/flat_well/study.yaml) combines a physical protocol, a
cell model, a compound, condition-specific inputs and an observation plan.
The examples use synthetic coefficients. You can change the mechanisms
without fitting a study or rebuilding the engine.

For nutrient and protein budgets, run the [protein renewal example](protein-study.md).
The Gross adapter accepts [replicate and medium inputs](gross-inputs.md)
and [sampled microscope fields](sampled-observations.md).
Use the [multigeneration example](multigeneration-assay.md) to compare licensing, energy use, inheritance and recovery across matched wells.

## Run a parameter grid without Python scripts

Start with [studies/entry](../studies/entry/experiment.yaml). Copy the folder
beside it to keep the relative paths to the shared profiles. For a new model
using supported mechanisms, point `cell` and `compound` at your own YAML files.
The example uses four synthetic cells and invented observations.

| File | What to edit |
| --- | --- |
| [experiment.yaml](../studies/entry/experiment.yaml) | Profiles, plating, doses, schedule, seeds, readouts and reserved wells |
| [calibration.yaml](../studies/entry/calibration.yaml) | Candidate `values`, units and evidence for each parameter |
| [observations.csv](../studies/entry/observations.csv) | Measurements keyed by well, field, minutes since dosing and metric |

Use the installed `physicell` command, or set `PYTHONPATH=python` and run
`python -m physicell` from the checkout. Give each run and score a fresh output directory.

```sh
physicell validate studies/entry
physicell explore studies/entry
physicell run studies/entry build/entry-run --diagnostic \
  --executable ./project_gpu --backend cuda --capacity 64 --revision "$(git rev-parse HEAD)"
physicell calibrate build/entry-run studies/entry/observations.csv build/entry-score --metric drug_nM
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

## Distinguish drug entry from activation

Two changes can leave a cell with no active drug. To tell them apart,
measure how much unconverted drug remains inside the cells. Run these controls
with a built CUDA executable and a new output directory.

```sh
export PYTHONPATH=python
python examples/flat_well/study_controls.py build/entry-check \
  --executable ./project_gpu --backend cuda --revision "$(git rev-parse HEAD)" \
  --case closed --case no_activation --case full
```

Read the `exposure` rows in `build/entry-check/controls.csv`. These columns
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

To vary one rate, change `influx.values` under `parameters` in the
[numerical profile](../examples/flat_well/profiles/gemcitabine-numerical.yaml)
from `[20]` to `[0, 10, 20]` in µm/min. Run the matched pair below.
Each value produces a separate vehicle and exposure. The
[compound profile](../examples/flat_well/profiles/gemcitabine.yaml) connects
that input to `kin`. The outward permeability and activation rate stay fixed.
Use the resolved `model.yaml` to check the applied rates for each variant.

## Run a matched pair

From the repository root with a built CLI, choose an unused output directory.

```sh
export PYTHONPATH=python
EX=examples/flat_well
python -m physicell.study "$EX/study.yaml" build/pulse \
  --executable ./project_gpu --backend cuda --capacity 64 \
  --revision "$(git rev-parse HEAD)" --diagnostic --checkpoint-interval 100
```

List optional settings fragments under `additional_profiles` in study YAML,
or load them in the same order using `WellStudy.with_profile(path)`. Each
fragment can add settings or explicitly replace settings with `replaces`.
The manifest retains its source hash and parameter evidence. The Gross
runners accept repeatable `--add-profile` flags.

For the Python API use `WellStudy.from_yaml(path)` in
[physicell.study](../python/physicell/study.py). Iterating `study.resolve()`
returns every condition, volume, parameter combination and seed. Each has a
normal `Model` that can run through the CLI or bindings. The batch driver
validates all resolved YAML with the same executable before starting any well.

## Check vehicle handling and actual delivery

Run the [synthetic baseline](../examples/flat_well/baseline.yaml) through
the production CLI. The output directory must be new.

```sh
PYTHONPATH=python python examples/flat_well/baseline.py build/vehicle-check \
  --executable ./project_gpu --backend cuda --revision "$(git rev-parse HEAD)"
```

The driver runs two cell densities, two fill depths and two seeds. Each
trio uses the same frozen cells and includes an untouched well, a sham and
a half-volume replacement. A finite membrane pool takes up mitogen in all
three. Additional arms check a matched exposure, an empty bath, and a
known death, division and field exit. `cases.json` records the model and
plate fingerprints, the changed operations, hashes of the actual initial
and pre-exchange payloads, and the first differing image. `balances.csv`
keeps sample and commit records separate. The smaller `interventions.csv`
selects the pre-exchange, commit and following update. In a cell-free well,
a relative live count is undefined.

Set `protocol.track_medium: true` for native receipts. Leave `exchanges: []`
for an unhandled vehicle. A sham entry is
`{time_min: 30, fraction: 0.5, action: return}` or
`Exchange(time_min=30, fraction=0.5, action="return")`. It returns the same
aliquot at its source. It accepts no fresh recipe. It cannot be combined
with the composed mixed gas schedule. A vehicle with neither fresh
exchange nor drug still declares a zero dose and a reference time.
After checking each [native receipt](settings-reference.md#assay-medium-schedule)
against the resolved schedule, `exchanges.csv` includes the actual
`committed_fmol`. A later image may include uptake or diffusion. Reduced
sums and optical counts have independent error sources.

## Measure attachment and viable wash losses

The [attachment study](../examples/flat_well/plate_study.py) repeats
the vehicle comparison with a mixed population of measured initial
states from a synthetic CSV. Edit the [plate input](../examples/flat_well/profiles/components/plate-attachment.yaml)
and [wash probabilities](../examples/flat_well/profiles/components/plate-controls.yaml)
separately. The [native two-cell model](../examples/flat_well/attachment.yaml)
runs from the repository root.

```sh
./project_gpu examples/flat_well/attachment.yaml --run-dir build/two-cells --capacity 8
PYTHONPATH=python python examples/flat_well/plate_study.py build/plate-check \
  --executable ./project_gpu --backend cuda --revision "$(git rev-parse HEAD)"
```

Read `summary.csv` for counts and `wash_census.csv` for the breakdown
by viability and plate state. Discarded cargo in `bath.csv` appears in
`washed_fmol` as a subset of `removed_fmol`. The raw
[withdrawal logs](settings-reference.md#plate-attachment-and-wash-loss)
preserve the corresponding cell identities.

## Vary contact area and support stiffness

Run the [spreading pair](../examples/flat_well/spreading.yaml) at fixed
volume. Edit `target_area_um2` from 400 to 120 to remove the initial
physical contact. Replace the contact regulator with a
[force-sensitive reaction](settings-reference.md#spreading-and-surface-mechanics)
to test a mechanical signal at fixed area. The synthetic clock only
tests the order of events. Then repeat the wash experiment with
[observed force](../examples/flat_well/profiles/components/spreading-controls.yaml).
No force response is enabled in that profile.

```sh
./project_gpu examples/flat_well/spreading.yaml --run-dir build/spread --capacity 32
PYTHONPATH=python python examples/flat_well/plate_study.py build/spread-plate \
  --config examples/flat_well/profiles/components/spreading-controls.yaml \
  --executable ./project_gpu --backend cuda --revision "$(git rev-parse HEAD)"
```

Inspect `cell_readouts.csv` per native ID, `lineage.csv` for divisions
and the pre-exchange attachment state in `wash_cells.csv`.

## Verify fluid amounts with cells present

The [empty well](../examples/flat_well/liquid.yaml) samples 0.25 mL
from 1 mL and replaces it a minute later. Then add
[the scheduled transfers](../examples/flat_well/profiles/components/liquid-controls.yaml)
to the spreading and wash comparison. The `fill` and `fill-wash` arms
sample and evaporate before treatment, replace half the remaining medium,
and top up the well afterwards. The fixed-fill arms preserve the same
initial cells, fields and random seeds.

```sh
PYTHONPATH=python python examples/flat_well/plate_study.py build/fill-plate \
  --config examples/flat_well/profiles/components/liquid-controls.yaml \
  --executable ./project_gpu --backend cuda --revision "$(git rev-parse HEAD)"
```

Read the physical volumes and committed amounts in `exchanges.csv`.
`bath.csv` contains the subsequent concentration and inventory residual.
See the [input contract](settings-reference.md#physical-transfers-and-evaporation)
for time ordering and units. The synthetic evaporation schedule does
not predict local humidity or the evaporation of volatile compounds.

## Compare bottom and bulk exposure

The [column experiment](../examples/flat_well/column_study.py) solves
a closed column with an irreversible membrane sink. Its independent
continuum reference expands the uniform initial field into cosine modes
satisfying the Robin sink at the plate and zero flux at the top.
For sink speed k, depth H and diffusivity D, each root satisfies
`λ tan(λ) = k H / D`. Each mode decays as `exp(−D λ² t / H²)`.
Read `surface_mM` as the analytic value at the cell surface and
`analytic_bottom_layer_mM` as the mean over the first layer.
`bottom_mM` is the simulator's first-layer concentration. These three
quantities only coincide in the refinement limit.

```sh
PYTHONPATH=python python examples/flat_well/column_study.py build/column --executable ./project_gpu
PYTHONPATH=python python examples/flat_well/oxygen_study.py build/oxygen \
  --executable ./project_gpu --backend cuda --revision "$(git rev-parse HEAD)"
```

The [integrated experiment](../examples/flat_well/oxygen_study.py)
holds the first two founder records fixed and includes two additional
cells in the denser arms. It crosses 100 and 200 µm fills, mixed and
layered transport, and a closed or supplied surface. Edit
[the design](../examples/flat_well/profiles/components/oxygen-controls.yaml)
and the [renewal metabolism](../examples/flat_well/profiles/components/renewal.yaml)
independently. These controls start with no oxygen before the first
medium exchange. They deliberately amplify the distinction between the
arrival of oxygen at the top and at the plate.

`oxygen.csv` reports concentration, supply, consumption and ATP.
`local_fields.csv` samples the saved field at each selected cell.
`gas_transfer.csv` reports net transfers since the previous image and
the cumulative exchange. The independent uptake sum requires a saved
rate each diffusion step. If a removal or type change erases that
rate before capture, inspect the residual and do not use that sum as
evidence of a closed budget. The [field settings](settings-reference.md#depth-and-gas-transfer)
describe the numerical assumptions.

## Add a field to the renewal assay

[The field comparison](../examples/flat_well/field_capacity.py) runs the
original eight fields, a ninth independent field with no uptake and
the same tracer with uptake and conversion. The profile declares the
[initial concentration, transport and reaction](../examples/flat_well/profiles/components/ninth-field.yaml).
The new solute does not enter the energy or cycle pathways.

```sh
PYTHONPATH=python python examples/flat_well/field_capacity.py build/tracer \
  --executable ./project_gpu --backend cuda --revision "$(git rev-parse HEAD)"
```

Read `bath.csv` for the tracer retained by the well and cells, and
`cell_readouts.csv` for intracellular tracer and retained product.
The paired vehicle and exposure wells exercise the same executable.

## Separate free compound, protein binding and sorption

```sh
PYTHONPATH=python python examples/flat_well/reservoir_study.py runs/reservoir --executable ./project_gpu
PYTHONPATH=python python examples/flat_well/reservoir_study.py runs/renewal-bath --renewal \
  --executable ./project_gpu --backend cuda --revision "$(git rev-parse HEAD)" --capacity 64
```

The [first study](../examples/flat_well/profiles/components/reservoir-controls.yaml) keeps 10 fmol of a synthetic compound across the opening liquid and plate. The preloaded arm starts with some compound already adsorbed. All arms receive a full change into solute-free liquid at minute 4. Read `inventory.csv` before the exchange, the receipt in `native/medium_events.csv` at commit, then the next frame after reactions. Only the cell-free arms isolate release from the plate. With cells, export can also restore free compound after washout.

The second study combines the soluble stocks with the renewal cells and the two original vehicle and treatment arms. It varies the uptake and activation routes and checks binding to ribonucleotide reductase and incorporation into DNA independently. See `bath.csv` for free concentration and total mobile, adsorbed and lost amounts. See `material.csv` for the per-molecule totals and `lifetimes.csv` for the receiver histories. The [mechanism](settings-reference.md#extracellular-chemistry) is motivated by [compound-specific plate adsorption](https://pmc.ncbi.nlm.nih.gov/articles/PMC3378211/) and [separate retention in cells and containers](https://pubmed.ncbi.nlm.nih.gov/16905298/). The carrier and plate coefficients are synthetic in both studies. Neither paper supplies gemcitabine constants for these wells.

## Compare local delivery and well geometry

```sh
PYTHONPATH=python python examples/flat_well/geometry_study.py runs/mixing --executable ./project_gpu
PYTHONPATH=python python examples/flat_well/oxygen_study.py runs/round \
  --config examples/flat_well/profiles/components/disk-controls.yaml \
  --executable ./project_gpu --backend cuda --revision "$(git rev-parse HEAD)"
```

The [mixing design](../examples/flat_well/profiles/components/geometry-controls.yaml) varies location, mesh and transport interval while holding pulse volume, concentration, detector positions and image interval fixed. Read `detectors.csv` within each case. The first saved sample at or above the declared concentration counts as arrival. A blank means there was no observed crossing. The [integrated disk](../examples/flat_well/profiles/components/disk-controls.yaml) adds a finite surface supply, local ATP accounting, a ninth field and a four-minute solvent loss. See [well geometry](settings-reference.md#well-shape-and-local-depth) for the numerical assumptions.

## Separate signaling, energy and contact

Start with the [sender and receiver](../examples/flat_well/communication.yaml) or the [two consumers](../examples/flat_well/resource_control.yaml). Each is a standalone input for the same executable. Every rate, stoichiometry and experimental clock is synthetic. Run from the repository root in a clean output location.

```sh
PYTHONPATH=python python examples/flat_well/communication_study.py runs/cue --executable ./project_gpu
PYTHONPATH=python python examples/flat_well/resource_study.py runs/supply --executable ./project_gpu
```

Each driver writes a comparison, resolved inputs and raw snapshots. A missing native event stream after a successful run denotes no events of that kind. The cue trace also computes projected disk overlaps from saved centers and areas. These are independent of whether the engine needs a contact counter. A blank counter is unobserved. The kinase reads the last mechanics sample. Inspect receptor and kinase separately. Blocking secretion, blocking reception, taking away glucose and contact inhibition can all prevent S entry.

The [transfer design](../examples/flat_well/profiles/components/communication-controls.yaml) withdraws cell-free liquid from a single sender. Pass its actual run directory and model to `ConditionedMedium`, then spend the inventory of one sample with `deliver`. The bank verifies field names, withdrawal, receipt and final amount before admitting the stock. Its lifetime is one experiment in one Python process. Use the same instance for every recipient of that sample. Reconstructing a bank starts a separate experiment. In the recipient the resolved `well_fluid.events` specify the addition in mL and its composition in mM, so the native run can be repeated without a donor process. Transfer of cells, chemical change in storage and selection of a particular depth are outside this uniform sampling control.

```python
from physicell import ConditionedMedium, MediumTransfer, Model

donor = Model.from_yaml("runs/cue/conditioned-donor/model.yaml")
stock = ConditionedMedium(donor, "runs/cue/conditioned-donor/native")
other = Model.from_yaml("examples/flat_well/communication.yaml", input_root=".")
mixed = stock.deliver(other, MediumTransfer(donor_time=8, time=4, volume_ml=5e-7, replace_ml=5e-7))
assert stock.available_ml(8) == 0
```

The [resource controls](../examples/flat_well/profiles/components/resource-controls.yaml) change glucose, buffering, production capacity and numerical resolution separately. The balance table subtracts physical transfers from field change. It compares glucose with lactate, acid and potential ATP, then committed recharge with maintenance, translation and the ATP pool. Growth counts only the designated bulk protein. Bound cyclin is still protein. The migration rule covers the rising acidic branch of a [measured biphasic response](https://pubmed.ncbi.nlm.nih.gov/15946960/). Extrapolation to an alkaline bath is unwarranted. The pressure and contact response is a testable hypothesis motivated by [contact-dependent regulation](https://pmc.ncbi.nlm.nih.gov/articles/PMC2045129/). The bath experiments are motivated by [controlled buffering](https://www.nature.com/articles/s42003-019-0393-7) and [conditioned medium](https://pubmed.ncbi.nlm.nih.gov/7720642/). These systems do not identify AU565 rates.

## Specify the cells at plating

Set `protocol.positions` to a cell CSV and `protocol.plated_cells` to
the number of rows in that file, excluding the header. For the Gross
adapter, pass `--plating-cells cells.csv` and the adapter counts the rows.
The same initial population is used for each well in the comparison.

Start the CSV with `x,y,z,type`. Coordinates are in microns and `z` is
zero for the planar well. The default Gross profile uses type
`epithelial`. Use `phase_index` for the zero-based cell-cycle phase and
`phase_elapsed` for time in that phase in minutes. If cells start partway
through S phase, supply their replication state separately as described
in the [cell CSV reference](settings-reference.md#measured-cell-state).
See the [four-cell numerical example](../examples/flat_well/study_cells.csv)
for the file format.

The CSV represents time zero. In the Gross protocol, dosing occurs 24
hours later. Measurements collected at dosing describe a different
starting time and require a protocol that starts at dosing. Without a plate attachment program, the plating
input describes cells already present in the well.

### Resolve the study profiles

The Gross adapter accepts `--cell-profile profile.yaml` for profiles with
an `epithelial` cell definition compatible with the compound settings.
Use this option to apply the same cell-cycle settings to matched vehicle
and treatment wells. The exported study YAML embeds the supplied profile.
For a direct run, the input manifest records the profile's file fingerprint.

Each profile has its own revision and evidence. Both an inline mapping and a
path relative to the study file are accepted. A named record in two profiles
merges by `name` or `substrate`. A conflicting setting requires the later
profile to name its full path in `replaces`, for example
`/cell_definitions/epithelial/phenotype/cycle/initial_phase`. A replacement
measurement names `parameters/influx` and must use the same units. Original
records remain in `coverage.json`. A value such as
`{parameter: influx, units: um/min}` requires a matching measurement. List
all values to carry uncertainty through the experiment. Missing evidence
takes status `unknown` with no values. It cannot substitute a numerical
coefficient. Synthetic numerical profiles require an explicit diagnostic
run. A complete source record still requires independent validation.

The planar mesh represents a square of the specified area and one mixed
layer of depth `volume_ml × 10¹² / area_um2` in microns. A fixed-volume
exchange replaces the same fraction of every field once. Set `fresh_nM`
to the fresh concentrations, or use `dose` for the assigned concentration
of a particular field. Each well names its matched zero-dose control in the
same biological replicate. A model can include several compounds. Use one
inventory name per tracked compound. Omit a compound from a fresh recipe
only by explicitly setting its incoming concentration to zero.

All exchange times must have a saved pre-exchange image. Material enters
on the step starting at that time. The receipt in the next image checks
how many substrate replacements actually ran, even if the old and new bath
concentrations are identical. Intracellular material remains with the cell.
The volume is checked against the native mesh. Changing fill volume during
a run, a curved wall or vertical stratification would require a different
geometry or delivery model.

| Artifact | Interpretation |
| --- | --- |
| `study.json`, per-case `model.yaml` and `coverage.json` | Frozen protocol, independent sources, input hashes, model, software revision, binary hash, backend, seed, assumptions and missing measurements |
| `exchanges.csv`, `bath.csv`, `material.csv` | Incoming, discarded, retained, dissolved, resident, removed and externally cleared amounts in fmol. Boundary extents enter only at their net stoichiometric weight. Ordinary turnover is excluded from inventory. |
| `native/lineage.csv`, `native/cell_fate.csv` | Insertion, division and removal by stable ID, plus molecular and lifecycle events when present |
| `lifetimes.csv`, `reconciliation.csv`, `crossings.csv` | Separate daughter lifetimes, closed-well live counts and field censoring. A corpse removed later contributes no second death. |
| `predictions.csv`, `runtime.csv`, `complete.json` | Frozen measurements by field, well and seed, native wall time and file fingerprints |

By default all native frames remain available. To reduce shared storage
traffic, pass an existing local directory to `--temporary-snapshots DIR`
or `WellStudy.run(..., temporary_snapshots=path)`. Each well uses a private
temporary directory. Its raw frames disappear after analysis, including
on failure. Replaying a different measurement then requires another run.
The study retains the model, tables, event CSVs, logs and any requested
checkpoint. `runtime.csv` separates native simulation time, CLI time
including that simulation, and analysis including cleanup. Do not add
the native time twice.

An initial cell is left-censored. The age of its existing cell cycle is
independent of the amount of newly synthesized DNA. The reader starts both
daughters at birth, even when one keeps the original ID. It rejects an
unexplained change in ID or viability. The accounting assumes binary
fission and no fusion. Removals of living cells, onset of death and loss of
visibility have different meanings.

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

The [Gross comparison](au565-gemcitabine.md) still needs independent
measurements of the reporter line, transport, target engagement,
replication, and death.

The [scorer](../python/physicell/study_scoring.py) takes a completed
directory, a separate CSV and a new output path. Its columns are `well`,
`field`, `minutes_since_dosing`, `metric`, `observed`, and optional
`quality`. Use `well` for whole-well fields. Blank measurements, missing
frames and flags are preserved. The scorer verifies the frozen fingerprints,
keeps every parameter combination and reports the envelope, seed variation
and biological replicate variation separately. No outcome changes model
settings. A measured tolerance band and a prospective holdout must be
specified before any claim of predictive agreement.

## Physical hypotheses and independent tests

The [cell inputs](../examples/flat_well/profiles/epithelial.yaml) expose
two initiation routes. CDC7 activity changes licensed MCM occupancy and
cyclin E kinase can fire an occupied site. An alternative cyclin A kinase
route competes with APC/C–Cdh1 turnover and EMI1 sequestration. See
[Upadhya et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC13507225/) and
[Cappell et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6649667/).
The count of licensed origins, kinase activation constants and renewed
licensing at division are model inputs or reductions. Compare activity
and the independent onset marker at withdrawal. A single activity cutoff
cannot establish an irreversible molecular switch.

[Gemcitabine](../examples/flat_well/profiles/gemcitabine.yaml) imports
parent, accounts for three ATP-dependent phosphorylation steps, tracks
deamination and clearance, and distinguishes diphosphate sequestration
of RNR from triphosphate competition for incorporation. The RNR adduct
retains one drug moiety as a mass-accounting approximation to
[enzyme inactivation](https://pmc.ncbi.nlm.nih.gov/articles/PMC1964847/).
Test the two arms separately with active RNR, free dCTP, incorporated
analog and labeled fork measurements. Effective activation omits detailed
kinase binding. The base example uses external inputs for ATP regeneration
and protein production. The [renewal option](gross-inputs.md#use-the-protein-renewal-profile)
accounts for nutrient supply and competing ATP costs. For custom overlays,
use the inventory tag `cyclin_D_CDK46` in both free and drug-bound species
in place of the former `D_CDK` tag.
[Palbociclib](../examples/flat_well/profiles/palbociclib.yaml)
sequesters an effective cyclin D kinase pool. Its [target class](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=89a142d5-7e61-48bf-9e77-e2cd124c4792)
does not establish line-specific intracellular binding rates.

The example treats the link from fork stalling to p53 turnover as a
hypothesis. It omits upstream damage-sensor biochemistry. BH3 proteins
compete for anti-apoptotic binding. A reduced BAX pore conducts
cytochrome c between compartments. Loaded Apaf activates a caspase
cascade with a competing XIAP complex. See [BAX and release](https://pubmed.ncbi.nlm.nih.gov/9890985/)
and [apoptosome and XIAP](https://pmc.ncbi.nlm.nih.gov/articles/PMC145489/).
The oligomer sizes, compartment fractions, reaction rates, susceptibility
of structural targets and even the relevant death route require evidence
in the line of interest. The supplied profile only observes cleavage.
The optional last-site event is a testable model of a finite essential
structure. Recovery after that event, nonrenewal of the structure at
division, or execution without it would falsify this reduction.

To exercise the death path in the Gross adapter, pass
`--apoptosis-target-sites N` with an explicit positive site count. This
uses the profile's synthetic cleavage target in every selected well,
including vehicle. The four-site numerical control is an example input.
Read `commitment_min` and `death_min` in `lifetimes.csv` to distinguish
the chemistry event from the later lifecycle transition. Compare an
otherwise identical run in observation mode or with pore assembly
blocked. A synthetic site count cannot identify the lethal target or
predict the AU565 death rate.

The [controls](../examples/flat_well/study_controls.py) vary supply,
transport, activation, target choice, entry pathway, timestep, phenotype
clock, image frequency and mesh. The [pulse assay](../examples/flat_well/fork_pulse.py)
uses the [Jones exposure](https://pmc.ncbi.nlm.nih.gov/articles/PMC4185294/).
Its labeled cohort estimator needs every chemistry substep and assumes
equal susceptibility of coexisting forks. Censor at completion. Compare
the pre-existing cohort and new initiations separately. Actual fiber
labeling, selection and detection require a further mapping before a
quantitative comparison.

The [spacing assay](../examples/flat_well/density_study.py) varies cell
spacing, repulsive strength, active YAP–TEAD and mitogen supply separately.
It tests a candidate transcriptional increase in receptor abundance.
The optional `contact_inhibition` branch uses the count of touching living
neighbors to drive YAP phosphorylation. Compare this with the same spacing
and contact response disabled. Both branches use the same mechanics.
The [Ferrick experiment](https://www.nature.com/articles/s42003-026-09590-2)
provides a perturbation check. Nuclear coverage, reporter intensity and
mechanical pressure have no assumed numerical conversion. A density effect
at matched mitogen with no change in the simulated pathway leaves the
contact-to-signaling link open.

## Sample a plate independently of simulation seeds

Supply a native positions CSV and a `founders` mapping inside `protocol`.
Python accepts the same fields through `FounderPlan.read`. The resolver
materializes the CSV before native execution. The model points to the
resulting file. Preserve it with the resolved YAML when moving a run.
The study manifest includes both file hashes, per-field source rows and totals.

```yaml
founders:
  source: synthetic
  mode: lognormal
  cell_type: epithelial
  seed: 29
  output: plate-bax.csv
  fields:
    pool_fmol.BAX:
      unit: fmol
      mean: 0.0002
      cv: 0.4
      zero_fraction: 0
      evidence: Synthetic plate challenge
```

`mean` is the arithmetic plate mean including zeros. `cv` specifies the
positive lognormal component before the draws are rescaled to fix the
total. The realized spread varies across finite plates. `constant_mean`
uses the same total. Omit `cv` and `zero_fraction` in that mode.
The founder generator accepts an unsigned 64-bit seed. Simulation seeds
must be integers from 0 through 4294967295.

For joint measurements set `source: empirical`, `mode: whole_rows`, a
`table` CSV path and a `condition`. Each sampled cell uses one source row.
Declare units and evidence for every selected field. Keep the position
file's first four columns as `x,y,z,type`. The sampler accepts a single
cell type per file. To sample a concentration, specify `unit: mM` for
the target pool and `compartment_volume_um3_column` for its measured
source volume. The CSV handed to the CLI stores fmol.

Use `within_stratum_shuffle` with `strata: [phase]` to break associations
while preserving marginal amounts in the sampled phase groups. Use
`scheduled_outputs` to map a scheduled source CSV to a new output path.
Each input field has one writer. A nonempty position value, another
distribution or a counted initial state can conflict with sampling.
See the [matched experiment](biological-variation.md) for rerun commands.

### Regulatory history

The [G1 schedule](../examples/flat_well/profiles/components/reentry-controls.yaml)
lists the starting and replacement concentrations in nM. Use the same physical
exchange times for all five arms. Hold the p16 production switch off. The
`--burst` run adds the [two-state promoter](../examples/flat_well/profiles/components/ccnd1-promoter.yaml).
Here CCND1 transcription and ATP recharge are explicitly external sources.
Use the [finite reporter](../examples/flat_well/gene_expression.yaml) for an
NTP and ATP balance across a division.

```sh
export PYTHONPATH=python
for arm in continuous burst
do
  flag=""
  if [ "$arm" = burst ]
  then
    flag="--burst"
  fi
  python3 examples/flat_well/reentry_study.py "$OUT/$arm" $flag \
    --executable ./project_gpu --backend "$BACKEND"
done
for target in chromatin p16
do
  for minute in 240 1680
  do
    python3 examples/flat_well/rechallenge.py "$OUT/$target-$minute" \
      --arm "$target" --time "$minute" --executable ./project_gpu --backend "$BACKEND"
  done
done
```

Read `founders.csv` for native phase and division times with right censoring.
Use the per-well `lifetimes.csv` for daughters and `cell_readouts.csv` for
loaded and free helicase, kinase complexes and incorporation. The
`rechallenge.py` series changes p16 transcription or chromatin reopening.
There the pulse and follow-up definitions in `withdrawal.csv` are
observation choices. A live cell at the endpoint that never divided can
still re-enter later. The controls establish which modeled block is
reversible. They leave senescence classification open.

### Identity after washout and inherited differences

Run `examples/flat_well/commitment.yaml` through the CLI. Remove
`cell_rules` for the transient pulse control or set the first replacement
concentration to zero for the no-cue control. Check `chemical_pool_induced`
alongside `chemical_pool_product`, `chemical_rate_committed.conversion` and
`cell_type`. The examples preserve the named internal pools across
conversion, reset phase elapsed time and split both inventories at
division. Conversion is a reduced, cue-dependent commitment rule. The
example uses ordinary chemistry and has no transferable replication or
translation state between types.

```sh
PYTHONPATH=python python3 examples/flat_well/inheritance_study.py "$OUT/inheritance" \
  --executable ./project_gpu
```

Edit [the controls](../examples/flat_well/profiles/components/inheritance-controls.yaml)
to change the paired shares, correlated expression capacity, plate seed,
simulation seeds and follow-up. The table is synthetic. Use jointly
measured rows with matching units and strata to replace it. Each frozen
plate samples complete rows once. Shuffling permutes within starting
phase, keeping linked phase measurements together. The two regulators
affect protein synthesis and are conserved over a lifetime. Inspect
`pairs.csv` and `lifetimes.csv` in each folder alongside `summary.csv`.
A missing unrelated match or a censored S-entry time stays empty.
`marked` selects cells still in the same lifetime at the follow-up age.
The primary birth count includes all daughters.

### Mitotic fidelity

```sh
PYTHONPATH=python python3 examples/flat_well/spindle_study.py "$OUT/mitosis" \
  --executable ./project_gpu
PYTHONPATH=python python3 examples/flat_well/spindle_licensing.py "$OUT/licensed" \
  --executable ./project_gpu --backend "$BACKEND"
```

The [15-arm case](../examples/flat_well/profiles/components/spindle-controls.yaml)
uses an accelerated flow-cytometry cycle with eight equal DNA groups.
Change the amount of spindle support, the M clock, error correction or
the probability of cleavage failure independently. `summary.csv`
distinguishes the first event of each kind from the count of all events.
Each arm includes exact inputs, lineage and native intermediates.
Compare free and bound nucleotide, cyclin and degradation product, the
protein tracer and lesion count across all live cells and present corpses.

[Removing MCL1 protection during a prolonged mitosis](https://pmc.ncbi.nlm.nih.gov/articles/PMC6120658/)
motivates one death control. Here an effective process releases BAK from
its complex. Dimeric pores, cytochrome c transfer, Apaf loading, caspase
activation and structural cleavage exercise the existing execution model.
The other trigger uses a sister's inherited error count to test a
hypothetical loss of protection after mitosis. [Breast cancer imaging](https://pmc.ncbi.nlm.nih.gov/articles/PMC4176609/)
motivates following later death separately. The mechanism connecting an
error to mitochondrial priming and its rates are unknown here. Observe-only,
release blocked and error-free conditions test different links in that chain.

The [licensed case](../examples/flat_well/profiles/components/mitotic-licensing.yaml)
applies the same controls to the 72-hour mitogen-supplied two-cell well.
Keep `native/cell_fate.csv` for later cycles when a failed cleavage
left a single lineage. See [the input contract](settings-reference.md#spindle-checkpoint-segregation-and-cleavage)
for inherited amounts and replication targets. Do not infer a doubling of
cell number from a doubling in DNA. A binucleate cell here has one tracked
position. Nuclear segmentation into two separate objects requires an
additional observation assumption.

### Focal depth and overlap

Each entry in `observation.fields` accepts optional half-open `z` bounds
in µm and a projection. These two synthetic fields can rescore the same
snapshots. A centroid on the upper edge is outside the field.

```yaml
fields:
  - {name: basal, x: [0, 100], y: [0, 100], z: [0, 10]}
  - name: from_above
    x: [0, 100]
    y: [0, 100]
    projection: {camera: above, pixel_um: 0.25, minimum_visible_fraction: 0.5}
```

`FieldOfView` in `physicell.assay` accepts a
`physicell.microscopy.NuclearProjection`. Call `view.select(frame,
frame.cell_column("position"))` for selected IDs. First filter by
centroid, then rasterize equivalent spherical nuclear projections within
the field. The fraction counts pixels free of strictly nearer nuclei,
with ties at equal height left unresolved. Set `camera: below` to reverse
the direction. `visible_fractions(shape, xyz_um, nuclear_volumes)`
returns each continuous fraction for field-relative XY positions in µm.
A nucleus with no projected pixels is invisible. This opaque-disk test
approximates occlusion. It does not simulate a fluorescent point spread
function or resolve multiple nuclei within one cell. Whole-well lifetime
events stay independent of all fields. Use [height-resolved plate
mechanics](settings-reference.md#height-resolved-plate-mechanics) for
plate-relative centroid positions.

### Crowding, reattachment and physical loss

From the repository root run the same CLI for the [extrusion fixture](../examples/flat_well/extrusion.yaml)
and its control. Set `PYTHONPATH=python` for a source checkout and use
new output directories.

```sh
./project_gpu examples/flat_well/extrusion.yaml --run-dir retained --capacity 32 --snapshots on --snapshot-format compact
```

```python
from dataclasses import replace
from pathlib import Path
from physicell import Model, Snapshot
from physicell.lineage import WellHistory, read_events

folder = Path("retained")
sample = Snapshot(folder / "output00000004.json")
print(sample.cell_column("position"), sample.cell_column("plate_attached"))
events = WellHistory([0, 1, 2], [0, 0, 0], read_events(folder))
print(events.reconcile(4, sample.cell_column("ID"), sample.cell_column("dead")))
model = Model.from_yaml("examples/flat_well/extrusion.yaml", input_root=Path.cwd())
cell = model.get_cell_type("responsive")
plate = cell.phenotype.plate_attachment
cell.configure(plate_attachment=replace(plate, extrusion=replace(plate.extrusion, initiation_per_min=0)))
Path("blocked.yaml").write_text(model.to_yaml())
```

Run the same command on `blocked.yaml` with `--run-dir blocked`. In a
separate copy of the original YAML set `plate_washes[0].remove_suspended`
to 1. Check the minute 4 pre-wash frame, the exact ID and cargo in
`wash_cells.csv` and `wash_cargo.csv`, and the minute 5 census. In a
fourth copy remove attached cells instead. The responsive suspended cell
returns to an empty plate and binds again. The direct Python and YAML
[tests](../tests/python/integration/test_multilayer_run.py) also cover
opposite cameras, inhibition, dose-independent pressure, division,
death during a stroke and replay on either side of the wash.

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
