# Configurable flat-well cancer assays

The goal is to run the same flat-well experiment in the lab and in PhysiCell.
Give both the same starting conditions and interventions. Use independently
measured transport, reaction, and cell-cycle parameters to predict the effects
of an exposure schedule the model has not seen. Compare trajectories of drug
exposure, replication, division, and death at the times and locations sampled
in the lab. The OHSU AU565 gemcitabine study is the first reference
configuration for a simulator intended to run many experiments.

**Current result.** The [vehicle control overgrows](#what-the-paper-check-established)
in all five drug arms. The treated response remains open.
The [study runner](well-study.md) now separates protocol integration, cell
and compound inputs, fate mechanisms and scoring. Its numerical coefficients
are unverified in AU565. The [implementation plan](well-drug-response-plan.md)
lists the independent observations that would constrain them.

The [flat-well example](../examples/flat_well/README.md) exercises
intracellular kinetics, replication, and assay reporting with synthetic
coefficients. The native fixed-volume fixture verifies delivery, partial
replacement, washout, and checkpoint replay. The AU565 population comparison
below uses measured cell-cycle durations and observed phase counts.
[Native schedule regression](../tests/python/integration/test_metabolism_run.py)

## Reusable model inputs

Use the same engine and input schema for every assay. Keep the experimental
protocol independent of the biological parameters so a model can be reused
with a different dose schedule, well, or starting population. Keep observation
definitions independent of both so the same simulation can be compared with
different measured endpoints.

| Input | Model author supplies | What the simulator owns |
| --- | --- | --- |
| **Physical setup and protocol** | Domain and cell boundaries, medium volumes and composition, initial population, interventions, their target compartments, times, and amounts. A well can have multiple compounds and interventions can add, remove, replace, or sample medium. | Advance the clock, apply timed operations once, and account for material moved into or out of each compartment. |
| **Cell-type profiles** | Starting size and state, basal cycle and death parameters, adhesion and motility, enabled mechanisms, and independently sourced coefficients. Profiles can be reused across experiments and selected per population. | Allocate enabled cell state, apply the declared behavior, and maintain state through division, relocation, and removal. |
| **Species, transport, and reactions** | Named extracellular and intracellular species, initial amounts or concentrations, membrane couplings, reaction stoichiometry, rate laws selected from supported forms, and their coefficients and units. | Resolve species names at setup, enforce units and resource budgets, and integrate transport and reactions on both backends. |
| **Replication and cell-fate couplings** | Which cycle phases enable replication, which pools supply or compete for incorporation, how stress affects progression and recovery, and what conditions lead to loss of viability. | Update replication and checkpoint state, apply cell transitions, and expose the resulting quantities and events. |
| **Observations and comparisons** | Fields of view, sampling cadence, recorded channels or event definitions, phase groupings, controls, replicates, and the mapping from model outputs to measured quantities. | Capture state and events by stable ID. Python applies sampling and analysis definitions and writes comparison tables. |

Provide equivalent inputs through Python and direct YAML. Resolve names and
validate units, stoichiometry, and mechanism compatibility at setup, then pack
typed parameters for kernels. Keep assay names, compound names, cell-line names,
measured constants, and protocol schedules in versioned model inputs. Reuse
existing typed mechanisms where they express the needed behavior, and add a
named mechanism type when a distinct reaction, transport law, or state
transition needs support.

The current flat-well runner demonstrates one compound and matched vehicle
wells. The proposed protocol must also express more than one compound, with
independent schedules and shared medium events. A change to dose, timing, cell
profile, species, or reaction coefficients must be possible through input
changes alone when the necessary mechanisms already exist.

## Reference experiment

Gross et al. seeded 25,000 AU565 cells per well in Falcon 353047 24-well plates.
They exchanged the growth medium and began treatment 24 hours after seeding.
The AU565 single-drug arm received fresh medium and drug at 48 hours after
treatment began, with fresh medium in the controls as well. They imaged every
30 minutes through 96 hours after dosing, with four fields per well and three
biological replicates. Figure 2 shows vehicle and gemcitabine conditions at
2.5, 5, 10, 30, and 100 nM. Confirm per-well treatment and measurement metadata
against the released data before constructing the simulation input.
[Paper and methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC10257663/) ·
[AU565 single-drug data](https://www.synapse.org/Synapse:syn51239569) ·
[Microscopy dataset](https://idr.openmicroscopy.org/study/idr0119/)

Use two explicit clocks in analysis. In the simulation, seeding is time zero,
dosing is at 1,440 min, refresh is at 4,320 min, and follow-up ends at 7,200 min.
In the comparison tables, elapsed exposure starts at dosing. Record whether a
sample at an intervention time represents the state before or after the operation
and align that choice with the experimental observation. The current runner
reports the state before the scheduled concentration change at that time.

| Input to match | Information needed |
| --- | --- |
| Plate and fluid | Well footprint, working liquid volume and depth, volumes added and removed, medium formulation, vehicle concentration, and oxygen or other boundary conditions when those are part of the hypothesis. Preserve the documented medium switch at dosing. |
| Cells | AU565 reporter line and provenance, seeded count, viable count at dosing, cell positions or spatial distribution, size distribution, and baseline cell-cycle timing and phase mix. Record passage and culture conditions when available. |
| Exposure | Per-well dose, exposure start, refresh fraction and concentration, any residual after fluid removal, and sample timestamps. Record nominal dose and measured bath concentration separately. |
| Observations | Field-of-view coordinates, size, scale, and per-well grouping. Recover raw counts, phase calls and tracking events where available, including exclusion criteria and missing observations. |

The [authors' tables](https://github.com/meyer-lab/DrugResponseModel.jl/tree/377638d2adde53065f995255a8636bd17b1a6cf4/data/AU565_round1)
provide the eight concentrations including vehicle, relative population and
S/G2 fraction for three replicates. The
[observation importer](../examples/flat_well/au565_observations.py) preserves
their timestamps and missing values. Working volumes, precise imaging
coordinates, replicate-level initial states, and intracellular drug and
nucleotide measurements under the same AU565 conditions remain unverified.
Record each resolved input with units, provenance, and uncertainty. Mark
measurements, values inferred from the data, and assumptions explicitly in the
assay inputs.

## What the paper check established

**The vehicle control still fails.** The native engine follows the specified
phase clocks and medium changes. The measured population and reporter
trajectories remain unexplained. None of the simulations below fits rates,
drug coefficients, cutoffs or initial ages to those trajectories.

The [published analysis](https://github.com/meyer-lab/DrugResponseModel.jl/blob/377638d2adde53065f995255a8636bd17b1a6cf4/src/importData.jl)
reads `*_pop.csv` as counts relative to the first image and the other CSV
as percent S/G2. The examples retain the raw times, gaps and individual
replicates, without the smoothing the authors used for fitting. The
[release metadata](https://www.synapse.org/Synapse:syn51317502) and paper
specify nM. Some lineage labels say µM. We use the paper's nM values. The
concentration table omits palbociclib. The authors' importer uses the
lapatinib series for that arm, consistent with the AU00602 plate map.

### Which part of the experiment ran

- **Delivery.** Empty, uniformly mixed wells receive two separately labeled
  fills. At refresh, the first must disappear and the second must replace it.
  Tracking their sum alone would miss a skipped exchange. The eight
  gemcitabine doses passed at both ends of [Corning's recommended 0.8–1.0 mL range](https://ecatalog.corning.com/life-sciences/b2b/CA/en/Cell-Culture/Cell-Culture-Vessels/Multiwell-Plates/Falcon%C2%AE-Plates/p/353047).
  The 3,856 checks cover every half hour from plating to the end of exposure.
  For example, 30 nM in 0.8 mL gives 24,000 fmol in each fresh fill.
  The study's actual volume and concentration at the cells remain unknown.
- **Vehicle.** The population run starts at the first image after dosing.
  It uses the initial reporter mix and the means of 513 complete untreated
  pairs in [CCDurations.xlsx](https://github.com/meyer-lab/DrugResponseModel.jl/blob/377638d2adde53065f995255a8636bd17b1a6cf4/data/CCDurations.xlsx),
  17.85 h for G1 and 22.40 h for S/G2. The 25,000 plated cells are a proxy
  for the unknown count at dosing. This run omits attachment, death,
  crowding and chemical feedback. Positions have an 80 µm edge margin.
- **Timing under treatment.** Six additional runs use the measured phase
  means at the corresponding dose. They test whether those timings suffice
  to explain counts. They cannot establish a response to drug exposure.
  No simulated combination or other cell line has been validated here.

### First divergence in the vehicle

The fixed and age-dependent models use identical initial cells. The latter
uses an Erlang distribution with the paper's 8 G1 and 20 S/G2 stages and a
single mean per reporter bin. The paper estimated those stage counts from
controls. Its fitted progression and death rates are excluded. In both
models S and G2/M map to one reporter bin. A final fixed G2/M update is
included in the supplied mean. Native phase changes and divisions are
checked against snapshots, then compared with each recorded half-hour
sample. We use 95 h as the common endpoint. The release skips 48 and
48.5 h, and at 95.5 h some population entries are missing.

| Gemcitabine vehicle | Population at 12 h | S/G2 at 12 h | Population at 95 h | S/G2 at 95 h |
| --- | ---: | ---: | ---: | ---: |
| Observed range across three replicates | 1.14–1.21× | 45.8–46.3% | 3.26–4.15× | 54.7–55.7% |
| Fixed duration | 1.21× | 49.4% | 4.97× | 50.8% |
| Age-dependent duration | 1.20× | 48.7% | 5.01× | 48.2% |
| Age-dependent, everyone at phase entry | 1.00× | 48.9% | 4.27× | 49.2% |

At 10 h the first sustained S/G2 excess begins in the fixed and
age-dependent runs with seed 17. This is a descriptive comparison with
the three wells. Their range is too small a sample for a validation
threshold. Starting at phase entry minimizes exit probability under this
constant-rate Erlang clock. Even this case overgrows by 95 h while missing
the early divisions. Halving the step from 30 to 15 minutes changed
5.006× to 5.049×. Seeds 17, 29 and 53 gave 5.0057–5.0061× at 30 minutes.

**An engine fault was real but separate.** Mid-cycle seeds skipped the
doubling of solid growth targets normally applied at phase entry. After
division, 48,280 cells had a half-sized nuclear target at 95 h in the
fixed-clock run. Correct initialization eliminated these targets. Every
saved count and phase fraction was identical because this clock has no
feedback from cell volume.

**One measurement merits a flag.** At 5.5 h replicate 3 gives 0% S/G2 in
vehicle and 0.25 nM. On [AU00801](https://ftp.ebi.ac.uk/pub/databases/IDR/idr0119-gross-cellresponse/20210707-Globus/AU00801/)
the green reporter contrast (99.9th percentile minus median) was 17–58
intensity units across all A3 and A4 fields, versus 407–749 in adjacent
images. Signal loss is a plausible explanation. Both values remain in the
tables. Withholding the entire frame changes the vehicle's mean absolute
phase error from 5.81 to 5.77 percentage points. The endpoint stays the same.

### Does the discrepancy recur

| Arm and nominal dose | Measured population | Simulated population | Measured S/G2 | Simulated S/G2 |
| --- | ---: | ---: | ---: | ---: |
| Doxorubicin vehicle | 3.32× | 4.98× | 51.8% | 48.3% |
| Gemcitabine vehicle | 3.64× | 5.01× | 55.2% | 48.2% |
| Lapatinib vehicle | 3.33× | 4.98× | 52.8% | 48.3% |
| Paclitaxel vehicle | 3.48× | 4.98× | 53.2% | 48.3% |
| Palbociclib vehicle | 3.50× | 4.97× | 53.5% | 48.3% |
| Gemcitabine 5 nM | 2.53× | 3.55× | 64.9% | 58.3% |
| Gemcitabine 10 nM | 1.49× | 2.85× | 58.7% | 61.4% |
| Lapatinib 25 nM | 2.63× | 3.94× | 46.6% | 40.9% |
| Lapatinib 50 nM | 2.10× | 3.25× | 37.5% | 36.8% |
| Paclitaxel 2 nM | 2.18× | 4.41× | 42.2% | 47.5% |
| Paclitaxel 3 nM | 1.08× | 3.71× | 32.2% | 44.6% |

These are three-replicate means and single native runs at 95 h (seed 17,
30-minute step, age-dependent clock, uniform starting ages within each
phase mean). Each control is the vehicle from its own arm. The last six
rows use treated timing measurements. A close phase fraction can coexist
with a large count error.

The [later AU565 controls](https://github.com/meyer-lab/DrugResponseModel.jl/blob/377638d2adde53065f995255a8636bd17b1a6cf4/data/AU565_round2and3_model_subset_level2.csv)
supply initial counts and reporter fractions for 132 fields across 33
wells on 11 plates. Keeping the clock unchanged, all 132 cohorts overgrew
for all three seeds. At 95 h the equally weighted field means were
2.65× observed and 4.57× simulated. The S/G2 means were 31.4% and 50.9%.
Timing starts at each plate's first image, including minute 120 for AU01401.
This tests transfer to a different protocol. A closed founder cohort cannot
account for cells entering or leaving a microscope field. Phase-independent
missed detections alone cannot change the phase fraction.

### Where the first daughters diverge

The [study supplement, Fig. S3](https://pmc-oa-opendata.s3.amazonaws.com/PMC10257663.1/41467_2023_39122_MOESM1_ESM.pdf#page=4)
separates division, death and follow-up ending without division.
In the [released gemcitabine families](https://github.com/meyer-lab/tHMM/tree/5efb3ea1d8c00733d34ff8bb80ca71772495c3e0/lineage/data/LineageData)
162 of 175 untreated founders divided (92.6%). Seven died before dividing
and six were still undivided at their last observation. At 30 nM, 78 of
200 divided (39%). These agree with the rounded first-generation
percentages in the paper. This is a check of the data extraction.
All 25,000 simulated vehicle founders divided by 95 h.

Restrict the comparison to immediate daughters of those founders born
by hour 47. Every daughter then has an equal 48 h of potential follow-up.
The four outcomes below are mutually exclusive. A division ends the
daughter's interval even if a descendant reuses her ID.

| Outcome by age 48 h | Untreated tracks, 296 daughters | Age-dependent vehicle, 48,094 daughters |
| --- | ---: | ---: |
| Divided again | 206 (69.59%) | 39,901 (82.96%) |
| Alive in the G1 reporter bin | 21 (7.09%) | 12 (0.02%) |
| Alive in S/G2 | 53 (17.91%) | 8,181 (17.01%) |
| Died before dividing | 16 (5.41%) | 0 (0%) |

The model's excess of 13.37 percentage points in division corresponds
to deficits of 7.07 points in G1, 5.41 in deaths and 0.89 in S/G2.
This accounts for the difference in this cohort. The cause of the
whole-well error is still open. Eight of the 21 daughters in G1 later
advanced, two died and 11 reached the end of tracking in G1. Long G1
and reversible quiescence can produce the same [reporter bin](https://pmc.ncbi.nlm.nih.gov/articles/PMC4205626/).
The [study methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC10257663/)
also describe tracking exclusions near image borders and for atypical
nuclei. Complete cycles, tracked families and automatically counted
nuclei are different samples.

### What the molecular checkpoint adds

The [checkpoint example](../examples/flat_well/README.md#compare-molecular-checkpoints)
now exercises a reversible G1 pause. The original control above remains
unchanged. It has no independently measured molecular inputs for this route.

Previously, with the same fixed G1 clock, otherwise identical daughters
entered S together despite different inherited replication stress. The
existing stress checkpoint acts on exit from S. A chemistry reaction can
now read that stress or a separate count of unresolved DNA lesions. Its
products can regulate the concentration of an active complex that controls
S entry. This works independently of the CSV rule vocabulary.

The [numerical tests](../tests/python/integration/test_intracellular_chemistry_run.py)
isolate the two decisions. One divides a synthetic mother with eight
expected lesions and assigns two to one daughter and six to the other.
Both inherit the same stress. Only the daughter with two lesions enters S
on the first clock opportunity. A second test switches a field on and off,
records a reaction restricted to resting cells, and restarts between the
pause and recovery thresholds. These checks establish behavior under
explicit inputs. They do not identify the cause of the AU565 discrepancy.

In the example, Rb, E2F and CDK2 each have a conserved inventory across
free and bound forms. The example combines a damage response with
mitogen-dependent cyclin production. It uses synthetic kinetic values and
a simplified commitment step. The [Heldt model](https://pmc.ncbi.nlm.nih.gov/articles/PMC5877942/)
provides a mechanistic reference in a different cell line.
[Wang et al., Fig. 5C](https://pmc.ncbi.nlm.nih.gov/articles/PMC10850947/)
report a change in CDKN1A induction after restoring wild-type TP53 in
AU565. Removing the p21 production reaction in the example tests a single
connection. It cannot establish the behavior of the AU565 variant.

The [AU565 lineage study](https://www.nature.com/articles/s42003-022-04208-9)
inferred multiple persistent and changing response states. Their molecular
identities remain unresolved. [Maternal replication stress](https://pmc.ncbi.nlm.nih.gov/articles/PMC5533606/)
and [maternal crowding and growth-factor history](https://pmc.ncbi.nlm.nih.gov/articles/PMC8924979/)
are competing hypotheses supported in other cell systems. The parental
[AU565 line](https://www.cellosaurus.org/CVCL_1074) is listed with a
homozygous TP53 p.Arg175His variant. Verify the reporter line and pathway
before assuming an intact p53 response. Compare daughters at matched
local density and size with independent measurements of maternal damage
and daughter CDK activity. If crowding explains the delay after matching,
test the existing pressure gate before attributing the effect to stress.

### What to investigate next

1. **Check shared daughter state in vehicle.** For the [tracked families](https://github.com/meyer-lab/tHMM/tree/5efb3ea1d8c00733d34ff8bb80ca71772495c3e0/lineage/data/LineageData),
   compare cells with a full 24 h of potential follow-up. At 12 h after
   dosing, 44–55% of cells initially in G1 had left it, versus 64% simulated.
   Among newborns, 22–38% had left G1 by age 12 h, versus 18% simulated.
   At age 24 h the pooled fractions were close (83.1% and 84.2%).
   In 321 of 359 observed sister pairs we could compare other families
   in the same field, generation and six-hour birth window. Exactly one
   daughter had left G1 in 16.5% of matched sister pairs versus 27.2%
   for unrelated pairings. The model gave 26.8% and 26.6%. The observed
   difference persists with one-, three- and twelve-hour windows. Compare
   sister volume, neighborhood, and mother-cell state before choosing
   between a local growth gate and an inherited regulator. Independent
   clock draws alone do not reproduce this association. The association
   cannot establish the cause of the population error.
2. **Match the microscope.** Compare the same positions, nuclear detections,
   reporter thresholds, entries, exits and deaths in the original images.
   The two-bin reporter cannot resolve replication progress within S/G2.
   The native code accepts phase age per cell and replication progress per
   type. To initialize measured differences within S, add per-cell progress
   as a fraction of the replication target. Verify two cells of the same
   type retain different remaining synthesis requirements across restart.
   Elapsed time alone does not supply that measurement.
3. **Check death and exposure separately.** At 30 nM gemcitabine the mean
   count falls from 1.155× at 47.5 h to 0.465× at 95 h. Over this interval
   the tracked cohort went from 236 cells to 114, with 31 divisions and
   153 recorded deaths (113 in S/G2). These events use the authors' lineage
   timing convention. They are independent readouts to check, never a
   dose-specific death rule. Verify bath and intracellular parent drug,
   active metabolites, dCTP and DNA synthesis before assigning a checkpoint
   fault. Separate uptake and washout data would test whether the current
   effective transport law needs a saturable alternative.

[Run the comparisons](../examples/flat_well/README.md#reproduce-the-au565-checks)
with the original targets unchanged. The reference run used FP32 on an ARC
A100. The SYCL CPU backend gave identical event fractions, live counts and
S/G2 fractions across the 189 common samples in each of the five replicated
vehicle clock checks. Both backends produced identical delivery tables and
seed-17 field summaries.

## Mechanisms and engine gaps for the reference experiment

| Mechanism | Existing support | Required model behavior |
| --- | --- | --- |
| Cell placement and pretreatment | Planar mechanics, coordinate seeding, cell volume, adhesion, repulsion, and configured cycle transitions. | Initialize from a validated pretreatment run or a measured distribution at dosing. A measured-state initializer needs per-cell phase and elapsed phase time and, when available, molecular state. Compare density and phase mix in vehicle wells before using treated outcomes. |
| Medium and exposure | Diffusion, decay, fixed or no-flux faces, and scheduled uniform concentration replacement. | Represent the actual medium volume and account for drug added, removed, and retained. A planar layer with effective thickness can model fixed-volume, vertically mixed wells. Add changing volume, incomplete mixing, or separate bulk and cell-layer transport when the experimental inputs or measurements require them. |
| Membrane transport | Reversible exchange, finite extracellular supply, and intracellular amounts. | Determine whether effective permeability describes uptake and efflux at the assay concentrations. Add saturable or competitive transport if the data distinguish it. Couple each cell's import and export to the same extracellular mass balance. |
| Activation and clearance | Internal and membrane-linked pools, stoichiometric budgets, first-order and saturating reactions, and inhibition. | Supply AU565 kinetics for parent gemcitabine, conversion to active diphosphate and triphosphate, and clearance. Include the monophosphate intermediate or additional clearance routes where the model needs to resolve them. |
| Nucleotide supply | Intracellular pools and nutrient and energy accounting. | Track available dCTP and its replenishment and demand. Model reduced supply through inhibition of ribonucleotide reductase by gemcitabine diphosphate. Represent additional nucleotide or energy constraints explicitly if the experiment measures them. |
| DNA synthesis | Competition for incorporation, separate free and DNA-bound amounts, progress and checkpoint arrest. | Test the incorporation law and synthesis rate against measured nucleotide use, replication progress and drug incorporation. |
| Cell fate and recovery | Replication stress, repair, arrest, recovery, apoptosis hazard, and separate phase, division, death and loss events. | Establish which measurements constrain the stress and death couplings and check the predicted events against the observed lineages. |

The activated diphosphate reduces nucleotide supply. The activated triphosphate
competes with dCTP for DNA incorporation. These are distinct causal paths and
can affect the same cell through different time courses. Use molecular amounts,
fluxes and replication state at the cell scale. Base any added detail on the
input perturbation and on observations that can distinguish the mechanisms.
[Gemcitabine mechanism](https://www.accessdata.fda.gov/drugsatfda_docs/label/2024/209604s011lbl.pdf#page=18) ·
[Intracellular pharmacokinetics](https://pmc.ncbi.nlm.nih.gov/articles/PMC5980516/)

[Geometry, transport and medium settings](settings-reference.md#microenvironment) ·
[Membrane exchange](settings-reference.md#reversible-membrane-exchange) ·
[Intracellular pool storage](../src/simulation/population/storage/chemistry/membrane.h) ·
[Lineage events](../src/simulation/population/lifecycle/lineage/events.h)

## Shared state ownership and invariants

| Proposed owner | Persistent quantities and units | Invariant |
| --- | --- | --- |
| Well medium and transport | Liquid volume in µL, extracellular concentrations in mM internally, and addition and removal amounts in fmol. | In a closed well, drug exchange with cells moves material between compartments. Account for intervention and clearance terms explicitly. Consume a scheduled event once across restart. |
| Intracellular reaction state | Free drug, metabolites, and nucleotides in fmol per cell, with fluxes in fmol per cell per min. | Constrain fluxes by available reactants. Check drug equivalents across parent, metabolites, DNA-bound material, and explicit losses. Apply declared stoichiometry to tracked reactants and products. |
| DNA replication and checkpoint state | Replication progress as a fraction of the current S phase, incorporated drug in fmol per cell, and checkpoint and stress state with units defined by the chosen model. | Advance replication only in the appropriate phase. A medium exchange changes extracellular material while intracellular material and checkpoint state evolve through their own rules. |
| Cell lifecycle and event capture | Stable cell IDs, division and phase events, death onset and removal times in min. | Divide soluble amounts once. Define separately how DNA-bound drug and replication or stress state transfer at mitosis. Relocating a surviving cell preserves all of its state. Emit each transition once. |

Use one writer per transition. Transport applies the medium event and exchanges
material with cells. Intracellular reactions and DNA synthesis must agree on
which amounts each stage reads and consumes. The cell-cycle update reads the
resulting checkpoint state. Implement those operations in their state owners
and let the scheduler order them. Capture data for snapshot and checkpoint
writers. Define initialization, division, removal and slot reuse before adding
persistent columns. If a model combines the mechanism with type changes,
ingestion, or fusion, define how those events transfer its state too. Validate
Python and direct YAML inputs and keep model-specific coefficients in the model.
[Engine ownership and execution](engine-architecture.md#ownership-and-execution)

## Compare the outputs the lab measures

- Sample the same four fields and times, preserve per-field and per-well
  grouping, and match the paper's normalization and tracking exclusions.
  Keep simulated seed variation separate from biological and technical
  variation in the measured wells.
- Report live nuclei or cells under a documented counting rule, G1 and
  combined S/G2 counts and fractions, single-cell phase durations, divisions,
  and cumulative deaths. Quantify cells leaving the image separately from
  death onset or physical removal. Use the reporter's two bins for comparison
  even when the simulator distinguishes S from G2 internally.
- Publish bath concentration, intracellular parent drug and active metabolites,
  dCTP, and a replication or stress observable at the measured times. The
  published phase-resolved population data constrain cell behavior. A direct
  measure of DNA synthesis or stress and paired drug and nucleotide
  measurements are needed to constrain the intervening mechanisms.
- Export a compact table per well for comparisons and save spatial snapshots
  at selected times for inspection. Record the model and data versions,
  configuration, seed, executable revision, observation definitions, and
  backend for each run.

## Implementation and acceptance

| Work | Can start with | Done when |
| --- | --- | --- |
| [Flat-well assay](flat-well-assay-plan.md) | The existing engine and experimental dataset inventory. | A current native build verifies dose, refresh, and washout. The runner reconstructs the starting population and reports matched fields of view and event measurements. |
| [Intracellular chemistry](intracellular-chemistry-plan.md) | Synthetic reaction networks and a single-cell reference calculation. | Two configured networks pass the kinetics, inventory, lifecycle, and restart checks using the same executable. The bounded pool operation is verified before replication uses it. |
| [Replication and fate](replication-implementation-plan.md) | Reference equations for synthesis and checkpoint behavior. Native coupling uses the [verified pool handoff](chemistry-replication-handoff.md). | Realized withdrawals drive progress and bound amounts. Depletion and alternative incorporation are tested independently and together, including arrest, recovery, death, and replay. |

When the three pieces connect, run one full well on the supported backends
and record convergence, runtime, memory, and output size before scaling to
a dose series. Run a different cell-type profile and compound with the same
executable and schema. Change the reaction wiring, coefficients, exposure,
and readout through model inputs.

Reserve an experimental condition before choosing parameters and acceptance
criteria. Compare phase durations, divisions, and deaths with the uncertainty
across experimental replicates. Use the published population model as a
baseline. Washout is a candidate for a paired experiment if no matching
observations are available. [Published population model](https://github.com/meyer-lab/DrugResponseModel.jl)
