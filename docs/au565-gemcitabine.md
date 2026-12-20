# Configurable flat-well cancer assays

The goal is to run the same flat-well experiment in the lab and in PhysiCell.
Give both the same starting conditions and interventions. Use independently
measured transport, reaction, and cell-cycle parameters to predict the effects
of an exposure schedule the model has not seen. Compare trajectories of drug
exposure, replication, division, and death at the times and locations sampled
in the lab. The OHSU AU565 gemcitabine study is the first reference
configuration for a simulator intended to run many experiments.

This is a design and gap analysis. The [flat-well example](../examples/flat_well/README.md)
exercises assay setup and reporting with synthetic inputs. The proposed
intracellular kinetics and replication mechanisms are pending. The fixed-volume
no-cell dosing fixture passed on a fresh FP32 SYCL CPU build. It verified
delivery, partial replacement, and washout against saved concentrations and
replayed the schedule from checkpoints on both sides of the replacement.
This verifies schedule arithmetic and timing for the fixture.
[Native regression](../tests/python/integration/test_metabolism_run.py)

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
[Microscopy dataset](https://idr-testing.openmicroscopy.org/study/idr0119/)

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

## Mechanisms and engine gaps for the reference experiment

| Mechanism | Existing support | Required model behavior |
| --- | --- | --- |
| Cell placement and pretreatment | Planar mechanics, coordinate seeding, cell volume, adhesion, repulsion, and configured cycle transitions. | Initialize from a validated pretreatment run or a measured distribution at dosing. A measured-state initializer needs per-cell phase and elapsed phase time and, when available, molecular state. Compare density and phase mix in vehicle wells before using treated outcomes. |
| Medium and exposure | Diffusion, decay, fixed or no-flux faces, and scheduled uniform concentration replacement. | Represent the actual medium volume and account for drug added, removed, and retained. A planar layer with effective thickness can model fixed-volume, vertically mixed wells. Add changing volume, incomplete mixing, or separate bulk and cell-layer transport when the experimental inputs or measurements require them. |
| Membrane transport | Reversible exchange, finite extracellular supply, and intracellular amounts. | Determine whether effective permeability describes uptake and efflux at the assay concentrations. Add saturable or competitive transport if the data distinguish it. Couple each cell's import and export to the same extracellular mass balance. |
| Activation and clearance | The current ordered reaction path transforms existing membrane-linked pools at prescribed rates bounded by available reactants. | Support intracellular-only species and concentration-dependent kinetics with explicit stoichiometry. Represent parent gemcitabine, conversion to active diphosphate and triphosphate, and clearance. Include the monophosphate intermediate or additional clearance routes where the model needs to resolve them. |
| Nucleotide supply | Intracellular pools and nutrient and energy accounting. | Track available dCTP and its replenishment and demand. Model reduced supply through inhibition of ribonucleotide reductase by gemcitabine diphosphate. Represent additional nucleotide or energy constraints explicitly if the experiment measures them. |
| DNA synthesis | Discrete cell-cycle phases and generic damage and repair. | Track S-phase replication progress, competition between dCTP and gemcitabine triphosphate, and the resulting impediment to DNA synthesis. Track DNA-incorporated drug separately from free intracellular drug. Couple replication progress to cycle transitions. |
| Cell fate and recovery | Phase transition and death machinery, snapshots, and stable-ID lineage. | Represent persistent replication stress and checkpoint state. Allow progression after recovery and loss of viability under persistent stress using independently constrained parameters. Record division, phase transitions, death onset, and removal as distinct events for the observations that need them. |

The activated diphosphate reduces nucleotide supply. The activated triphosphate
competes with dCTP for DNA incorporation. These are distinct causal paths and
can affect the same cell through different time courses. Use molecular amounts,
fluxes and replication state at the cell scale. Base any added detail on the
input perturbation and on observations that can distinguish the mechanisms.
[Gemcitabine mechanism](https://www.accessdata.fda.gov/drugsatfda_docs/label/2024/209604s011lbl.pdf#page=18) ·
[Intracellular pharmacokinetics](https://pmc.ncbi.nlm.nih.gov/articles/PMC5980516/)

[Geometry, transport and medium settings](settings-reference.md#microenvironment) ·
[Membrane exchange](settings-reference.md#reversible-membrane-exchange) ·
[Intracellular pool storage](../src/simulation/population/storage/intracellular.h) ·
[Lineage events](../src/simulation/population/lineage.h)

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
