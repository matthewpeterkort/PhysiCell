# AU565 gemcitabine well audit and implementation plan

**Implementation update.** The baseline findings below predate the
[protein renewal study](protein-study.md), [replicate and medium controls](gross-inputs.md)
and [sampled observation mode](sampled-observations.md). The default Gross
run still uses its original assumptions. The new controls are opt-in.
The [follow-up audit](au565-post-implementation-audit.md) checks the
implemented controls and explains why the short well cannot demonstrate
renewal across generations.

**Question.** With the same plated population and medium schedule, can a
researcher distinguish a delay before DNA synthesis, slow replication,
cell death and loss of a cell from the microscope view as drug exposure
changes? Which distinctions survive adding the
[protein synthesis design](protein-synthesis-plan.md)?

**Finding.** The engine can follow a finite dose into a cell, through two
target mechanisms and into replication and optional death. The default
Gross run uses synthetic cells, observes cleavage without executing death,
and counts the whole live population by phase. The three experimental
replicate labels currently receive identical model inputs at a given
dose, volume and numerical seed. Treat this configuration as a mechanism
demonstration. The highest priority for the protein work is preserving
complex turnover and signal-dependent degradation during conversion.

This audit covers the single-drug AU565 arm only. It complements the
[earlier study notes](au565-gemcitabine.md) and [broader assay plan](well-drug-response-plan.md).
It reports input checks and code paths. No fitting, outcome comparison
or new simulation was performed.

## Experimental reference

| Item | Source and interpretation |
| --- | --- |
| Cells and plate | [Gross et al., cell culture and treatment methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC10257663/) describe AU565 reporter cells grown in DMEM with 10% FBS. They plated 25,000 cells per Falcon 353047 well in a 24-well plate. Treat the number attached at dosing as unknown. |
| Treatment | At 24 h after plating, switch to FluoroBrite with 10% FBS, glutamine and penicillin-streptomycin and add drug. Refresh medium and drug at exposure hour 48, including a medium exchange for controls. [Single-drug methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC10257663/) |
| Conditions | The [released concentration table](https://github.com/meyer-lab/DrugResponseModel.jl/blob/377638d2adde53065f995255a8636bd17b1a6cf4/data/AU565_round1/concentrations.csv) gives 0, 0.25, 1, 2.5, 5, 10, 30 and 100 nM. Use zero drug as the matched control. The solvent fraction is unresolved. Three biological replicates per condition. |
| Observation | The [imaging and analysis methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC10257663/) specify four locations per well, phase/GFP/RFP images from drug addition every 30 min for 96 h, nuclear counts and a manually thresholded nuclear to five-pixel-ring GFP ratio. High ratios indicate G1. The reporter groups S and G2. Tracked families have separate transition, division and death annotations and exclusions for abnormal nuclei and borders. |
| Available readouts | [Released AU565 files](https://github.com/meyer-lab/DrugResponseModel.jl/tree/377638d2adde53065f995255a8636bd17b1a6cf4/data/AU565_round1) give relative population and phase percentages. Each gemcitabine replicate has 190 time rows through 95.5 h. The 48, 48.5 and 96 h rows are absent on a nominal inclusive grid. Retain blanks within rows separately. [Image archive](https://idr.openmicroscopy.org/study/idr0119/) and [phase duration source](https://www.synapse.org/Synapse:syn51359628) are separate evidence streams. |

Keep two clocks in minutes. Plating, dosing, refresh and nominal end are
0, 1440, 4320 and 7200 on the simulation clock. Subtract 1440 for exposure
time. The methods describe imaging immediately after dosing. A pre-exchange
snapshot at 1440 can give the starting cell count but the bath is still
undosed. The absent refresh frames cannot verify a concentration jump.

**Model assumptions.** The [adapter, lines 82–150](../examples/flat_well/gross_study.py)
uses a square of area 1.9 × 10⁸ µm², 28 × 28 laterally resolved voxels,
one vertically mixed layer, complete exchanges and alternative fills of
0.8 and 1.0 mL. These are modeling choices. Volume, residual medium,
field coordinates, optical thresholds, replicate-specific states and
surface exposure remain unverified. The 40 nM synthetic mitogen stays
constant through both exchanges. It cannot distinguish the two media.

## Trace from controls to readouts

For Python and study YAML the common entry points are
[WellStudy.from_yaml and resolve, lines 175–269](../python/physicell/study.py)
and [profile resolution, lines 117–207](../python/physicell/study_profiles.py).
For direct model YAML, [native chemistry parsing, lines 125–306](../src/config/cell/chemistry/network.cpp)
and [packing, lines 46–178 and 244–350](../src/engine/setup/chemistry/network.cpp)
check rate laws, pools, identities and indices. The
[timestep, lines 9–18](../src/simulation/population/timestep.cpp) advances
transport, chemistry, then due phenotype and mechanics updates.
[Snapshot columns, lines 286–322](../src/output/snapshot.cpp) expose
pool amounts and extents in fmol, rates in fmol/min, fork and fate state.

| Distinction | Input and execution | Observable and status |
| --- | --- | --- |
| Different cells at plating versus a different dose | [Gross assignments and CSV, lines 34–38 and 89–109](../examples/flat_well/gross_study.py) accept one plating file. [CSV, lines 128–156](../src/config/initial/initial_cell_csv.cpp) and [measurement checks, lines 40–101](../src/engine/setup/population/cell_measurements.cpp) support phase index, elapsed minutes, pools and replication progress backed by bound material. [Chemical seeding](../src/simulation/population/lifecycle/seeding/chemical_seed.h) applies it. | **Supported starting states, shared across replicates.** Without a CSV, [generated cells, lines 73–101](../src/simulation/population/lifecycle/seeding/initialize.cpp) get random positions and the profile's phase 0. Count and phase at dosing are outputs. No explicit substrate attachment or wash-off transition in this path. |
| Zero drug versus dose and refresh | [Protocol, lines 52–87 and 246–263](../python/physicell/study.py) converts nM to field units. [Schedule validation, lines 164–185](../src/config/tissue_biology.cpp), [resident advance, lines 93–104](../src/engine/resident_population.cpp) and [field replacement, lines 97–117](../src/simulation/field/diffusion/advance.cpp) apply each exchange before the next transport interval. | **Supported.** [BathLedger, lines 84–135](../python/physicell/well_material.py) checks the schedule cursor, field amount, delivery, disposal and residual in `bath.csv` and `exchanges.csv`. Additional nutrients require explicit fresh concentrations. |
| Block membrane transfer versus first phosphorylation | [Compound, lines 19–50](../examples/flat_well/profiles/gemcitabine.yaml) sets inward/outward permeability in µm/min, aliases parent to the membrane pool and spends one ATP per phosphorylation. [Shared exchange, lines 93–114](../src/simulation/population/transport/membrane/exchange.cpp) precedes [reaction requests, lines 58–86](../src/simulation/cell/chemistry/reaction_inputs.h). | **Supported, reduced kinetics.** Inspect bath loss, `membrane_drug`, dFdCMP, dFdCDP, dFdCTP, ADP and clearance extent. Closing the membrane blocks entry. Disabling activation allows parent uptake and deamination. The coefficients are [synthetic](../examples/flat_well/profiles/gemcitabine-numerical.yaml). |
| Inhibit RNR versus incorporate the analog into DNA | [Compound, lines 36–51](../examples/flat_well/profiles/gemcitabine.yaml) sequesters RNR with dFdCDP. [Cell reactions, lines 123–133](../examples/flat_well/profiles/epithelial.yaml) supply dCTP. [Fork elongation, lines 93–149](../src/simulation/cell/replication/forks/progress.h) competes for dCTP and dFdCTP and converts actual analog incorporation into stalls. | **Supported approximation.** Read free RNR, adduct, dCTP, `dna_analog`, stalled and restarted forks. [Paired controls, lines 58–65](../examples/flat_well/study_controls.py) disable each route separately. [Mechanism evidence](https://pmc.ncbi.nlm.nih.gov/articles/PMC5980516/) supports separating the routes. The effective stall law does not resolve individual base additions. |
| G1 entry versus slow S progression | [Cell profile, lines 81–101 and 134–197](../examples/flat_well/profiles/epithelial.yaml) supplies mitogen regulation, cyclin complexes and two firing routes. [Forks, lines 51–83](../src/simulation/cell/replication/forks/progress.h) combine their rates. [Cycle control, lines 25–50](../src/simulation/population/phenotype/cycle/control.h) consumes firing and completion. | **Supported with assumptions.** Separate origin firing, phase transition, first incorporation and S exit. The early route depends on CDC7 and cyclin E–CDK2. The late route can initiate independently. Licensed origins are fixed per profile. G2 and M use fixed durations here. |
| Protein availability versus fuel limitation | [Cell profile, lines 123–219](../examples/flat_well/profiles/epithelial.yaml) contains independent ATP regeneration and external protein sources. [Reaction allocation, lines 12–79](../src/simulation/population/phenotype/chemistry/advance.cpp) uses opening pools, while [ATP accounting](../src/simulation/cell/metabolism/atp_rates.h) reports rates. | **Planned.** Existing extents expose consumption. Fuel withdrawal cannot switch off the independent regeneration reaction. [P0–P4](protein-synthesis-plan.md) add shared budgets and solid growth. Bound turnover needs the amendment below. |
| Cleavage versus death versus removal | [Apoptosis settings, lines 102–121](../examples/flat_well/profiles/epithelial.yaml) default to `observe`. [Gross override, lines 137–144](../examples/flat_well/gross_study.py) can enable last-site cleavage. [Execution, lines 20–84](../src/simulation/cell/fate/apoptosis/intrinsic.h) stores a pending commitment consumed by [phenotype](../src/simulation/population/phenotype/cycle/control.h). | **Optional, unverified for AU565.** Look for cleaved fraction, commitment, death onset, live-count decrement and later corpse removal. The default death rates are zero. A simulated cleavage signal alone cannot demonstrate killing. |
| True phase versus observed population | [Observation settings, lines 97–140](../python/physicell/study.py) accept fields, lags and channel ranges. [Reporter, lines 91–120](../python/physicell/microscopy.py) requires measured or modeled channels. [Frame processing, lines 121–176](../python/physicell/well_observations.py) bins living cells and uses the dosing frame as baseline. | **Proxy.** Gross selects the whole well, no optical channels and S/G2/M together. Death lag changes detected-death counts only. [AU565 targets, lines 15–28](../examples/flat_well/score_gross.py) use `field=well`. A sampled nuclear count and a live count can differ. |
| Division, death or leaving an image | [WellHistory, lines 105–209](../python/physicell/lineage.py) reconciles stable IDs and generations. [Observation output, lines 154–188](../python/physicell/well_observations.py) writes crossings and first daughters separately. | **Partial.** `first_daughters.csv` follows all eligible mothers alive at dosing and uses true phase events. It does not censor by field exit. [Daughter scoring, lines 63–90](../examples/flat_well/score_gross.py) pools observed tracks by dose. Treat this as a whole-well diagnostic. |

## Implementation order and acceptance checks

The following are proposed changes. Each example is synthetic. Keep
values in study inputs and use the same resolved model for Python and
direct YAML. A1, A2 and A4 can proceed without any new GPU state.

### A1. Identify independent starting populations

**Own this in [WellProtocol and WellStudy.resolve](../python/physicell/study.py).**
Allow an optional mapping from replicate to an existing plating CSV and
seed list. Match each treatment and its control within a replicate. Keep
simulation seeds distinct from biological replicate IDs and volume variants.
Record the resolved count, input hash and seed per case. Expose exact input
reuse in the manifest even when deliberate. Use the existing shared inputs
when omitted. Avoid silently assigning arbitrary differences to a replicate.

- [ ] Two labeled populations with the same phase counts but different
  measured pool amounts must generate distinct native inputs. Keep the
  same file and seed within each matched pair. Reject unknown replicate
  IDs and mismatched CSV counts. Check Python, exported study YAML and
  the resulting model YAML with native validation.
- [ ] Existing seeding, partition and checkpoint owners retain the amounts.
  Check a division, relocation and restore by ID. An unknown attached count
  can stay unknown. Only add attachment or wash-off kinetics if the study
  question distinguishes retained cells from cells removed during exchange.

### A2. Carry complete medium recipes through the adapter

**Extend [Gross study construction](../examples/flat_well/gross_study.py)
using existing [Exchange](../python/physicell/study.py) records.**
Accept an optional pre-dose formulation and separate dosing and refresh
recipes for every declared substrate. Use the model's initial field units
at plating and `fresh_nM` for exchanges. Keep the original two-field
example when omitted. Preserve the rule requiring every fresh field.
The native schedule owns exchange, including its checkpoint cursor.
The protocol must never reset internal drug or protein pools at refresh.

- [ ] With a 0.8 mL fill and complete 30 nM replacement, add 24,000 fmol
  of drug and discard the old field stock. The zero-dose control receives
  the same drug-free ingredients. Exercise a nutrient-only change with
  fixed drug, a partial replacement and a restart immediately before refresh.
  Check receipts and close starting plus delivered and inserted material
  against field, cells, removed, cleared and discarded material.
- [ ] Resolve a third field at 1,000 nM as 0.001 mM. Reject a missing
  concentration through the study paths and invalid time or fraction
  through the native parser. Test identical drug schedules with two
  explicit nutrient supplies once [P1a](protein-synthesis-plan.md#p1a-let-metabolism-power-the-cell)
  lands. Remove `ATP_regeneration` for that coupled variant. Check fuel
  uptake, ATP turnover, activation and incorporation together.

### A3. Preserve protein identities and regulated turnover during migration

**Amend the P1b contract before converting P3a.** The
[free-only proposal](protein-synthesis-plan.md#model-contract) conflicts
with [E_CDK_decay, lines 164–169](../examples/flat_well/profiles/epithelial.yaml).
That reaction returns CDK2 and consumes bound cyclin E. A dissociation
that also returns free cyclin E would let it bind again. The existing
`p21_bound` and `p27_bound` forms carry multiple partners but tag CDK2
alone. `A_CDK_assembly` consumes only CDK2. The existing
[p53 turnover, lines 198–213](../examples/flat_well/profiles/epithelial.yaml)
also depends on stalled forks. A constant free half-life loses that response.

- [ ] In [study profiles](../python/physicell/study_profiles.py), declare
  the identities and copy counts in each free, mature, bound and inhibited
  form. Track cyclin A explicitly if budgeting its assembly. Label every
  remaining external protein source outside the selected budget. Preserve
  the original profile as the disabled control.
- [ ] Let the planned `protein_synthesis_program` associate an existing
  first-order degradation reaction with one lost protein identity, a
  recycling fraction and the existing dimensionless regulator response.
  The input rate is per minute. Preserve partner products explicitly.
  Validate a single identity loss per event, balanced partners and no
  duplicate generated sink in [chemistry setup](../src/engine/setup/chemistry/network.cpp).
  Reuse ordinary pools, rates and extents. Retain the current rate law
  for migrated reactions. Give the half-life shorthand an explicit choice
  of unregulated or regulated loss.
- [ ] Commit only the realized extent after binding competition. Feed it
  once to P1b recovery and loss, P1c solid change for structural identities
  only, and the P2 well ledger. Binding or unbinding alone gives zero net
  protein change. Use existing [division and restore, lines 170–250](../src/simulation/population/storage/chemistry/resident.h).
  No extra resident copy of a bound protein. Test through division,
  relocation, death and resumed removal with accumulated loss recorded.
- [ ] For 1 fmol of degraded E–CDK2, synthetic length 2 for E and 75%
  recycling, recover 1 fmol CDK2, 1.5 fmol residues and 0.5 fmol waste.
  No free E is returned. Compare with pure dissociation. At the current
  p53 inhibitor half-response of 5,000 stalled forks the requested loss
  rate should halve relative to zero stalls at equal p53. Follow p21,
  available cyclin E–CDK2 and firing with the alternative route isolated.
  Test incorrect identity tags and duplicate sinks in both input paths.

### A4. Separate what was visible from what happened to the cell

**Keep [ObservationPlan](../python/physicell/study.py) and
[WellHistory](../python/physicell/lineage.py) in analysis.** Preserve
whole-well metrics. Add a named observation mode for sampled fields in
[observe_well](../python/physicell/well_observations.py) and select it
explicitly in [Gross target construction](../examples/flat_well/score_gross.py).
No observation setting may change simulated rates, viability or field stock.

- [ ] Accept half-open windows in µm, exposure-relative sample times in
  minutes, exchange side, baseline rule, field weights and separate count
  and phase denominators. Retain the regular simulation clock and mask
  unavailable frames. Derive an immediate post-exchange bath value from
  the receipt only for a specified replacement. Flag it as derived. Do
  not shift every observation to the next simulation frame.
- [ ] Use supplied nuclear and ring channels with explicit backgrounds,
  ratio direction, validity and threshold. Emit visible nuclei, classified
  nuclei, each phase count and invalid readings per field. Preserve a
  labeled phase proxy when channels are absent. A computed cellular
  fluorescence signal would need an independently justified reporter model.
  Keep the raw relative series distinct from a control-normalized curve.
  Confirm the AU565 aggregation and baseline against source processing
  before choosing between T0 and a multi-frame baseline.
- [ ] Build observed lifetimes by `(field, cell ID, generation)`. Start
  from eligible first-frame cells, retain exclusion reasons, and end an
  observed track at a field exit or last usable frame. Keep the later true
  fate in `lifetimes.csv`. Distinguish death onset, visible death and
  corpse removal. Replay from the same saved frames and event log after
  a restart. With the mode omitted, preserve current outputs.
- [ ] For nuclear/ring readings `1/2`, `3/2` and `2/0` with no background
  and a synthetic threshold of 1, require one call in each bin and one
  invalid. The S/G2 share is 1/2 among classified nuclei and 1/3 among
  all three. Check unequal field counts, a missing field, a zero baseline,
  a continuing mother ID after division, and exit before a later S entry.
  No death should be attributed to an exit.

### A5. Verify the coupled path with paired controls

After A1–A4 and [protein P4](protein-synthesis-plan.md#p4-verify-replenishment-across-generations),
use the [existing perturbations](../examples/flat_well/study_controls.py)
in small wells. Keep each pair matched except for its declared change.

1. Close transport, then separately block activation. Check field loss,
   parent accumulation, active metabolites and all drug inventory terms.
   Separately disable RNR binding and DNA incorporation. Neither change
   should erase the other route by construction.
2. Compare early-only, late-only and dual initiation with and without
   CDC7 synthesis from zero starting CDC7 and phosphorylation. The
   [alternative route test](../tests/cpp/test_molecular_checkpoint.cpp)
   protects independent initiation. In a synthetic check, 10⁻⁶ mM late
   kinase × 140 per mM per minute × 50,000 origins gives a total initial
   hazard of 7/min even with zero early activity. This illustrates a bypass
   under the assumed coefficients. It does not establish an AU565 rate.
   Check first incorporation separately from G1 exit. Refine chemistry
   and phenotype clocks independently because [the substep, lines 131–157](../src/simulation/population/phenotype/chemistry/advance.cpp)
   reads opening kinase pools and committed nucleotide amounts.
3. Compare `observe`, a synthetic four-site execution example and
   blocked pore formation, each with zero and positive dose. Require a
   verified positive-control commitment to cause exactly one death and
   one live-count decrement. Preserve a pending event over restart.
   Record untreated deaths without tuning the example to suppress them.
4. Repeat a small set with the alternate [palbociclib profile](../examples/flat_well/profiles/palbociclib.yaml).
   Verify that medium, growth, observation and turnover controls work
   without gemcitabine intermediates. Compare CPU-side reference arithmetic
   with native checks on the supported backends before scaling population.

## Evidence from this pass

Reviewed working files based on `6e8da53`, including local changes to the
Gross adapter. This section records the pre-implementation checks.

- Python construction and study YAML reload produced identical model YAML
  for all 48 default cases. There were 16 distinct inputs, each repeated
  three times. All used 45 species, 41 reactions and `observe`. Adding a
  third field without a fresh value raised the expected validation error.
  Supplying it in both exchanges resolved successfully.
- A synthetic field exit at minute 20 was recorded separately from a true
  S entry at minute 30. The whole-well daughter classification included the
  later S entry. The three pairs of synthetic fluorescence readings produced
  two valid calls and one invalid ratio. These are expected behaviors of the current
  APIs. The missing piece is selection of the observed cohort.
- 18 Python checks passed across [study](../tests/python/api/test_well_study.py),
  [chemistry](../tests/python/api/test_intracellular_chemistry.py),
  [plating](../tests/python/tools/test_gross_plating.py),
  [import](../tests/python/tools/test_au565_observations.py) and
  [lineage](../tests/python/tools/test_au565_lineage_comparison.py).
  Inspected [native GoogleTests](../tests/cpp/test_molecular_checkpoint.cpp)
  and [CLI integration cases, lines 471–616](../tests/python/integration/test_intracellular_chemistry_run.py).
  No native validation or GPU execution was run in this audit.

**Remaining evidence.** An attached-cell census before and after exchange
would separate poor retention from death. Matched intracellular parent,
phosphorylated drug and dCTP time courses would distinguish transport,
activation and target response. Independent protein turnover, translation
and DNA synthesis measurements would distinguish substrate limitation
from altered initiation. Reporter calibration and tracked fields would
separate an optical change from a true phase transition. None of those
unknowns by itself establishes a need for a new engine mechanism.
