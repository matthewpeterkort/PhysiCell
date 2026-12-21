# Configurable mechanisms for a well assay

The [executable study guide](well-study.md) describes the new interfaces,
numerical examples and open scientific questions. The sections below retain
the design and evidence baseline that preceded implementation.

**Engineering goal.** Let researchers change the exposure, cell model,
and observation schedule with the same executable. Use the
[mechanism review](../.agents/skills/mechanistic-modeling/SKILL.md) to
check which interventions the engine can distinguish. The published
experiments below inform that design. A quantitative comparison is a
separately requested scientific task.

**First deliverable.** Run vehicle and one exposure through the same
populated well, show where the compound went, and reconstruct live cells,
divisions, death onsets and removals. Start with independently checkable
numerical inputs. Report which predictions remain open in the real study.

## Current evidence and software boundary

| What runs today | What the next implementation must resolve |
| --- | --- |
| [FlatWellAssay](../python/physicell/assay.py) applies a dose series and washout, records fields of view, lineage, material and selected single-cell values. | Connect a versioned protocol and cell model to the study's observation times and controls. Keep the schedule and the reporter interpretation separate. |
| The [delivery test](../examples/flat_well/au565_delivery.py) verifies the AU565 fill and refresh in empty wells. The [timing baseline](../examples/flat_well/au565_phase_comparison.py) uses a marker field, supplied phase durations, zero death rates and a division-only reader. | Retain these as component checks. A treated duration from the paper must stay out of a predictive run. The current baseline rejects a death or loss. |
| [Chemical pools and replication](chemistry-replication-handoff.md) support membrane exchange, binding, competing substrates and material balances. The [checkpoint example](../examples/flat_well/checkpoint.yaml) connects two upstream routes to S entry. | Establish which routes apply to the line and measure their kinetics. Replace a generic pulse with transport, conversion and target engagement for the selected compound. |
| The [lifecycle](../src/simulation/cell/phenotype_and_interactions.h) supports death and removal. The existing stress hazard is a configurable approximation. | Explain the physical sequence that commits a cell to death and distinguish its timing from the observed reporter and eventual loss. A new multiplier on damage would leave that sequence unresolved. |

The [AU565 vehicle discrepancy](au565-gemcitabine.md#where-the-first-daughters-diverge)
illustrates why the readouts matter. By daughter age 48 h, 21 of 296 tracked
daughters were alive
in the G1 reporter bin and 16 had died. The timing baseline gave 12 of
48,094 in G1 and zero deaths. A pause alone cannot account for both errors.
Keep these counts as checks. Avoid setting arrest probabilities or death
rates from these fractions.

## 1. Make the experiment executable

**Owner and interface.** Extend the Python assay layer with a typed study
description that resolves to ordinary per-well model YAML. Keep paper
imports under [examples/flat_well](../examples/flat_well). The native
scheduler receives physical interventions. Study identifiers, trial-column
labels and decisions about reserved observations stay outside the engine.

| Independently versioned input | Contents |
| --- | --- |
| Protocol | Well area and working volume, initial medium, cell placement, attachment period, additions and withdrawals, mixing assumptions, timestamps, named controls and replicate identities |
| Cell profile | Line and derivative, initial state and variability, active mechanisms, physical geometry, starting phase and size distributions, available enzyme and target pools |
| Compound profile | Extracellular species, transport and conversion reactions, conserved material, target interaction and competing reactions |
| Cell–compound measurements | Coefficients specific to a particular line, compound and condition. Require an explicit choice on conflict and retain the upstream sources |
| Observation plan | Fields, channels, reporter mapping, sampling convention, tracking exclusions and scoring rules. Store outcome files separately from model inputs |

Resolve all names, dimensions and prerequisites before a large run. Save
the resolved YAML, input file hashes, seed, software revision, backend and
provenance alongside each result. Verify that changing the comparison
file cannot change the generated model or trajectory. An importer may read
protocol columns from a published table. Only the scorer receives targets.

### First reference protocol

Use the [Gross study](https://pmc.ncbi.nlm.nih.gov/articles/PMC10257663/)
and the [released dose table](https://github.com/meyer-lab/DrugResponseModel.jl/blob/377638d2adde53065f995255a8636bd17b1a6cf4/data/AU565_round1/concentrations.csv).
Start the simulation clock at plating. The imaging clock starts at treatment.
Preserve the actual timestamps and missing values per replicate.

| Elapsed minutes | Operation or check |
| ---: | --- |
| 0 | Seed 25,000 cells in the reported well area. Verify attachment, losses, local density and initial phase mix before interpreting treatment. |
| 1,440 | Exchange the medium and apply the assigned exposure, including matched vehicle. Record the pre-exchange sample convention and confirm the time of the experimental first image. |
| 4,320 | Replace medium and restore the assigned exposure in every well, including controls. Check outgoing drug, residual material and incoming drug separately. |
| 7,200 | End the scheduled 96 h follow-up. Score only released frames. The 95 h comparison is a common observed time point. |

Use the published nM doses. Convert once to the field's units before
transport, e.g. 30 nM = 0.03 µM = 0.00003 mM. The existing membrane laws
accept mM and µM. Validate the volume represented by the mesh. At fixed
volume, replacing fraction f gives `C_after = (1 - f) C_before + f C_fresh`.
For a well of V mL, the amount in fmol is `1000 × V × C_nM`.
The 0.8–1.0 mL bracket is a sensitivity check until the actual fill is known.
Batch all substrates in one physical exchange. Preserve intracellular
material. Changing volume or a measurable vertical exposure gradient needs
the [well geometry extension](flat-well-assay-plan.md#2-verify-delivery-in-a-well-with-measured-volume).

**Exit test.** Exercise empty, populated transport-only, zero-transport,
activation-disabled and complete wells. Account for starting amount plus
additions in bath, cellular parent, metabolites, bound material, measured
clearance, discarded medium and cell loss. Count a released pool once and
exclude reaction fluxes from inventory. Demonstrate that skipping a refresh
fails even when nominal concentrations coincide. Compare direct YAML and
Python, restart through an exchange, and repeat at a finer timestep.

## 2. Constrain the biology independently

**Owner and interface.** Resolve a study profile into existing
[typed chemistry settings](../python/physicell/chemistry.py) and
[host setup](../src/engine/setup/intracellular_chemistry.cpp). Keep a
human-readable record for each consequential value and model reduction.
Record the quantity, units, compartment, exact source and condition,
measurement method, uncertainty, conversion and status. Distinguish
measured, derived, estimated, transferred, synthetic and unknown values.
Version the profile separately from the engine. Reject unit conflicts,
orphan references, impossible initial states and inventory violations.
Never assign zero to an unknown biological input for convenience.

Each profile must state which measured process a coefficient represents.
An observation can constrain one stage while leaving another unknown.

| Process | Independent evidence to seek | Implementation and distinguishing check |
| --- | --- | --- |
| Vehicle and seeding | Attachment and loss over time, viable counts, positions, size, phase age, lineage, basal death, pre-dose reporter traces | Advance from seeding or initialize from a labeled measured state. Reconstruct density and cell-state variation before adding drug. Hold out other vehicle wells. |
| Transport | Matched extracellular and intracellular parent amounts over time during exposure and washout, cell volume and membrane area | Reuse reversible membrane exchange. Test influx and efflux separately from chemical clearance. Add saturable transport only if exposure changes distinguish saturation from linear exchange. |
| Activation and clearance | Time-resolved parent and metabolite amounts, extracellular losses, competing nucleotide pools, enzyme abundance or activity under the same conditions | Represent individual conversions, conserve the drug moiety and compare transient pool amounts. A decrease in parent alone cannot distinguish efflux from activation. |
| Target engagement and replication | Free dCTP, incorporated analog, DNA synthesis and replication progress, with uncertainty and timing | Test nucleotide depletion and competition separately. Compare DNA incorporation and restart after washout. A combined S/G2 duration alone cannot identify a replication rate. |
| Damage and recovery | A defined lesion class or stalled replication structure, assay response to that structure and its disappearance or persistence over time | Track formation, repair, persistence and partition of the identified entity. Test whether repair precedes recovery. Allow marker persistence and lesion repair to differ. |
| Commitment and death | Molecular activation and downstream fate measured in the same cells, including recovery, death and right-censoring | Separate reversible inhibition, irreversible commitment, detected death and clearance. Test the temporal order and an independently measured perturbation. |

For gemcitabine, the [documented mechanism](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=a5949d02-29eb-4626-ad35-b7614bb0fa95)
suggests two distinct paths. The diphosphate inhibits ribonucleotide
reductase and limits nucleotide supply. The triphosphate competes with dCTP
for DNA incorporation. Trace the parent through phosphorylation and
clearance and retain the intermediate pools the measurements can resolve.
An effective reduction needs a stated derivation and a washout test.
The current incorporation law counts binding and shortfall. It cannot by
itself predict the location, lifetime or restart of stalled replication
forks. Require an independent synthesis or fork measurement before choosing
a more detailed model.

Add per-cell initialization for measured intracellular amounts, replication
progress and the specified damage class when the population data support it.
Resolve column names and units at import. Check that free plus bound material
is consistent with the declared starting state and that nonzero replication
progress belongs in the replicating phase. Use the same initialization
contract for seeded and inserted cells. Test two cells of the same type with
different initial states, then division, relocation, removal, slot reuse and
restart. Keep cell age separate from measured synthesis progress.

### Review of the current checkpoint

| Current term | Scientific status | Required decision before use in a predictive study |
| --- | --- | --- |
| Free and bound proteins | Amounts in fmol. Binding stoichiometry is explicit. Protein synthesis and turnover in the example are boundary sources and sinks. | Establish initial amounts, turnover and binding rates. Include a resource budget if precursor or energy availability determines the result. |
| `dna_lesions` | Expected unresolved count. The example does not specify one chemically defined lesion class. Equal partition and first-order repair are test assumptions. | Define one counted entity, its observation model and repair process. Test whether sister counts support partition, persistence or continuing damage. A fluorescent focus need not represent one lesion. |
| `replication_stress` and `death_rate_per_stress` | Existing dimensionless summary and empirical coupling. The numerical example can exercise their arithmetic. | Exclude them from a causal explanation without a measured scale, mechanism and independent test. Do not rename stress as damage, fork count or death commitment. |
| `pressure`, cyclin D and p27 | Mechanical pressure and measured neighborhood density are distinct quantities. | Compare the same spatial density measure as the images. Establish the response to density independently of drug before using mechanics as a proxy. |
| `active_CDK2`, pause, resume and commit thresholds | The example uses free complex concentration and synthetic thresholds. Measured kinase activity and complex abundance have different units. | Supply the reporter mapping and independent evidence for reversibility and commitment. Compare continuous trajectories around entry, including cells that recover. |

The [stock AU565 record](https://www.cellosaurus.org/CVCL_1074) lists
TP53 R175H. [Wang et al., Fig. 5C](https://pmc.ncbi.nlm.nih.gov/articles/PMC10850947/)
found a change in CDKN1A induction after restoring wild-type TP53 in a
different intervention. Verify the study derivative. Keep intact induction,
reduced induction and alternative pathways distinguishable until the
experiment resolves them. Removing p21 synthesis is a numerical control
and supplies no estimate for mutant AU565.

**Exit test.** Generate an input coverage report for every well. Unknown
consequential inputs leave the corresponding prediction open. Continue
mass-balance checks and independently constrained comparisons. For a
supported range run all specified values and retain their full envelope.
Do not choose the member closest to the target.

### Replace three current approximations

Implement these as separate, testable changes. Keep the existing checkpoint
configuration usable for numerical comparisons. Start with the observation
functions and reference data, then introduce only the state the tests need.
Never copy a cutoff expressed in reporter units into a concentration field.

#### A. Specify what DNA damage means

**Question.** Has a replication fork stopped, has the DNA broken, or has
unfinished DNA passed through division? Each has a different observation
and a different time course. The current expected lesion count cannot
distinguish them.

1. Use timed DNA-fiber measurements to define the fraction of previously
   active forks still stalled, the fraction that restarted and the rate of
   new origin firing. Retain the denominator and the observation window.
   [Jones et al., Fig. 1D–H](https://pmc.ncbi.nlm.nih.gov/articles/PMC4185294/)
   found prolonged stalling after washout in their gemcitabine experiments.
   Test whether synthesis comes from resumed forks or new origins. A single
   exponential decay of a damage score cannot answer that question.
2. Give the replication owner counts of active and stalled forks and
   remaining template in base pairs where the data support those quantities.
   Initiation, stalling, restart, completion and collapse transfer between
   named physical states. Track breaks separately when independently
   measured. Use measured fork speeds in bp/min and count each fork once.
   Copying B parental base pairs requires 2B new nucleotides across both
   strands. For a dCTP-only budget count one new C per GC pair. Convert
   molecule counts to fmol and cap synthesis by the existing shared pools.
   An incorporated analog has a material amount. A stalled fork has a
   count. Their relationship requires a measured mechanism.
3. Separate resolution during S from unresolved loci that persist into
   mitosis. The current S exit requires completed synthesis. A carryover
   model must explicitly account for residual template and any later
   synthesis before relaxing that condition. Partition inherited sites
   by the evidence for chromatid segregation. Check both daughter totals.
   Avoid systematically assigning the higher burden to the continuing ID.
4. Compare predicted consequences with replication patterns and 53BP1
   nuclear bodies in tracked daughters. Define marker appearance, merging,
   detection and disappearance independently. [53BP1 and under-replicated
   DNA](https://www.nature.com/articles/s41556-019-0293-6) and
   [multigenerational imaging](https://pmc.ncbi.nlm.nih.gov/articles/PMC12176655/)
   motivate separate physical and reporter states. Compare sister
   differences, joint recovery and time to S against unrelated pairs
   matched for density and birth time. Reject a partition rule that matches
   the mean while missing the sister distribution.

**First executable check.** Construct two histories with equal cumulative
incorporation and different measured fork restart. Verify the remaining
template, free and DNA-bound pools, new synthesis after washout, both
daughters and restart from a saved run. If only a marker count is available,
compare marker counts and leave the fork-to-marker conversion unresolved.

#### B. Measure crowding in the image plane

**Question.** Does the mother's measured neighborhood predict a change
in cyclin D1 and p27 independently of instantaneous mechanical pressure?

1. Implement an observation function consuming a nuclear mask, centroids,
   areas, pixel scale and field boundaries. Use the same function for
   microscopy and simulated projections. For [Fan and Meyer](https://pmc.ncbi.nlm.nih.gov/articles/PMC8924979/)
   reproduce the [released analysis](https://zenodo.org/records/4960626).
   Count nuclear foreground pixels inside the disk around each centroid,
   subtract the cell's own nuclear area and divide by πr². The source uses
   an 80-pixel radius at about 0.62 µm/pixel. Mark border cases as missing.
   For another microscope, preserve physical distance and pixel calibration.
   Test isolated cells, overlapping masks, changed pixel scale and edges.
2. Keep two experiments distinct. The public fixed-cell sample tests
   associations between local coverage and fluorescence. The time-lapse
   experiment averages a mother's local coverage during the three hours
   preceding mitosis. Compare it with newborn Rb phosphorylation and
   cyclin D1 and p27. A measurement window does not set a molecular lifetime.
3. Test sparse and crowded regions within wells, then vary mitogen at
   matched density. Compare projected coverage, actual membrane contact
   and mechanical compression as separate variables. Intervene on cell
   spacing and stiffness independently in numerical checks. Use the
   [density and mitogen perturbation study](https://pmc.ncbi.nlm.nih.gov/articles/PMC12957376/)
   to test a candidate YAP/mitogen route. A separate mechanism for sensing
   contact or deformation needs evidence linking that physical input to
   measured signaling. Keep image coverage in the observation layer.
4. If supported, resolve the molecular steps that change cyclin D1 and
   p27 synthesis or degradation. Track those pools through division.
   Reject a pressure-only explanation if equal pressure with distinct
   neighborhoods produces different measured responses that it cannot
   reproduce.

**Independent reference.** Reanalysis of the public RPE-1 sample used
all 432 fields in 12 wells. Of 141,330 input rows, 119,765 passed the
authors' DNA-content gate and 92,296 had local coverage in the plotted
range. The source uses 20 equally spaced edges from 0 through 0.30, a
minimum of 50 cells and a log₂ phospho-Rb intensity cutoff of 9. The
table shows representative bins from the released processed data.

| Neighbor nuclear coverage | High phospho-Rb | Median cyclin D1, RFU | Median p27, RFU |
| --- | ---: | ---: | ---: |
| 0–1.58% | 149/246 (60.6%) | 6,785 | 3,050 |
| 14.21–15.79% | 973/9,471 (10.3%) | 3,382 | 10,193 |
| 28.42–30% | 3/465 (0.6%) | 1,935 | 16,827 |

As an additional check, split observations within each well at its median
coverage. All 12 denser groups had lower median cyclin D1, higher median
p27 and a lower high-phospho-Rb fraction. The median paired difference
in the latter fraction was −4.95 percentage points. These are descriptive
RPE-1 results. RFU means relative fluorescence units. These associations
neither determine a pressure law nor supply AU565 kinetic coefficients.

#### C. Separate CDK activity, commitment and DNA synthesis

**Question.** Can the cell still return to rest, and when do licensed DNA
replication origins first fire? A concentration of active cyclin E–CDK2,
a kinase reporter signal, irreversible commitment and synthesis onset
are different quantities.

1. Implement a reporter calculation with explicit compartments, background
   correction and the source's ratio direction. For the Gross images,
   preserve nuclear HDHB intensity and the cytoplasmic ring measurement
   before applying the reporter classification. Check which cyclin–CDK
   complexes phosphorylate each reporter. Converting the nuclear ratio
   directly to nM of free CDK2 is unsupported.
2. Align independent single-cell trajectories to mitosis and the first
   detected synthesis, using PCNA patterns, EdU labeling or the source's
   separate S-onset reporter. Record cells that never enter and retain
   the sampling interval and censoring. Compare the ordering and delay
   between altered kinase activity, Rb phosphorylation, E2F activation,
   commitment and origin firing. Reserve the alternative intervention
   before choosing coefficients.
3. Test the competing routes reported in the literature.
   [Cappell et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6649667/)
   observed APC/C–Cdh1 inactivation several hours after the rise in CDK2
   activity in their system. [Upadhya et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC13507225/)
   found that cells could also initiate replication with active APC/C–Cdh1.
   In one route CDC7-dependent MCM phosphorylation permits firing with
   rising cyclin E–CDK2 activity. In another, loss of APC/C–Cdh1 activity
   permits cyclin accumulation and a different kinase requirement.
   A universal APC/C switch would fail the first case.
4. Represent licensed origins, their phosphorylation state and the
   active concentrations of the relevant kinase complexes where supported.
   Resolve activation and inhibition of APC/C–Cdh1 and EMI1 when the
   experiment distinguishes that feedback. Use independently measured
   kinetics to predict origin firing and the start of synthesis. Return
   a physical transition to the existing cycle owner. Retain the present
   three-threshold switch as a numerical baseline. Any reduced entry law
   must predict held-out timing and reversal data under a changed stimulus.
5. Check matched withdrawal or stress histories before and after the
   candidate commitment event. Score the return to quiescence separately
   from the delay until synthesis. Reject a proposed universal threshold
   if the conditional activity distributions or perturbation responses
   differ outside measured error. Include a pathway interruption that
   distinguishes the two routes and check progression with limited
   nucleotide supply.

**Independent reference.** I checked the [figure 3H measurement table](https://zenodo.org/records/19927106)
using the [authors' selection and alignment](https://github.com/MeyerLab/image-analysis-Upadhya-Ratnayeke-2026/blob/ccb6134a3eb057d7c96f3b9e711b49165de0462f/Figure-generating/Fig3_S4/Fig_3H.mlx).
In A008, select good kinase tracks with mitosis in the first 20 hours and
an identified onset of S. Align to the CRL4–Cdt2 reporter event, independently
of CDK activity. Sample the processed CDK2/1 cytoplasmic-to-nuclear ratio
at that event and five 12-minute frames earlier, within the same lifetime.

| MCF10A condition | Selected | Finite onset values | Median ratio at onset (interquartile range) | Higher an hour earlier among complete pairs |
| --- | ---: | ---: | ---: | ---: |
| Vehicle | 1,416 | 1,416 | 0.829 (0.738–0.905) | 87/1,404 (6.2%) |
| CDK4/6 inhibition | 62 | 60 | 0.768 (0.590–0.892) | 15/56 (26.8%) |

These within-cell counts test a strict first crossing on the observed
channel. If an earlier value exceeds the onset value, no fixed cutoff
on that channel can first be crossed at the onset frame. Noise, reporter
latency and biological differences can all produce this result. It does
not rule out a molecular threshold. These are entry-conditioned tracks
from one experiment. They cannot estimate the probability of entering S
or establish a numerical threshold for AU565.

**Delivery order.** Put the mask and reporter calculations in the analysis
layer first. Pin the studies and recover the authors' sample sizes and
units. Then build the replication-site accounting, lineage inheritance,
and evidence-supported signaling in the respective state owners. Run
the independent component tests before the full well. If a substitute
measurement leaves competing mechanisms indistinguishable, identify that
result in the report before spending a plate-scale GPU allocation.

## 3. Resolve commitment to death

**First decision.** Use the cell line and intervention to select a plausible
death mechanism from independent evidence. Establish what the study calls
death. A vanishing nucleus can indicate lost tracking, departure from view,
lysis or a segmentation failure. A death-onset event, an apoptotic reporter
and removal of a dead cell have separate times. The number of dead cells
visible in a frame is a prevalence. It cannot supply cumulative deaths.

For an intrinsic apoptosis hypothesis, investigate the following sequence.
[Single-cell work on apoptosis](https://pmc.ncbi.nlm.nih.gov/articles/PMC2858979/)
demonstrates how to time intermediates with separate reporters in a
different system. Its stimulus and kinetic coefficients cannot establish
the AU565 pathway.

1. Identify which damage response changes the measured abundance,
   localization or binding of pro- and anti-apoptotic proteins. Include
   the upstream molecular cause. Check for p53-independent responses.
   Represent competing complexes with conserved molecular partners.
2. If supported, account for BAX/BAK activation and mitochondrial outer
   membrane permeabilization. Resolve release of cytochrome c from the
   mitochondrial pool into the cytosol with one debit and one credit.
   A change of compartment requires a defined volume or concentration
   mapping. Track partial release separately from whole-cell commitment.
3. Resolve the activation and inhibition of the caspases needed to explain
   execution. Check the time of release, downstream substrate cleavage,
   survival after washout and subsequent loss of viability in the same
   line. An isolated fluorescence threshold cannot establish irreversibility.
4. Define the irreversible event supported by those measurements. Only
   that event can request the existing lifecycle transition. If a reduced
   description is justified, record what was eliminated, why the reduction
   applies and the experiment that would reject it. If the evidence cannot
   select a route, keep alternatives separate and leave the predictive
   death output unresolved.

**Implementation boundary.** Use existing pools and reactions wherever
they preserve the required quantities. If the study distinguishes states
the runtime merges, add a named state owner for that physical process.
A compartment transfer reads the actual available amount. A documented
irreversible event persists across chemistry substeps until consumed once
by the phenotype update. Preserve its physical event time separately from
the later observation time. The [lifecycle](../src/simulation/population/phenotype/phenotype.h)
arbitrates simultaneous division and death, suppresses duplication with
the existing stress hazard and records one onset. The scheduler only
orders updates. Do not add a user-selectable signal-to-death multiplier.

**Exit test.** Two histories with the same final exposure can have different
measured upstream states. Predict their intermediate order before testing.
Use an independently supported perturbation that interrupts one link.
Verify that the upstream exposure remains, the dependent event changes,
the same biological cause is counted once, and a reversible pause can
recover. Refine reaction, phenotype and observation clocks separately.
Restart before commitment and after commitment but before removal. Confirm
one lineage event per committed transition, including in a mixed population.

## 4. Optional comparison with measured observations

Add a general event reader alongside the historical timing analysis.
Use stable IDs and split the continuing ID into a new lifetime at division.
Account for scheduled insertions, field crossings and censored tracks.
For a closed well with binary fission and no fusion, the change in live
cells equals insertions plus divisions minus death onsets minus live
removals. Later disposal of a corpse does not reduce the live count again.
Check this identity against saved cells before scoring experimental data.

Keep G1, rest, synthesis, G2 and mitosis separate internally. In the
observation layer apply the assay's grouping, image times, reporter lag,
normalization, field locations and tracking exclusions. Do not infer
quiescence directly from the G1 reporter bin. Report differences by well
and time, including the uncertainty from biological replicates separately
from stochastic seeds. Retain original values and quality flags. Compare
the predicted and measured time to S, death before division, sister
agreement, phase fractions, surviving population and concentration history
where each was measured.

Before inspecting a new condition, freeze the protocol, evidence records,
comparison metrics, holdouts and acceptance bands. Derive tolerances from
measurement resolution and replicate variation. When these are unknown,
publish the discrepancy without a pass claim. The AU565 curves already
inspected are regression and diagnosis targets. Reserve an unseen plate or
study for a prospective test.

## 5. Delivery sequence and proof of reuse

| Change set | Code owner and artifacts | Required proof |
| --- | --- | --- |
| 1. Protocol and observation | [Assay runner](../python/physicell/assay.py), study adapters and an event reader. Save the resolved protocol, event log, bath ledger and well-level comparison. | Vehicle and exposure differ only by the declared intervention. A test including a death and later removal reconciles with snapshots. The old phase-only report remains reproducible. |
| 2. Profile resolution and transport | Python study inputs, native setup, existing membrane and [chemistry](intracellular-chemistry-plan.md) owners. Save a traceable parameter record and a report of missing evidence. | Distinguish uptake, washout, and activation. Verify finite supply, source units, inventory closure, and disabled behavior. |
| 3. Cell state and checkpoint | Initial cell import, pool owners, [replication](replication-implementation-plan.md) and snapshots. | Check transfer across divisions and distinguish recovery from uninterrupted progression in paired controls. |
| 4. Supported death mechanism | Relevant physical state owners and the lifecycle event interface. | Demonstrate the causal perturbation and recovery checks in section 3. Keep unverified routes out of predictive claims. |
| 5. Optional independent validation | Study files, scoring code and the [comparison workflow](../.agents/skills/eda-simulation/SKILL.md). | When requested, reuse the same engine and schema. Retain negative results and all held-out predictions. |

Examples for a future comparison include
[AU565 with gemcitabine](au565-gemcitabine.md) and
[HCC1143 with gemcitabine](https://www.synapse.org/Synapse:syn51239126)
to change the biology and protocol. The [study methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC10257663/)
specify two-hour images and omit the 48 h refresh for the additional lines.
Use AU565 with a CDK4/6 inhibitor as a second compound test. Resolve its
reported dose series and target engagement independently. The model should
be able to change cell-cycle entry through the cyclin pathway without
inventing nucleotide incorporation or DNA damage. Add an independent
laboratory's assay to test transfer beyond a single paper.

Run GoogleTests for state transitions and limits, API tests for typed
inputs, and direct YAML integration checks on CUDA and SYCL. Preserve
existing checkpoint layouts when disabled. Version any incompatible
state transfer and test its migration or explicit rejection. Compare
peak memory, time per simulated hour and incremental build time before
scaling to a plate. No paper-specific branch belongs in a kernel.

**Engineering completion.** Report which paths ran, conservation errors,
numerical convergence, and reproducibility. For a separate validation
request, report which predictions survived independent tests, where they
failed, and what evidence would distinguish the remaining explanations.
