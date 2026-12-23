# Flat-well assay implementation plan

**Execution record.** W0 through W11 passed their software checks. W12 has a [runnable paired experiment](../examples/flat_well/README.md#reproduce-the-integrated-well-test), two compound controls and a short 25,000-cell capacity test. The full-scale time course, dose series and biological validation remain open. See the [results and handoff](well-progress.md).

**Goal.** Run an adherent culture from plating through medium changes and several generations. Let researchers vary the plate, medium, cell population, exposure and observation method independently in Python or YAML. Preserve the simple fixed-volume well for experiments that do not need the extra physics.

**First delivery.** Explain a change in live-cell count in a vehicle well. Account separately for attachment, wash loss, growth, division, death and movement outside the image. A researcher should be able to tell whether the same drop in visible cells came from a wash or a biological response.

The [mechanism audit](well-mechanisms.md) defines the physical and biological gaps and the evidence for each. The [Python inventory](experiment-capabilities.md) covers a separate set of workflow improvements. This plan includes the inputs and outputs needed to test the mechanisms. Interactive notebooks, general experiment orchestration and database import can proceed independently.

## Execution order

Each row is a reviewable deliverable. Split a row into separate changes when its controls can pass independently. The IDs in parentheses correspond to the [audit inventory](well-mechanisms.md#mechanism-inventory). All boxes track planned work. Use the historical results as a baseline and attach new evidence before checking a box.

| Done | Work | Depends on | Demonstration required to close the work |
| --- | --- | --- | --- |
| [x] | [W0](#w0--establish-the-balances) · Baseline and observation checks (P1, B1, O1) | Existing runner | Reconcile counts and material across the same exchange, lifetime and image. |
| [x] | [W1](#w1--follow-a-cell-from-suspension-to-attachment-or-loss) · Plate attachment and wash loss (P2, C7) | W0 | A viable suspended cell can leave in a wash while an attached neighbor survives. |
| [x] | [W2](#w2--separate-cell-footprint-from-biomass) · Spreading, coating and contact response (P3, P4) | W1 | Changing footprint at fixed volume changes an actual contact and a configured downstream response. |
| [x] | [W3](#w3--change-liquid-volume-without-creating-solute) · Working volume and solute conservation (B1, B2) | W0 | Sampling, top-up, evaporation and exchange produce the correct distinct amounts and concentrations. |
| [x] | [W4](#w4--couple-a-floor-population-to-vertical-transport) · Bottom exposure and oxygen transfer (B3, C1) | W3, W1 for attached cells | Reconcile bottom uptake against depth-resolved supply and an independent reference. |
| [x] | [W5](#w5--test-geometry-edge-effects-and-delivery) · Footprint of the well, wall effects and mixing (B4) | W3, W4 for vertical flow | An off-center pulse arrives at different times at matched detectors and conserves mass. |
| [x] | [W6](#w6--remove-the-eight-field-bottleneck) · Extracellular field capacity (B6) | W0 | Add an independent field to the eight-field renewal model without disturbing existing fields or death rates. |
| [x] | [W7](#w7--reconcile-free-dose-with-extracellular-chemistry) · Extracellular reactions and reservoirs (B5, C3) | W3, W6 if over capacity | Distinguish free, mobile bound, wall-bound and lost compound through washout. |
| [x] | [W8](#w8--disentangle-contact-supply-and-signaling) · Crowding, metabolism and signaling (P4, C1, C2) | W2, W4, W6 as needed | Isolate contact, nutrient limitation and a diffusible cue in the same culture. |
| [x] | [W9](#w9--resolve-regulatory-history-and-persistent-outcomes) · Regulatory memory and long-term fate (C4, C6) | W0, W8 for coupled tests | Separate reversible withdrawal, sustained arrest, differentiation and inherited response across generations. |
| [x] | [W10](#w10--distinguish-mitotic-delay-from-failed-division) · Division fidelity and competing fates (C5, C7) | W0, W9 for inherited outcomes | Distinguish delayed division, failed division, unequal segregation and subsequent death. |
| [x] | [W11](#w11--resolve-multilayers-and-live-loss) · Multilayers and live extrusion (P2, P3, C7) | W1, W2, W4 | Distinguish a live cell above the plate from a lost, occluded or dead cell. |
| [ ] | [W12](#w12--integrated-release-checks) · Integrated wells and reuse (P1–P4, B1–B6, C1–C7, O1–O2) | W0 and each enabled feature | Run the matched protocol at full scale and transfer the same executable to a second cell profile and compound. |

**Sequence.** Start W0, then develop W1–W2, W3–W4 and W6 independently. Join them for the first coupled vehicle experiment in W8. W5, W7, W9, W10 and W11 each need a specific intervention or readout that exposes the limitation. Start the isolated controls as soon as their dependencies are available. Repeat W12 after each feature joins the integrated model.

**Decision rule.** First exercise the pair in the current engine. If configuration suffices, ship the profile, controls and readouts. If two physical interventions collapse to the same state, add the smallest missing distinction. If a needed measurement is absent, document it and test a labeled synthetic range. A deferred feature remains open. Record why a particular assay can proceed without it and what observation would reopen that choice.

## First milestone and baseline

### W0 · Establish the balances

1. Freeze a small vehicle plate, a matched exposure and an empty well using [the study example](../examples/flat_well/study.yaml). Record the resolved model, starting rows, seed, input hashes, revision, executable, backend, precision and sampling clock. Confirm that paired runs agree before the first changed input. A reused random seed does not establish equal initial states.
2. Cross two starting densities, two fill depths and three vehicle conditions for 12 cases per seed. Compare no handling, a sham withdrawal and return of the same conditioned medium, and an equal-volume fresh-medium exchange. Verify the outgoing and incoming composition. Hold the plate and all unrelated inputs fixed within each trio. A same-recipe refill can still replenish depleted nutrients. If the engine cannot express the sham, record that limitation and repeat after W1 and W3.
3. Use [the fixed-fill tracer check](#2-verify-delivery-in-a-well-with-measured-volume) and a counted population with one known division, one death and one field exit. Record observations immediately before an intervention, at its commit and after the next update. Read the event receipt for the commit rather than inferring it from a later image.
4. Extend [well observations](../python/physicell/well_observations.py), [material accounting](../python/physicell/well_material.py) and [lineage](../python/physicell/lineage.py) only for missing quantities. Reconcile the following independent records at every intervention and saved time.

| Record | Identity or check | Failure that must be caught |
| --- | --- | --- |
| Whole-well live cells | Initial live + live additions + net live births − deaths at onset − other net live losses. Account for fusion and ingestion when enabled. | A dead cell removed later is charged twice, or a viable wash loss is called death. |
| Cells in an image | Follow exact ID and generation. Reconcile entry, exit, occlusion, eligibility, detection, birth and loss with the whole well. | A field exit changes the whole-well count, or a classification change alters a native event. |
| Volume | Final mL = initial + additions − withdrawals − evaporation, including any modeled liquid transport across the boundary. | A sampling operation concentrates the remaining bath. |
| Each conserved inventory | Initial + delivered + external sources = free + bound + intracellular + other retained products + exported + discarded + explicit sinks, all in fmol of the tracked moiety. | Binding or conversion counted as destruction, bath loss counted again as uptake, or an aspirated cell releases cargo back into the well. |

**First PR boundary.** Add a versioned fixture beside [the existing study](../examples/flat_well/study.yaml), a case generator beside [the study controls](../examples/flat_well/study_controls.py) and assertions in [study tests](../tests/python/api/test_well_study.py) and [native exchange tests](../tests/python/integration/test_metabolism_run.py). Save the case list, resolved input differences and one balance table keyed by case, event time, side of the exchange and inventory. Include the smallest failing fixture for any residual. Verify the checker catches a deliberately omitted event in a synthetic test copy.

**Stop condition.** W0 passes when all representable controls reconcile and the report identifies each unsupported intervention. Keep an unsupported sham or wash loss marked unavailable until W1 and W3 can run it. Resolve unexplained residuals, duplicated events and clock mismatches before interpreting a population difference. Report the first divergent interval and the earliest changed pool. Keep missing data distinct from a measured zero.

## Plate mechanics

### W1 · Follow a cell from suspension to attachment or loss

- **Inputs.** Declare initial location and attached state, plate eligibility, settling speed (µm/min) or a reduced arrival-time distribution (min), attachment and release rates (1/min), and removal fractions by state per withdrawal. Distinguish cells reaching the floor from cells adhering to it. Loading a measured attached population bypasses settling.
- **Owner.** Introduce a plate attachment type in [population storage](../src/simulation/population/storage). Seeding and insertion initialize it. It owns suspension, floor contact, attachment and release. A wash consumes its retention decision exactly once per physical withdrawal, independent of the number of solutes. Use [lifecycle](../src/simulation/population/lifecycle/commit.cpp) to retire discarded cells and their relationships. Record attached, suspended, viable discarded and dead discarded IDs and cargo. Preserve cell–cell springs as a separate mechanism.
- **Checks.** With two synthetic living cells, one attached and one suspended, compare no wash, complete suspension removal and zero removal during an identical exchange. Require two, one and two survivors respectively with zero deaths. Repeat with two substrates and a restart on each side. Test zero settling, zero binding, detachment and reattachment. A discarded cell must have no subsequent uptake, neighbors or division. Follow a retained daughter through the next wash.

### W2 · Separate cell footprint from biomass

- **Inputs.** Give an attached cell a target projected area (µm²), relaxation time (min), admissible height (µm) and a declared division and detachment rule. A first circular footprint can use radius √(area/π) and mean height volume/area. This approximation cannot resolve polarity or an elongated contact. Require an orientation-sensitive test before adding axes or a deformable contour.
- **Consumers.** A footprint type owns the area. Route the same geometry through [neighbor search and pair geometry](../src/simulation/population/mechanics/contacts/pair_geometry.h), [forces](../src/simulation/cell/mechanics/contact/forces.h), contact signals, daughter placement and snapshots. Keep nuclear image area, basal contact area and membrane exchange area distinct. Any transport coupling must be explicit. Verify maximum reach and bin updates when a cell spreads without moving.
- **Mechanical signaling.** Vary coating density (declared surface units) independently of stiffness (kPa) and available area. First test a measured area trajectory using existing contact and growth controls. If equal contact counts produce distinct responses, expose a measured adhesion or strain signal, its response time and a configured reaction or growth consumer. [Spreading experiments](https://pubmed.ncbi.nlm.nih.gov/9162012/) and [matrix mechanics experiments](https://www.nature.com/articles/onc2009299) motivate separate controls. Neither supplies AU565 rates.
- **Checks.** Place two equal-volume cells just outside the original contact radius. Increase area only. Require the predicted contact, unchanged solute amounts and no dilution. With coupling disabled the signal must have no direct biochemical effect. With coupling enabled follow the affected regulator, S entry and division. Repeat after rounding, division and relocation. Changing only the drawn outline must leave all native results invariant.

## Medium, fields and exposure

### W3 · Change liquid volume without creating solute

A well fluid state should own volume (mL), wet area (µm²), depth (µm) and the ordered intervention cursor. Build on the [medium schedule](../src/simulation/field/diffusion/advance.cpp) and [study resolver](../python/physicell/study.py). An event declares withdrawal, addition, fresh composition and evaporation separately. Apply withdrawal to the old mixture before addition. Reject ambiguous order, impossible withdrawals, negative amounts and zero remaining volume unless a separately specified refill operation handles the empty interval. Update every field capacity, gas-transfer depth and amount conversion consistently. Preserve legacy per-field concentration scaling when the new volume model is omitted.

**Independent numerical check.** Start each independent branch at 1 mL and 2 µM of a nonvolatile tracer (2,000 pmol). Removing 0.25 mL leaves 1,500 pmol at 2 µM. Evaporating 0.25 mL leaves 2,000 pmol at 8/3 µM. Adding 0.25 mL of tracer-free liquid to the original well leaves 2,000 pmol at 1.6 µM. Return a sampled well to its initial volume with 10 µM medium and recover 4 µM. Record pmol × 1,000 in the fmol ledger. Repeat with a second solute and cells. The first transport step must see the new concentration, while intracellular amounts remain unchanged at exchange.

### W4 · Couple a floor population to vertical transport

Start with the existing [3D field solver](../src/simulation/field) and confine attached cells to the floor. Separate the field dimension from the cell motion constraint. Inputs include height (µm), layer spacing (µm), diffusivity (µm²/min), equilibrium concentrations (mM) and species-specific interface transfer velocities (µm/min). A surface boundary owns gas flux. The cell exchange code owns bottom consumption. Neither may silently replenish the other. Disable mixed gas replacement for a species using a resolved gas boundary. When fill changes, remap amounts conservatively and recompute wetted volumes and distances.

Use the [independent column reference](#check-whether-the-cells-see-the-bulk-concentration). Verify no sink, no gas source, fast mixing, a finite bottom sink and a depth change. Compare depth profiles, bulk and bottom concentrations, integrated top flux, uptake and downstream ATP or growth. Refine space and time separately. In the well comparison vary density independently of depth and include a matched bottom-exposure control. [Pericellular oxygen measurements](https://pubmed.ncbi.nlm.nih.gov/7624611/) motivate the bottom readout.

### W5 · Test geometry, edge effects and delivery

1. **Wall and edge.** Let well geometry own active area, liquid volume per voxel and face areas. Supply a circular or measured outline (µm), measured depth map or meniscus and optionally an evaporation flux (µm/min). Use the same boundary for placement, motion, transport, optical masks and volume. Start with a disk and a rectangular control of equal area. Check total capacity, no leakage or outside placement, constant concentration under zero flux and convergence of edge versus center profiles with mesh refinement.
2. **Localized delivery.** Supply addition and removal masks with integrated volumes in mL and explicit duration in min. Normalize over wet voxels. A tracer pulse at the center and the same amount at the edge must give different first-arrival times with identical total recovery in a closed well. A uniform mask must reproduce W3.
3. **Motion of liquid.** If measured mixing cannot be reproduced with diffusion and the delivery mask, use a specified velocity field (µm/min) or conservative interregion fluxes (µm³/min). Test no flow, reversed flow and a transported pulse against an independent calculation. Require positivity and convergence under step refinement. Add a separate shear-to-detachment link only if retained counts depend on flow at matched chemical exposure. Prescribed flow cannot predict pipette hydrodynamics from tip geometry alone.

### W6 · Remove the eight-field bottleneck

The [eight-field limit](../src/simulation/limits.h) also determines where death rates reside in [rate storage](../src/simulation/population/storage/columns.h). Trace validation, cell and field packing, secretion arrays, scratch storage, rules, compiled extensions, multi-device transfer, snapshots and restart before changing it. Compare a larger bounded layout against storage sized for the fields each type actually uses. Measure bytes per reserved slot, kernel scratch, step time and snapshot size with one, eight and more than eight fields. Choose the simplest layout that meets recorded budgets. Document any residual limit and reject unsupported sizes during preparation.

Run the [renewal pair](../examples/flat_well/protein_study.py) with an inert ninth field. All original rates and outcomes must remain equivalent. Activate ninth-field uptake and a response in one cell type. Verify the supply debit, consumer effect, independent apoptosis and necrosis settings, then reorder fields by name and replay. Repeat a boundary case with the compiled extension enabled. Keep the separate buffer-component limit independent.

### W7 · Reconcile free dose with extracellular chemistry

A reservoir type owns mobile bound material and stationary surface-bound material in fmol. Declare partners, capacity (fmol or fmol/µm² with area), association (1/(mM min)), dissociation and loss (1/min), diffusivity and reaction stoichiometry. Start with one reversible pair. Add extracellular conversion and decay only with identifiable products or recorded sinks. A cellular uptake request and extracellular reactions must share available free substrate. Base all products on committed transfers. Transport mobile complexes and withdraw their share with the bath. Leave adsorbed material on the plate.

Compare a no-cell pulse and wash with binding disabled, binding sites saturated, irreversible loss and reversible binding. At matched total dose, free concentrations should differ. At washout only retained material can reappear without a new source. Add a consuming cell, repeat with uptake disabled, then trace free drug through [activation and target controls](well-study.md#distinguish-drug-entry-from-activation) to replication. Independent [sorption data](https://pubmed.ncbi.nlm.nih.gov/16905298/) justify testing the specific container and compound. Do not assign a loss mechanism from a population curve.

## Cell response and tissue organization

### W8 · Disentangle contact, supply and signaling

Use [density](../examples/flat_well/density_study.py), [neighborhood](../examples/flat_well/neighborhood.py) and [protein renewal](protein-study.md) inputs. Keep the same founder identities within each intervention. Record local concentrations in mM, uptake and secretion in fmol/min, intracellular amounts in fmol, pH, contact count, pressure, footprint, recovery time and events per lifetime.

| Change one cause | Hold fixed or restore | Intermediate and pass condition |
| --- | --- | --- |
| Vary spacing and contact regulation independently | Match local mitogen, oxygen and nutrients | Show contact or pressure changing the selected regulator, then cycle entry. Repeat at fixed contacts with the coupling removed. |
| Limit one nutrient, then refeed | Keep density and contact rules fixed | Reconcile uptake, ATP, maintenance, protein synthesis, volume growth and divisions. Two consumers cannot spend the same supply. Verify recovery and an exhausted-supply control. |
| Change buffer capacity at the same acid load | Preserve the upstream acid flux | Compare pH and the selected downstream behavior with the pH rule enabled and disabled. Treat an unused pH signal as observation only. |
| Disable secretion in senders versus reception in receivers | Match geometry, source inventory and starting medium | Both may eliminate a response. Only receptor blockade should retain the upstream signal when uptake and feedback are controlled. Track sender cost, bath amount, receiver activity and fate. |
| Transfer conditioned medium versus keeping direct contact | Transfer measured mobile amounts once and exclude donor cells | Reconcile donor withdrawal with recipient gain and compare contact-free versus contact-enabled response. Keep depleted nutrients separate from the candidate signal. |

Start with the existing [finite mediator test](../tests/python/integration/test_intracellular_chemistry_run.py) and [shared substrate tests](../tests/python/integration/test_protein_synthesis_run.py). Model a specific missing receptor, feedback loop or degradation route only when these controls require it. [Conditioned-medium experiments](https://pubmed.ncbi.nlm.nih.gov/7720642/) illustrate why cell source and signal history can matter.

### W9 · Resolve regulatory history and persistent outcomes

- **Regulation.** First compose the existing [chromatin, production and partition controls](biological-variation.md). Compare identical starting protein with different transcript abundance, then identical transcript with different degradation. Follow transcript, active and bound protein, production costs, target activity and fate. If transcriptional delay or bursting is independently manipulated and cannot be represented, give a gene-expression type explicit promoter states, switching rates (1/min), transcript counts, synthesis and decay rates and inheritance rules. Preserve the existing translation and resource budget.
- **Re-entry.** Follow live, G1-confirmed cells with adequate energy through growth-signal withdrawal, restoration and rechallenge. Include uninterrupted supply, sustained withdrawal and late restoration. Record licensing, kinase activity, first incorporation, S exit, division, death and censored follow-up. Exclude a failed nutrient supply as an explanation before interpreting persistent arrest. Use the [multigeneration controls](multigeneration-cell-cycle-plan.md) and [stress response plan](flat-well-stress-response-plan.md).
- **Persistence and identity.** Compare reversible withdrawal, persistent inhibition and removal of the proposed inhibitor. Require a functional recovery challenge and independent markers before assigning senescence. For differentiation, compare transient marker induction with a maintained change in behavior after cue removal. Try configured type transitions first. Declare which pools, capacities and identity markers persist through the transition and through division. A change of label alone fails.
- **Inheritance.** Cross a frozen versus shuffled founder plate with equal versus joint empirical partition and with production variation on and off. Preserve measured covariances and phase consistency in the reference. Test sister inventory sums, within-family differences and unrelated matched pairs over at least two daughter generations. Keep marked surviving cohorts distinct from all births.

### W10 · Distinguish mitotic delay from failed division

Use the existing cycle and damage gates for delay. For an intervention that changes segregation at the same mitotic duration, add a mitotic progression type with explicit spindle state, alignment or attachment transitions (1/min), chromosome or grouped DNA inventory (copies or bp), checkpoint release and cytokinesis outcome. Keep effective error probabilities tied to a declared event and outcome model. A reduced count model cannot predict individual chromosome identity. [Multipolar spindle observations](https://pubmed.ncbi.nlm.nih.gov/24670687/) motivate separating segregation from time spent in mitosis.

Test normal completion, reversible arrest, failed cytokinesis, successful unequal segregation and death before division. Specify how slippage affects DNA content and re-entry. Only a committed division creates a lineage split. Check DNA and protein sums, cell number, residual lesions, viable daughter divisions and delayed death. Use the existing death and removal owners. Distinguish a cell that died in mitosis from a daughter that died later. Disable the new mechanism and recover the original cycle. Reuse [replication checks](replication-implementation-plan.md) and [execution controls](damage-response.md) for upstream and downstream regressions.

### W11 · Resolve multilayers and live loss

Use existing 3D mechanics with W1 and W2 before adding an extrusion law. Allow a basal cell to round or lose plate contact and an elevated cell to retain cell–cell contacts. Define when a cell can reattach, leave the modeled volume, be washed out or die. Update field sampling at the actual cell height. Add a crowding-dependent transition only when passive motion cannot distinguish the observed intervention. [Live extrusion experiments](https://www.nature.com/articles/nature10999) motivate keeping this event separate from death.

Compare sparse versus crowded cells with matched nutrients and then allow or restrict vertical motion. Track height (µm), layer occupancy, footprint, cell–plate and cell–cell contacts, optical overlap and subsequent lineage. Verify whole-well counts are unchanged by an image-plane exit. Exercise reattachment and removal, including a wash during the elevated state. The planar case stays available for confirmed monolayers.

## Contracts shared by every change

**Configuration and ownership.** Follow the [engine ownership map](engine-architecture.md#where-to-change-the-code). Add typed Python settings, direct YAML parsing and validation, packed model data, the smallest owning state and an explicit observable together. Keep protocol choices in [study inputs](../python/physicell/study.py) and [profiles](../python/physicell/study_profiles.py). Keep units, measurement conditions, uncertainty, thresholds and couplings visible. Every numerical example above is synthetic. Store its inputs in a fixture. Reject incompatible modes and unknown names. Never silently fill an unknown rate, overwrite an explicit override or infer a mechanism from a drug label.

**Commit order.** [The run loop](../src/engine/run.cpp) applies scheduled insertions before [medium and boundary operations](../src/engine/resident_population.cpp). The [resident step](../src/simulation/population/timestep.cpp) updates transport, intracellular chemistry, due phenotype work and due mechanics. Preserve that order for old inputs. For new physical exchanges, stage withdrawal against the pre-event state and commit cell retention, discarded inventories, addition and volume once before transport. Test coincident insertion and wash explicitly. Record event time separately from the next saved frame. Give each owner one writer. Document whether a signal uses a previous mechanics sample or newly computed geometry.

**State lifetime.** For every new state specify seeding, scheduled insertion, inheritance, type change, ingestion or fusion, death, removal, relocation, slot reuse and restore. Partition extensive quantities once, preserve intensive state according to the configured rule and clear transient daughter fluxes. If a combination is unsupported, reject it during setup. Record events by stable ID and generation. Update [checkpoint transfer](../src/simulation/population/output/restart/checkpoint.cpp), captured snapshots and Python readers together. Version changed formats, document older input and reader behavior, and test corruption and incompatibility. Restart the unchanged model on both sides of an intervention. Run altered schedules from a common initial plate unless a separate branching contract exists.

**Tests for each deliverable.**

- Exercise Python and direct YAML on the same executable with two settings, a disabled control, explicit override and invalid input. Check the first changed intermediate, the final consumer and a downstream event. Verify the disabled path preserves old outputs and avoids new per-cell allocations.
- Compare each new calculation with an independent small Python calculation in limiting cases. Use exact event counts and stable IDs where deterministic. Before larger runs specify absolute and relative tolerances from precision, summation order and refinement. For stochastic transitions compare distributions across declared seeds, including zero and certain-event limits. Keep simulation seeds distinct from biological replicates.
- Use one-cell, two-consumer and boundary cases first. Test restart, concurrent depletion, division, compaction and a second generation. Refine diffusion, phenotype, mechanics, chemistry substeps and spatial resolution independently. Keep sampling fixed while refining the simulator. Rescore the same frames to test sampling effects.
- Start with the focused host or native case in the existing backend build. Run affected integration tests and [GPU checks](../make/tests.mk) on CUDA and SYCL before handoff. Include FP32 and FP64 for sensitive balances, peer transfer for new distributed state, peak device and host memory, bytes per cell and voxel, runtime and output size against the unchanged baseline. Preserve compiler settings and cache configuration. Record unsupported combinations and unrun tests.

## W12 · Integrated release checks

Apply the [reference protocol](#1-reconstruct-the-reference-protocol) and [microscopy checks](#4-match-microscopy-and-event-measurements) below to each integrated configuration.

1. **Small coupled well.** Start the vehicle and treated arm from the same frozen plate and seed. Follow an exchange through attached and lost cells, delivered and retained amounts, local exposure, intracellular response, growth, death and sampled observations. Disable each new feature separately. Repeat across a saved intervention. Any failed upstream balance reopens all dependent claims.
2. **Full vehicle.** Use the [Gross AU565 protocol](https://pmc.ncbi.nlm.nih.gov/articles/PMC10257663/) as the scale target. Start with 25,000 plated cells, allow 24 h before dosing, refresh all arms 48 h into exposure and follow through 96 h. Preserve four fields per well and 30 min sampling. Check whole-well versus field counts, attached fraction, cell size, spatial density, daughter timing and losses. Do not infer attachment from the number plated.
3. **Transfer.** Run one exposure, then the [full released dose design](au565-gemcitabine-audit.md) with matching vehicle and three biological replicate identities when inputs are available. Preserve missing frames. Count early and late deaths per cell at dosing, including descendants. For daughter outcomes use births through exposure hour 47 and follow to age 48 h, division, death or censoring. Report eligible counts separately per arm. Keep fluorescence classification distinct from native DNA synthesis.
4. **Reuse.** Change the cell profile and compound independently on the same executable. Use the second profile and compound tests below. Repeat a density or exposure schedule excluded from model construction. If measurements are unavailable, report software reuse separately from predictive validation. A previously inspected condition remains retrospective.
5. **Record the decision.** For each W ID save the intervention, fixed inputs, expected direction or invariant, first changed intermediate, outcome, control, denominator, run path, revision, uncertainty and result. Distinguish software verified, tested approximation, unresolved mechanism and missing measurement. Keep a failed transfer visible. Parameter estimation and comparison to experimental outcomes require their own explicit scope.

### Starting commands

From the repository root, use the project test environment for the existing Python checks. The [configuration probes](well-mechanisms.md#reproduce-the-configuration-checks) reproduce the current mixing and substrate limits. Add a focused failing case for the chosen W ID, then include it in the relevant suite.

```sh
python3 -m pytest -q tests/python/api/test_{assay,well_study,sampled_observations}.py \
  tests/python/tools/test_{gross_plating,protein_study,variation,study_config}.py
make check-molecular
```

With a compatible built CLI and an unused output path, run the existing synthetic control pair and the independent entry and activation controls. Set `BACKEND` to match the executable and record local changes alongside the revision.

```sh
export PYTHONPATH=python
export BACKEND=cuda
OUT=$(mktemp -d)
REV=$(git rev-parse HEAD)
python3 -m physicell.study examples/flat_well/study.yaml "$OUT/pair" \
  --executable ./project_gpu --backend "$BACKEND" --revision "$REV" \
  --diagnostic --capacity 64 --checkpoint-interval 100
python3 examples/flat_well/study_controls.py "$OUT/controls" \
  --executable ./project_gpu --backend "$BACKEND" --revision "$REV" \
  --case closed --case no_activation --case full
```

Inspect the [run artifacts](well-study.md#interpret-the-readouts) and `controls/controls.csv`. Both blocked controls should eliminate active metabolite. Only the activation block should retain unconverted drug among those two controls. These commands establish the existing baseline. The planned features require their own tests.

## Reference protocol and reusable fixtures

The following checks retain the original fixture definitions and dataset links. Use [the working study guide](well-study.md) for existing interfaces and [the drug-response plan](well-drug-response-plan.md) for target-specific evidence. For each experimental comparison below, retain the protocol inputs and reserved outcomes separately. Run comparisons only when requested.

## 1. Reconstruct the reference protocol

**Deliverable** A versioned assay configuration and a data import that
preserves the experimental units, plate layout, and replicate structure.

- Resolve the identifiers for each well, compound and vehicle, intervention
  and observation times, reported medium composition, starting count, and
  measured readouts. Record well area, working and exchanged volumes, and
  field-of-view bounds where the data support them. Record unknown values and
  any assumptions with their provenance in the configuration.
- Keep the physical protocol, biological cell profile, and observation
  setup as separate inputs. Use elapsed time from seeding in the engine and
  a declared offset for comparison to the dosing clock. Record whether a
  measurement sharing a timestamp with an intervention represents the state
  before or after that intervention.
- Start with untreated wells and one published exposure. Replace case-specific
  branching in the runner with configured conditions and matched controls.
  Represent each intervention by the time, affected medium, and concentrations
  or amounts of the affected species. Support a medium refresh with multiple
  compounds through the same event description.
- Verify that the imported observations retain the original experimental
  grouping and that the generated direct YAML and Python execution use
  equivalent inputs. Confirm that changing the protocol requires only input
  changes. [Reference data](https://www.synapse.org/Synapse:syn51239569)

## 2. Verify delivery in a well with measured volume

**Deliverable** A fixed-volume planar well with a tested mass budget and an
observable exposure schedule.

- Confirm the binary revision and run the existing cell-free
  [native regression](../tests/python/integration/test_metabolism_run.py)
  before and after a dose, partial refresh and washout.
- For a vertically mixed well, use the measured working volume and active
  area to derive the effective layer depth. Verify the numerical mesh volume
  against that input. The existing fixed-volume replacement applies
  `(1 - fraction) × C + fraction × C_fresh`. Compare the concentration and
  the implied amounts in fmol with an independent calculation. Verify that
  the chosen area represents the well, including any difference between
  the real footprint and the rectangular mesh approximation.
- Use an exact no-cell fixture with a uniform 2 µM bath and no loss. A 25%
  replacement with 10 µM gives 4 µM, and a subsequent full washout gives
  zero. Check the pre-event snapshot and the first post-event snapshot
  using the [native clock convention](chemistry-replication-handoff.md#timestep-and-phase-transitions).
  Compare restart immediately before and after the replacement to the
  uninterrupted trajectory. Duplicate application would give 5.5 µM
  instead of 4 µM.
- Expose the bath concentration and total amount per tracked species.
  Derive intervention deltas from verified before-and-after states when
  those states isolate the intervention. If the balance needs explicit
  event totals, record amounts added and removed at the event's native
  commit point. Check no duplicate dose across restart and check
  exchange with cells in a short coupled fixture.
- If a protocol changes working volume or measured transport disagrees with
  a vertically mixed layer, scope a separate transport change for volume or
  gradients. The first fixture tests the fixed-volume approximation
  explicitly. [Current geometry and medium schedule](settings-reference.md#assay-medium-schedule)

### Check whether the cells see the bulk concentration

Compare the well-mixed model against a one-dimensional vertical diffusion
reference before using the approximation for a new well or compound.
Use the same liquid depth, diffusivity, initial concentration, and
added or removed material. Put the cellular uptake flux at the bottom
boundary. Supply the actual gas or liquid boundary condition separately
for each species. Compare both the total amount in the well and the
concentration at the cells during dosing, depletion, and washout.

In a synthetic 2 mm column with diffusivity 0.03 mm²/min and a bottom sink
with coefficient 0.002 mm/min, the normalized mean and cell-surface
concentrations at 60 min were 0.944 and 0.904. Increasing the sink
coefficient to 0.02 mm/min gave 0.651 and 0.443. Both calculations closed
the material balance and agreed to four decimal places on 32 and 64
layers. These examples show why checks of bulk amounts alone can miss an
exposure error. The input values are illustrative and do not describe the
OHSU well.

Use measured depth, uptake, and diffusivity or their uncertainty ranges
for the assay comparison. Judge the difference by its effect on cell
exposure and downstream predictions. If it is material, couple a
depth-resolved field to the cells at the well floor and test that the
bottom flux matches the cells' uptake. Reuse the existing 3D field solver
where its boundary and exchange conditions suffice. Keep a measured
working volume, floor confinement, and finite medium supply in the model
when comparing the two geometries.

## 3. Reconstruct the population at dosing

**Deliverable** An initial state that matches the measured count, spatial
density, and phase mix at the start of exposure.

- Prefer simulating the reported pretreatment interval with the vehicle cell
  profile and existing coordinate or generated seeding. Check the resulting
  population at dosing against measurements when comparison is in scope.
  Rerun the same pretreatment from a frozen plate for changed schedules.
  [Restart checks](../tests/python/integration/test_checkpoint.py) reject edited inputs.
- For a measured starting distribution, use the existing [plating and
  replicate inputs](gross-inputs.md). Verify phase, elapsed time in phase
  and molecular state together for each supported type. Preserve unrelated
  legacy seeds and exercise the same path through Python and YAML.
- Verify that the initial snapshot and first step respect imported phase
  state, that initialization is reproducible, and that checkpoint replay
  produces the same dosing baseline. [Current seed initialization](../src/engine/setup/population/population.cpp)

## 4. Match microscopy and event measurements

**Deliverable** Tables that compare simulated and measured observations at
the same times and fields of view.

- Use the existing [sampled fields](sampled-observations.md) with snapshot
  coordinates and stable IDs. Preserve raw per-field and per-well counts.
  Keep phase mapping, normalization, exclusions, and observation times in
  the assay configuration. Treat cells leaving a field separately from
  cells dying. Report phase-code aggregates separately from classifications
  based on simulated HDHB localization. Rescore saved channels at a second
  cutoff and verify that the native events stay identical.
- Use the existing native logs for division, phase transitions, death onset
  and removal. Add missing events such as wash loss at their owner's commit
  point with a stable ID, time in min and event type.
  Verify event counts across division, restart, and slot reuse.
- Generate a comparison with the same control normalization and data
  grouping as the paper. Include phase occupancy, phase-duration
  distributions, divisions, and cumulative deaths where observations
  support them. Time points inferred from snapshots have the resolution
  of the snapshot interval. Test field boundaries, phase grouping, and
  exclusion handling on a small fixture.
  [Snapshot reader](../python/physicell/snapshot.py) ·
  [Lineage events](../src/simulation/population/lifecycle/lineage/events.h)

## 5. Verify reuse and assay-scale execution

- Run the same executable and input schema with a second cell profile,
  compound, or exposure protocol. Include a second compound and cell profile
  in the final reuse check alongside the mechanism projects.
- Measure runtime, output size, and sensitivity to timestep, mesh, and
  observation cadence on one full well before running a complete dose
  series. Run targeted native checks on CUDA and SYCL. Keep bulk comparison
  tables and select spatial snapshots where they are needed.
- Document the data and executable revision, configured inputs, seeds,
  and acceptance criteria. Compare untreated behavior and reserve a
  changed protocol for prediction with frozen parameters. If a matched
  exposure dataset is unavailable, record the comparison as pending a
  paired experiment.

The assay work is ready for the mechanism integration when it can load an
experimental protocol, verify actual delivery and starting state, and
produce comparable observations for runs with the current engine. Chemistry
and replication add the causal dynamics used for the predictive test.

## Published validation datasets

Use the same runner, schema, and readout definitions across the cases where
they apply. For each dataset, record which inputs are available, which
quantities were measured, and which conditions are reserved for prediction.

| Dataset | What it can test | Data still needed |
| --- | --- | --- |
| **OHSU and UCLA AU565 single-drug experiments** | Reconstruct the reference protocol and compare cell counts, observed G1 and S/G2 trajectories, and tracked phase durations and death where available. [Paper](https://www.nature.com/articles/s41467-023-39122-z) · [AU565 data](https://www.synapse.org/Synapse:syn51239569) | Confirm the per-well protocol details. Independent intracellular measurements are needed to constrain the molecular steps leading to the observed response. |
| **OHSU and UCLA HCC1143 single-drug experiments** | Test configuration reuse with a different cell profile and imaging cadence. The study includes gemcitabine, so the same compound mechanism can be used with cell-line-specific inputs. [Paper methods](https://www.nature.com/articles/s41467-023-39122-z) · [HCC1143 data](https://www.synapse.org/Synapse:syn51239126) | Confirm the starting-state and exposure metadata and which tracking readouts are available. Keep HCC1143 coefficients distinct from AU565 coefficients. |
| **HMS LINCS breast-cancer seeding-density screen** | Test the assay and analysis against another lab's plate layout, seeding densities, and dose curves. Dataset 20256 provides per-replicate cell counts and growth-rate inhibition values. Reserve a measured density for prediction where the model inputs and controls support it. [HMS LINCS data](https://lincs.hms.harvard.edu/hafner-natmethods-2016/) | Endpoints constrain the population response. An explanation of the density effect needs observations that distinguish crowding, nutrient depletion, or other mechanisms. |
| **Gemcitabine metabolism in pancreatic cancer cell lines** | Compare an intracellular chemistry configuration with measured active metabolite amounts. Use this as a separate model with the reported cell line and exposure. [Intracellular metabolism study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11022907/) | These measurements come from different cells and exposure conditions. AU565-specific rate and nucleotide measurements remain open. |

Start with a published vehicle and dose comparison. Then reproduce readouts
from a second lab using the same assay code. Separately verify the chemistry
with measured intracellular quantities and test the full model on a
condition held out from parameter selection. A passing code check or a
matched endpoint supports only the quantities the check actually measures.
