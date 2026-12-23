# A bottom-up implementation plan for composable biological systems

**End state.** An analyst can specify a large experiment in one file or assemble it from versioned profiles. They can change one quantity, see every affected consumer and run the same executable. A model with thousands of reactions must preserve shared resources, history, physical units and event order. A simple model should keep its current memory footprint and speed.

Build a **data-driven C++ library on the existing Kokkos engine**. Start on `feature/well-mechanisms` at `c4f8ce4`, the head of [PR #17](https://github.com/matthewpeterkort/PhysiCell/pull/17) at checkout. Keep the existing parser, setup, storage, execution phases and output formats as the migration path. No new programming language, JIT, general graph interpreter, ECS runtime or backend-specific biological code is required. New combinations of supported operations are data. A genuinely new law still requires an implementation and verification.

Start with the [directory and composition guide](biological-systems/README.md). Use the [native file map](biological-systems/native.md) for C++ ownership and the [study map](biological-systems/studies.md) for Python and configuration. The [production paths](biological-systems/native.md#production-paths) point to the migrated owners. The checklists separate implementation from outstanding validation.

## Implementation sequence

Start with the [working analyst commands](biological-systems/workflows.md) and [measured GPU results](biological-systems/gpu.md#packed-chemistry-and-mixed-populations). The checklists below track remaining acceptance work. Capture the [GPU execution baselines](biological-systems/gpu.md#reference-workloads) before extracting the first equation. Prove that configuration reaches live behavior before generalizing more equations. The first analyst milestone is a paired well that distinguishes blocked entry from blocked activation without rebuilding. The release goal is [coverage of the audited well mechanisms](#well-mechanism-coverage) in independently editable combinations.

| Proposed change | Depends on | Files in scope | Evidence before proceeding |
| --- | --- | --- | --- |
| A0, then A1 in the first PR | PR #17 tip | CI, Make, benchmark and test fixtures, regulation headers and their current consumers | Boundary checks, paired well controls, GPU chemistry and mechanics baselines, unchanged packed sizes and matched timings |
| A2, then A3 | A1 | Chemistry setup, reaction records, allocation and storage | Distinct IDs and conserved pools under competition |
| B1 | A2, in parallel with A3. Wait for A3 for allocation reporting. | `study.py`, `study_profiles.py`, profile fixtures and model resolution | Equivalent inline and modular models, explicit overrides and conflict diagnostics |
| B2 and B3 | B2 needs A3 and B1. B3 can start after A3. | Membrane exchange, state owners, lifecycle and replay | Compartment balances and inherited histories |
| B4 | B2 and B3 | Field, contact and population passes | Mixed types compete for the same supply without double charging |
| C1 and C2 | Record C1 baselines at A0 and repeat as each change lands. C2 starts after B1. | Benchmarks, affected storage and analysis code | Native capacity and throughput, matched interventions and reusable readouts |
| C3, then C4 | C3 needs a failing distinction after the relevant B work. C4 needs B4, C1, C2 and all required C3 fixes. | Smallest affected owner, integrated studies and release evidence | Reuse on another profile and compound, full protocol and explicit remaining limits |

Use the [delivery checklists](#4-delivery-order) and [verification gates](#5-what-every-implementation-change-must-prove) for each change. Require review before merging changes to analyst syntax, override semantics or scientific choices such as resource allocation. Keep those changes separate from behavior-preserving moves.

## Well mechanism coverage

Use the [well audit](well-mechanisms.md#mechanism-inventory) for the questions and the [W0 through W12 record](well-progress.md#current-state) for existing evidence. The audit predates the implementation. W0 through W11 have individual software checks. W12 has a paired pilot and a [completed 120-hour pair](well-progress.md#full-reference-pair). Full-scale replay and transfer to a new cell profile remain open. The fifteen computational capabilities alone cannot establish coverage.

The [A0 test inventory](../tests/fixtures/wells/coverage.csv) maps every [audit ID](flat-well-assay-plan.md#execution-order) to one or more paired experiments. Prefix IDs with `well.` to distinguish `well.B1` from delivery phase B1. Split an ID when its interventions have different support. For example, increasing field count, adding another compound and mixing cell types each need their own evidence under `well.B6`.

| Audit IDs | Reuse | Distinction to preserve in a composed well |
| --- | --- | --- |
| P1, P2, P3, P4 | W0, W1, W2, W8, W11 | Separate seeding, retention, spread area and contact. Track the same cells through a wash. |
| B1, B2, B3, B4, B5, B6 | W0, W3, W4, W5, W6, W7, W8 | Separate volume, spatial delivery, depth, free dose and shared supply. Reconcile transfers for each compound and cell type. |
| C1, C2, C3 | W4, W7, W8 | Separate nutrient limitation, contact, signaling, entry and processing. Observe the intermediate before the fate response. |
| C4, C5, C6, C7 | W1, W9, W10, W11 | Separate inherited state, arrest, replication delay, failed division, death and viable loss by lifetime. |
| O1, O2 | W0, W11, W12 | Reconcile native events against sampled observations. Repeat the paired protocol at the target population and duration. |

Each inventory row names a control, an observable and its native test. The linked tests and fixtures supply the detailed inputs. For each new coverage claim, record both input paths, units, provenance, owning update, disabled control, intermediate, downstream result and evidence revision. Record **verified**, **reduced**, **unsupported** or **untested** for each intervention. Keep unknown rates separate from software support. A reduced model must state which distinction it loses.

Have host CI reject missing IDs and broken fixture references. Require a native run for each verified claim, both in isolation and with another mechanism sharing state or resources. For observation-only controls, verify the underlying trajectory stays unchanged. For the A1 run, the status applies only to the specific control and observable in each row. See [scope and run evidence](biological-systems/gpu.md#regulation-extraction-results). At C4, publish remaining gaps with the results. An unsupported required intervention blocks that experiment. A newly requested mechanism first gets a paired control, then a configuration example or a C3 task. The inventory belongs to tests and adds no runtime registration.

## 1. The fifteen capabilities are the acceptance criteria

Read this table horizontally to find the existing code and the first experiment that would justify new work. Use the [primitive inventory](computational-primitives.md) for operation IDs, concrete counterexamples and public API coverage. The [delivery order](#4-delivery-order) cuts across these capabilities. Each change should leave a usable executable.

| System | Reuse first | Extract or expose | Acceptance experiment |
| --- | --- | --- | --- |
| 1. Reaction networks | [Reaction records](../src/simulation/cell/chemistry/profile.h), [rate evaluation](../src/simulation/cell/chemistry/reaction_inputs.h) | Sparse terms, rate law, eligibility and committed extent | A reversible complex, homodimer and ATP-consuming conversion use the same machinery. Count both monomers and every donor. |
| 2. Conservation and resource allocation | [Reaction batch](../src/simulation/cell/chemistry/allocation.h), [translation](../src/simulation/cell/expression/translation.h), [energy](../src/simulation/cell/metabolism/budget.h) | Request, reserve, grant, commit and inventory receipts | Two independently declared consumers share A. Limit only one with B. Check each product, the unused A and both inventory totals. |
| 3. Compartmental transport | [Membrane exchange](../src/simulation/cell/metabolism/oxidation.h), [pool storage](../src/simulation/population/storage/chemistry/membrane.h) | Pool location, reference volume or area, signed transfer and boundary owner | Change nuclear volume alone. Then block import versus export and reconcile free and bound cargo. |
| 4. Differential equations | [Reaction substeps](../src/simulation/population/phenotype/chemistry/advance.cpp), [binding solve](../src/simulation/primitives/reactions/reversible_binding.h), [field sweep](../src/simulation/field/diffusion/thomas.h) | Separate rate, update method and accuracy contract | Compare a closed pair with an independent solution while varying stiffness and step size. Check time to threshold and positivity. |
| 5. Stochastic processes | [Draw keys](../src/simulation/cell/mechanics/motion/directions.h), [molecule events](../src/simulation/primitives/stochastic/molecule_events.h), [partition draws](../src/simulation/primitives/stochastic/binomial.h) | Draw identity, distribution and integer grant semantics | A single copy goes to one daughter. Reordering unrelated storage preserves keyed draws. Validate ensemble statistics separately. |
| 6. Regulatory networks | [Regulators](../src/simulation/cell/chemistry/reaction_inputs.h), [behavior rules](../src/simulation/cell/rules/evaluate.h), [chromatin](../src/simulation/cell/expression/chromatin.h) | Signal source, response curve and combination rule | Compare two activators, inhibition and a feedback loop. Preserve the distinction between multiplying factors and combining rule terms. |
| 7. Constraint-based computation | [Biosynthesis](../src/simulation/cell/metabolism/biosynthesis.h), [metabolic exchange](../src/simulation/population/transport/membrane/exchange.cpp) | Finite capacity, joint feasibility and explicit priorities | Starve two resources in turn. Only extend to a steady-state objective if a specified intervention needs selection among feasible fluxes. |
| 8. Discrete state machines | [Cycle control](../src/simulation/population/phenotype/cycle/control.h), [mitosis](../src/simulation/cell/fate/mitosis/progression.h), [apoptosis](../src/simulation/cell/fate/apoptosis/intrinsic.h) | Guards, commitment, exclusive outcomes and event publication | Same duration, distinct outcomes for division, failed cleavage and death. Only committed division creates daughters. |
| 9. Temporal and historical computation | [Phase durations](../src/simulation/primitives/time/phase_duration.h), [checkpoint memory](../src/simulation/cell/fate/checkpoints/entry.h), [production variation](../src/simulation/cell/expression/variation.h) | Elapsed time, prior state, clocks and reset policy | Two histories ending at the same input retain distinct states through restart. Test a discrete delay separately from gradual decay. |
| 10. Spatial field computation | [Wet geometry](../src/simulation/field/mesh/well_mesh.cpp), [diffusion](../src/simulation/field/diffusion/advance.cpp), [extracellular reactions](../src/simulation/field/chemistry/extracellular.cpp) | Field index, wet capacity, source, sink and boundary flux | Match total dose but change delivery location. Compare local uptake, arrival time and whole-well balance, including a dry edge. |
| 11. Mechanical computation | [Forces](../src/simulation/cell/mechanics/contact/forces.h), [footprint](../src/simulation/cell/mechanics/plate/footprint.h), [axial extent](../src/simulation/cell/mechanics/contact/axial_extent.h) | Separate contact geometry, force law, motion and signal | Vary footprint at fixed biomass. Verify neighbor reach, pressure, a regulated response and no accidental dilution. |
| 12. Graph computation | [Springs](../src/simulation/population/mechanics/springs/links.h), [attack graph](../src/simulation/population/mechanics/attacks/graph.h), [spatial index](../src/simulation/spatial/spatial_index.h) | Distinguish immutable model references, transient adjacency and persistent edges | Exchange partners at equal contact count. Check pair identity, stale edges and cleanup after compaction. |
| 13. Population and inheritance | [Lifecycle](../src/simulation/population/lifecycle/commit.cpp), [chemistry storage](../src/simulation/population/storage/chemistry/resident.h), [lineage](../src/simulation/population/lifecycle/lineage/events.h) | Extensive, intensive, discrete, derived and transient state policies | Follow two generations, type change, attachment loss, removal and reused slots. Reconcile parent, daughters and lost cargo. |
| 14. Multiscale scheduling | [Run clock](../src/engine/run.cpp), [resident schedule](../src/engine/resident_population.cpp), [cell phases](../src/simulation/population/timestep.cpp) | Declare time levels, ownership and dependencies at phase boundaries | Refine one clock at a time. Switching image cadence must preserve events. A shared field must never be charged twice. |
| 15. Sensitivity and uncertainty | [Study resolution](../python/physicell/study.py), [founders](../python/physicell/founders.py), [scoring](../python/physicell/study_scoring.py) | Matched designs, ranges, independent replicates and reusable measurements | Separate input sensitivity from seed effects. Find a pair of mechanisms with matching endpoints but distinct intermediates. |

## 2. Make large configurations the design fixture

**Workload means resolved work.** Track authored lines and file count for usability. For execution, report profiles, active cell types, fields, species, reaction terms, regulators, edges, substeps, cell counts and reserved slots. A ten-line override can activate a very expensive program. Adding documentation to a large YAML file should affect only preparation.

### Starting evidence

The saved W12 pilot from [the integrated study](well-progress.md#w12--integrated-release-checks) has a 3,400-line study with three base profiles and 36 additional profiles. Locally resolving both wells reproduced their saved YAML as parsed mappings after normalizing only the plate filename to its basename. Each has 11 fields, 21 protein definitions and four chemistry substeps. Profile composition already works for this example.

A host-only probe appended an independent first-order chain with one conserved inventory. Each new reaction consumes one species and produces the next. It exercised the normal Python reader, resolver, validator and YAML exporter.

| Added reactions | Lines per native model | Declared species | Declared reactions | Read profiles (s) | Resolve pair (s) | Validate and export pair (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2,137 | 114 | 85 | 0.165 | 0.038 | 0.108 |
| 256 | 5,213 | 371 | 341 | 0.302 | 0.088 | 0.261 |
| 1,024 | 14,429 | 1,139 | 1,109 | 0.709 | 0.273 | 0.763 |

Single observations on arm64 macOS with Python 3.10. Counts precede generated reactions and packed expansion. Timings exclude generating the overlay and reparsing the exports for inspection. These are sizing observations. **Native acceptance, step cost, memory headroom and physical correctness of the enlarged cases remain open.** [Reproduce the probe](#7-reproduce-the-preparation-probe).

The existing reader also resolved a [54-line modular version](biological-systems/studies.md#a-tested-file-layout) of the pilot to byte-identical native YAML for both wells. Preserve both forms as acceptance fixtures. In a frozen package the entry point chooses the files. File placement alone must never select a reaction.

### The analyst contract

- **One model, two views.** Support a self-contained study with inline records and a study assembled from files. A summary shows the question, conditions, matched controls, changed quantities, unresolved assumptions, estimated cost and outputs. Expand to the exact reactions, units, evidence and source locations. Preserve the editable full model. Existing direct native YAML remains usable without the study runner.
- **Compose by declared identity.** Reuse the [named profile merge](../python/physicell/study_profiles.py). Resolve a shared quantity once per owning scope. Repeating a display name does not prove identity. Distinguish a profile-local pool, an alias of a membrane pool, a voxel field and a measured projection. Reject duplicate writers and incompatible units. Report both defining paths and the downstream consumers.
- **Independent interventions.** Make one change relative to a frozen reference. Distinguish omitted, inherited, explicitly cleared, disabled and zero-valued inputs. Preserve a supplied override and its provenance. Surface imported assumptions before execution. A missing active value requires an explicit input or labeled synthetic profile.
- **Preflight size and compatibility.** Report the number of cases before expanding the Cartesian product. Show authored versus generated reaction counts, maximum indices, optional columns, scratch mode, output volume and incompatible combinations. Validate size products with checked arithmetic before allocation. Unsupported combinations must fail with the responsible profile and a remedy. Never drop a requested mechanism to make a run fit.
- **Reproducibility.** Export the native model, exact input hashes, units, variant diff, resolved allocation policies, seed, sample times and enabled outputs. Verify Python and direct YAML reach equivalent packed state. Preserve input order where it defines rule execution or draw identity.

Use the [short comparison](biological-systems-brief.md#the-analysts-view) as a usability test. Add the same intervention to the large fixture. The analyst should not need a longer instruction because the underlying network grew.

### End-to-end acceptance for one large model

Build the reference case twice, once as a single expanded document and once from independently editable modules. Use the same identifiers, order of effective operations, plate and seeds. Require the same resolved settings after normalizing source locations, the same packed indices and the same scientific outputs. Keep the two provenance histories. Repeat through direct native YAML and Python.

1. **Declare everything together.** Include two distinct cell types, shared fields, a medium change, competing intracellular reactions, finite translation, a regulator, a stochastic transition, contact mechanics, inheritance and a reporter. Start with the real pilot. Add the mixed-type case using a direct model if the current study builder cannot represent it. Record that builder limitation as B1 work.
2. **Prove every requested feature is connected.** Produce a setup report mapping each declared mechanism to its owner, participating types, parameters, packed range, consumers, outputs and disabled state. Classify each as active, intentionally disabled, observation-only or invalid. A valid mechanism with no eligible cells is distinct from an unused input. Explain generated records. Avoid permanent counters in production kernels.
3. **Exercise the connections.** Make one controlled change at a time. Trace dose → free field → actual uptake → internal product → competition for a shared pool → changed cell event → counted daughter → reporter. Test the reverse dependency with an upstream block and a disabled downstream consumer. Preserve unused controls and ensure a readout-only change cannot change cell behavior.
4. **Break it deliberately.** Inject a duplicate writer across files, a stale ID, a unit mismatch, a missing active input, a forbidden combination and a bad reference at the very end of the largest overlay. Fail before dispatch with case, file, name, expected type and both locations for a conflict. Do not run a partial experiment.

## 3. C++ ownership and naming

Extract from the bottom up. The existing [named host records](../src/cell_model/chemistry/network.h) and [YAML parser](../src/config/cell/chemistry/network.cpp) keep their biological language. [Chemistry_Inputs](../src/engine/setup/chemistry/inputs.h) resolves references. [Population setup](../src/simulation/population_setup.h) owns the packed vectors. [Resident chemistry](../src/simulation/population/storage/chemistry/resident.h) and [intracellular pools](../src/simulation/population/storage/chemistry/membrane.h) own access to live rows. Kokkos dispatch stays in the population and field phases.

Group dependency-light records and equations under `src/simulation/primitives/<responsibility>/` in namespace `BioFVM::primitives`. Keep biological adapters under `src/simulation/cell/<domain>/` and orchestration under `src/simulation/population/<phase>/`. Use the [native dependency rules](biological-systems/native.md#dependency-rules) before creating a header. A shared header may depend on precision, host/device annotations and smaller value types. It must be usable in a host unit test without a GPU context. Keep the existing owners of device allocation, synchronization, snapshots and checkpoint transfer.

### Replacement map

| Existing symbol or behavior | Proposed destination | Migration constraint |
| --- | --- | --- |
| `Species_Indices`, `checked_index`, raw offsets in [setup](../src/engine/setup/chemistry/inputs.h) | `primitives/identity/` with `SpeciesId`, `ReactionId`, `FieldId`, `CompartmentId` and distinct offsets where needed | Preserve integer widths, invalid sentinel and index base. A profile-local species ordinal is different from a global term offset or a physical amount column. Convert once at the boundary. |
| `chemical_species`, `chemical_term` in [chemistry parameters](../src/simulation/cell/chemistry/profile.h) | `SpeciesBinding` and `StoichiometricTerm` | Bind a logical species to internal or membrane storage. Keep initialization, count semantics and partition rules. One alias never creates a second owner. |
| `chemical_rate`, `chemical_reaction`, `reaction_inputs::request` | `Kinetics` and `Reaction` in `primitives/reactions/`, `ReactionInputs` in `cell/chemistry/` | Preserve the five existing laws, driver, inhibitor, catalyst, term ordering, repeated homodimer terms and regulator interval. Keep phase, generation, counting and production conditions at their existing point in the update. |
| `chemical_regulator`, `regulator_range`, `reaction_inputs::signal/modulation` | [`apply_positive_hill`](../src/simulation/primitives/regulation/hill_response.h) and [`factor_product`](../src/simulation/primitives/regulation/factor_product.h) with [packed signal records](../src/simulation/cell/chemistry/regulation.h) | Bind a target through its existing contiguous range. Avoid a second per-edge target index after packing. Keep the separate [behavior rule](../src/simulation/cell/rules/evaluate.h) aggregation and saturation arithmetic. |
| `chemical_workspace`, `reaction_batch::legacy/share`, `chemical_flux` | `ReactionWorkspace`, `ReactionBatch`, `AllocationPolicy`, `ReactionFlux` under `primitives/allocation/` | Keep request scratch separate from persistent pools. Report requested versus committed amounts on demand. Preserve both allocation algorithms. |
| `synthesis_step`, `atp_budget`, `reserve_translation` | Reuse the common grant operation. Keep named ATP and translation owners. | Energy carrier recharge, maintenance, recycling and whole-event rounding are independent policies. Avoid applying the same charge during both allocation and product credit. |
| `resident_membrane`, `membrane_flux_eval`, `membrane_exchange_step`, `carrier_exchange_step` | `MembraneKinetics`, `TransportFlux` and a typed `Transport` descriptor under `primitives/transport/` and `cell/metabolism/` | Separate transfer endpoints from kinetics. Keep the [voxel solver](../src/simulation/population/transport/membrane/exchange.cpp) responsible for competition. Preserve the flux derivative used during the solve, carrier competition, lysis and ingestion semantics. |
| `chemical_partition`, `cell_random`, `phase_exit_probability` | `PartitionRule`, `DrawKey` and a reusable duration or hazard helper where callers agree | Preserve seeded purposes, stream order, probability boundaries and elapsed age. The lifecycle owner decides when to apply them. |
| `replication_forks`, `mitotic_progression`, `intrinsic_apoptosis`, `molecular_checkpoint` | Keep their domain names. Extract shared terms, reads, grants or guards from them only when semantics agree. | A checkpoint deciding whether a cell divides has different invariants from a saved simulation checkpoint. Preserve the distinction and its observable events. |

**Names above are proposals.** Introduce private types when they clarify a responsibility or forbid an invalid use. Do not rename public YAML, Python classes, snapshot columns, units or CLI flags to match C++ internals. Avoid a second framework alongside the first. Migrate the callers, remove temporary aliases and verify that only one implementation of each shared equation remains.

### Shape of the library

This sketch shows possible logical values at setup. A1 passes the Hill parameters directly and keeps the packed chemistry records intact. Each reference or range is a small value, and the owning vectors stay outside the record.

```cpp
struct Reaction {
    TermRange reactants;
    TermRange products;
    Kinetics kinetics;
    RegulationRange regulators;
};

struct Regulation {
    SignalRef source;
    HillResponse response;
};

struct Transport {
    PoolRef source;
    PoolRef destination;
    TransportLaw law;
    MeasureRef interface;
};
```

- **Reaction** must support multiple inputs and products. Pack adjacent ranges as the current three offsets when possible. Preserve a mapping from a host `ReactionId` to the packed row. One protein definition can generate multiple reaction rows. Preserve that provenance.
- **Regulation** needs a source and combination rule. The parent owns the ordered range. Model the target explicitly in authoring if helpful, then resolve it at setup. Do not multiply signals in a behavior rule that currently adds Hill terms.
- **Transport** can connect a field to a cell or two owned compartments. A tagged reference identifies the owner and its local pool. The interface determines area or capacity with units. Linear permeation and saturable carriers can coexist. A trial flux never mutates a live field. Commit the realized transfer once.
- Keep device values trivially copyable. Use direct `PC_HOST_DEVICE` calls and bounded, typed views. Do not allocate objects per molecule, add an instruction-dispatch loop, walk strings or require an extra kernel per primitive. The same formulas remain callable from host tests.

### Baseline for representation changes

Host-only `sizeof` measurements at `c4f8ce4`, Apple Clang 21, arm64, C++20. Each record passed `std::is_trivially_copyable_v`. These are sizes of shared records, **not per-cell memory costs**. Repeat with the actual device build and inspect scratch, registers and spills.

| Record | FP32 bytes | FP64 bytes |
| --- | ---: | ---: |
| `chemical_term` | 8 | 16 |
| `chemical_species` | 48 | 64 |
| `chemical_regulator` | 16 | 24 |
| `chemical_reaction` | 128 | 160 |
| `resident_membrane` | 40 | 80 |
| `chemical_profile` | 888 | 1,344 |

A first extraction should preserve the existing physical layout. Prototype splitting rarely used production metadata from common reaction fields only if profiling shows a relevant cost. Compare extra indirection, bandwidth and build time. Version persisted formats explicitly if a later redesign affects them.

### GPU execution and scalability

The [GPU test plan](biological-systems/gpu.md) applies to each extraction. Keep the model on the device between updates. Resolve configuration and pack shared tables once on the host. Separate the number of files from the work scheduled on the GPU. Adding a use of an existing law to a profile must not introduce a kernel launch per use.

| Decision | Establish in A0 | Revisit when changing the owner |
| --- | --- | --- |
| How much work belongs to one cell | Measure active reactions, allocation rounds and batch sizes for sparse, highly active and competing networks. | A3 compares the current cell loop with a Kokkos team only if per-cell work limits throughput. |
| Which cells pay for a large profile | Compare an absent, unused, rare and common large type. Measure resident columns and temporary storage separately. | A2 and C1 test layout and batching against the same mixed population. |
| How much work a contact requires | Measure candidate pairs, accepted contacts, index construction, forces and motion in a growing well. | B4 checks rare large footprints, crowding, adhesion and contact observation on both mechanics paths. |
| Which phases can share a launch | Trace the [timestep](../src/simulation/population/timestep.cpp), transfers and synchronization. Record when each writer commits its result. | Preserve shared budgets, random draws and observation times. Require a measured benefit before combining passes. |

Keep CUDA and SYCL details in the existing adapters. Use the same biological equations and inputs on both backends. An authoring-only change with identical packed inputs has a budget of zero additional device allocations, launches, transfers and synchronization points.

## 4. Delivery order

Each item is a proposed review boundary. Move one working path at a time. First preserve the existing answer, then enable a new intervention in a separate change. Keep all steps open until the corresponding evidence is attached.

### Phase A — Recover the library that already exists

**A0 · Freeze a reference.** No dependency.

The [first measurements](biological-systems/gpu.md#regulation-extraction-results) cover active and mixed chemistry, contact, growth and the original tumor–immune model. The unchecked items still need the broader scale matrix, packed counts and direct spill measurements. The host checks ran locally and in an isolated source copy. The hosted CI job awaits publication.

- [ ] Retain `a190413` for original core workloads and `c4f8ce4` for the well implementation. Freeze the same hardware, flags, inputs, plate, seed and outputs. Record host and native sizes, packed counts, step times and memory. Never regenerate expected results from the candidate in the same check.
- [x] Start with the four-cell [study](../examples/flat_well/study.yaml), [shared-supply case](../tests/python/integration/test_intracellular_chemistry_run.py), [translation case](../tests/python/integration/test_protein_synthesis_run.py), a mixed population and the large chain below. Include an original [tumor–immune](../examples/tumor_immune/model.yaml) workload with chemistry off.
- [x] Add a checked, deterministic generator for scaling fixtures in the test suite. Keep the synthetic inputs in an editable fixture. Include both a sparse chain and a highly connected network sharing a limiting pool. Verify the last reaction actually consumes substrate in a separate one-step control initialized at its input. A long chain started at its head can appear to pass with most reactions idle.
- **Reference check.** A second checkout can reproduce reference inputs and checks from tracked sources. Record blocked backends and failure cases individually. A historical run directory is optional evidence.
- [x] Add [directory and composition checks](#a0--enforce-directory-and-composition-boundaries-in-ci) to host CI before extracting the first primitive. Freeze the inline and split study fixtures and exercise both permitted and forbidden changes.
- [x] Seed the [well coverage inventory](#well-mechanism-coverage). Record the [entry and activation controls](../examples/flat_well/study_controls.py) under `well.C3`. Compare `closed`, `no_activation` and `full` on the same frozen plate before washout. Both blocks should prevent active product formation. Of the two blocks, only `no_activation` should retain intracellular parent drug. Check the intact pathway, bath balance and live events.
- [x] Run the large fixture through native setup and a funded final reaction before deciding on storage changes. Record the first limiting allocation or rejected input if it fails. Keep the result distinct from Python export success.
- [ ] Capture the [reference workloads](biological-systems/gpu.md#reference-workloads) on a GPU. Save the reproducer, inputs, work counts, raw timings, capacity and separate traces. Include a sustained active network and a moving, growing well. Establish the largest runnable reference if a requested case exceeds capacity.

**A0 exit.** Run the checks from a clean checkout. Show that each deliberate violation fails for the expected reason, then restore the valid fixtures and show a green host job. Record the source-target graph and check the [Make source lists](biological-systems/native.md#build-and-test-layout) before nesting compiled files. Keep A0 open until the reference GPU runs demonstrate real chemistry and contact work. Track any unsupported target size or backend explicitly through C4.

**A1 · Extract regulation first.** Depends on A0. The shared call path is implemented. Keep later layout changes separate from these measurements.

- [x] Apply the A0 dependency check to the real regulation headers. Compile each header in isolation in both host precisions and verify the new primitives require no exceptions.
- [ ] Repeat the A0 regulation and chemistry-disabled cases. Compare kernel launches, registers, spills, transfers and elapsed time. Check that splitting the headers preserves the direct device call path.
- [x] Add a host characterization test of the current `reaction_inputs::modulation` for zero, half, high input, inhibition and two simultaneous activators. Exercise both precision modes. With two unit-power activators at their half points the chemistry multiplier is 0.25. A behavior rule with base zero, maximum one and the same two increasing inputs gives 2/3. Preserve both.
- **Baseline observation.** A standalone C++20 host probe called both current functions with signal = half = scale = power = 1. It returned 0.25 and 0.666666687 in FP32, then 0.25 and 0.666666667 in FP64. This is the first guard against collapsing two distinct aggregations into one formula. The [regulation tests](../tests/cpp/primitives/regulation/test_regulation.cpp) now exercise both calculations.
- [x] Move the pure response and ordered factor evaluation into `primitives/regulation/hill_response.h` and `factor_product.h`. Retain `reaction_inputs::signal` as the source adapter initially. Keep [regulator packing](../src/engine/setup/chemistry/network.cpp) compatible and route the existing reaction and capacity consumers through the same extracted math. Keep all source types and unit checks. Preserve the order of floating-point operations.
- [x] Trace a configured change through a reaction request, committed amount and a downstream event. Use both [checkpoint regulation](../tests/python/integration/test_intracellular_chemistry_run.py) and [production capacity](../tests/python/integration/test_protein_synthesis_run.py). Reject incompatible units. Disable the coupling and recover the reference behavior.
- **Exit.** Existing native YAML, public Python input, output schema and packed sizes are unchanged. No new persistent cell column or kernel launch. Leave the distinct behavior-rule math intact.

**A2 · Give pools and terms typed identities.** Depends on A1.

- [ ] Trace packed indices to the columns accessed by adjacent GPU workers. Compare bytes per reserved slot, memory traffic and capacity for the same rare and common profiles. Preserve the disabled path.
- [x] Move the first common identifiers, ranges and records into `primitives/identity/` and `primitives/reactions/`. Start at [species lookup](../src/engine/setup/chemistry/inputs.h), then [packing](../src/engine/setup/chemistry/reactions.cpp), [population tables](../src/simulation/population_setup.h), [cell initialization](../src/simulation/population/lifecycle/seeding/chemical_seed.h) and [resident readers](../src/simulation/population/storage/chemistry/resident.h). Retain stable row order and sentinels.
- [ ] Test duplicate names, undeclared species, invalid offsets, count overflow, membrane aliases, inventory imbalance and a homodimer. Use two cell types with different local ordinals for the same name. Confirm an alias has exactly one stored amount and each species survives seed, division, relocation and replay.
- **Exit.** A field ID cannot be accidentally used as an internal pool ID. Existing serialized names, calculated extents and per-cell allocations match the reference.

**A3 · Extract reaction evaluation and allocation.** Depends on A2.

- [ ] Repeat the [chemistry comparison](biological-systems/gpu.md#chemistry-and-allocation). Inspect repeated demand scans under contention. Preserve the allocation policy and commit order when evaluating a different work distribution.
- [x] Move the five rate laws as one tested family. Keep eligibility, stochastic draws and variation outside the pure rate calculation. Preserve the current sequence for coupled translation, energy reservation, redistribution, whole-event correction and product credit. Retain generated reactions and their names.
- [x] Make the effective one-pass or redistributing policy explicit in preparation and in the inspection report. Keep the existing routing for old inputs. Adding a public choice is a separate decision requiring compatible semantics. Reject unsafe overrides. Test an unrelated synthesis module being enabled and report any policy change before a run.
- [ ] Reproduce [the 0.5 versus 0.9 fmol counterexample](computational-primitives.md#two-conserving-models-can-disagree) with both reaction orders and both precisions. Include zero and ample supply, small terminal debits, carrier recharge, two competitors and a counted molecule. Verify requested, granted, spent and credited amounts independently.
- **Exit.** No path credits the requested amount when less was granted. The distinct historical results are preserved. Verify a second network using the same executable.

The [host assembly path](../python/physicell/composition/resolution.py) binds references before sweeping parameter combinations. [Reaction laws](../src/simulation/primitives/reactions/kinetics.h), [allocation](../src/simulation/primitives/allocation/requests.h), [membrane exchange](../src/simulation/primitives/transport/membrane.h), [partition](../src/simulation/primitives/inheritance/partition.h), [draws](../src/simulation/primitives/stochastic/draw.h) and [phase timing](../src/simulation/primitives/time/phase_duration.h) share the existing Kokkos dispatch. The host inspector reports configured effects. Actual eligibility still depends on cell state.

### Phase B — Compose large models and close the first real gaps

**B1 · Define module boundaries and scale host preparation.** Depends on A2. Use A3 for policy reporting.

- [x] Reject repeated activation of the same profile in one scope through the common resolver. Preserve intentional reuse in distinct scopes. Check the manifest, inline input and Python API. Report the two declarations before launching a well. Review migration for existing studies that relied on repetition.
- [x] Extend the A0 composition checks to every new module entry point. Require conflict diagnostics to identify both sources, locations, values and the resolved setting path. For a valid replacement, record the previous and effective values in the resolved diff.
- [x] Extend [profile resolution](../python/physicell/study_profiles.py) and [well execution](../python/physicell/study.py) with a model-level composition path usable outside a well. Keep study protocol, cell, compound, conditions and measurements independently editable. Give modules explicit inputs, exported quantities, owned state and configuration dependencies. Reuse the current resolved native YAML as the handoff.
- [x] Allow inline and file-based definitions to resolve to the same model. Resolve shared names once, report cycles in configuration references and distinguish them from legal biological feedback through committed state. Reject conflicting overrides with source locations. Test equal names in two compartments and one shared ATP balance used by two modules.
- [ ] Measure repeated scans in `reaction_inventory_delta` and the profile merge. Prototype indexed lookup if justified. Measure sweep memory separately. The current `itertools.product(profiles, volumes)` caches profile inputs and `list(self.resolve())` retains all cases. Compare that path with bounded batches and an on-disk manifest, preserving validation of every case before launching the first one.
- **Exit.** The analyst changes the same named rate in a small model and a large one. Show a resolved diff, fields, generated terms, memory estimate and unresolved evidence. Run a second compound with the same machinery. A missing parameter must identify the actual incompatible profile.

**B2 · Extract existing membrane transport, then add compartment measures.** Depends on A3 and B1.

- [ ] Repeat the voxel competition case with uniform and clustered cells. Attribute cost to indexing, the shared solve and field updates. Verify one realized transfer per claimant across the same boundary.
- [x] First migrate `resident_membrane` and its callers without changing the membrane equation, shared voxel solve or output. Preserve measured initial concentrations, uptake, efflux, finite carriers and competed uptake. Check active, disabled and zero-flux cases before introducing new compartments.
- [x] Use the [volume counterexample](computational-primitives.md#a-compartment-name-is-not-a-volume) as the trigger for a new capability. Add explicit compartment references to named pools and concentration consumers in Python and YAML. Start with existing whole-cell, nuclear and cytoplasmic measures where they are physically defined. Reject missing, zero, incompatible or ambiguous measures and double ownership. Preserve whole-cell semantics for old inputs.
- [x] Resolve measure selection once in setup. Pass a narrow measure view to the reaction owner. Derive current compartment volume from existing state where possible. A local concentration change must reach its rate law, shared allocation and fate consumer. Preserve amounts when volume alone changes. Use explicit permeabilities in µm/min, areas in µm², volumes in µm³ and committed transfers in fmol.
- **Exit.** At fixed whole-cell volume, doubling the synthetic nucleus from 100 to 200 µm³ with 0.001 fmol gives 0.010 then 0.005 mM locally. Block each direction independently, verify the two pools sum correctly and replay through a division. Reject any implicit rescaling of legacy uptake.

**B3 · Reuse state transitions, time and randomness.** Depends on A3. Add compartmental cases after B2.

- [x] Factor only shared draw keys, phase probabilities, eligibility and partition operations from [random draws](../src/simulation/cell/mechanics/motion/directions.h), [durations](../src/simulation/primitives/time/phase_duration.h) and [production history](../src/simulation/cell/expression/variation.h). Keep specialized state transitions in their existing owners. Do not replace the lifecycle with a generic callback dispatcher.
- [ ] Trace an inherited signal through promoter activity, transcription, translation and daughter response. Test equal final exposure with different histories, zero and certain probabilities, a counted molecule and equal versus empirical partition. Repeat across checkpoint and slot reuse.
- **Exit.** Verify [gene expression](../tests/python/integration/test_gene_expression_run.py) and [mitotic fidelity](../tests/python/integration/test_mitosis_run.py). A failed cleavage leaves one lifetime. A successful division partitions extensive amounts once. Unrelated disabled features do not consume random draws.

**B4 · Join field, contact and population operations.** Depends on B2 and B3.

- [ ] Run the [mechanics comparison](biological-systems/gpu.md#mechanics-and-neighbor-search) before and after the change. Compare both the mechanics step and the whole run. Reject a faster search that misses a neighbor or changes a contact-dependent event.
- [x] Keep field boundary and wet-grid ownership in the field implementation, spatial membership in [bin membership](../src/simulation/spatial/bin_membership.h), persistent relationships in their graph owners and lifecycle changes in [population lifecycle](../src/simulation/population/lifecycle/commit.cpp). Reuse shared transfer, identity or observation contracts where two callers agree.
- [x] In one plate distinguish contact inhibition from ligand depletion at matched starting state. Block secretion, block reception and remove contact separately. Measure position, native wet column, pressure, free ligand, intracellular response, division and loss. Add a second cell type and test two claimants at one boundary.
- **Exit.** The [culture](../tests/python/integration/test_culture_run.py), [geometry](../tests/python/integration/test_well_geometry.py), [reservoir](../tests/python/integration/test_reservoir_run.py) and [multilayer](../tests/python/integration/test_multilayer_run.py) controls close their ledgers under restart and across supported device layouts.

### Phase C — Prove scalability and fill demonstrated gaps

**C1 · Scale the same work.** Collect baseline counters from A0 onward. Optimize only after a measured bottleneck.

- [ ] Repeat the [GPU cases](biological-systems/gpu.md#reference-workloads) with chemistry and mechanics enabled together. Test early and crowded intervals at the target capacity. Report the range where each proposed execution strategy wins and the cost where it loses. Keep the current strategy if the benefit is inconclusive.
- [ ] Compare equal amounts of active biology at 1, 8 and 32 profiles. Vary shared versus private definitions, expression sparsity, common versus rare large cells, active fraction, voxel occupancy and readout density independently. Include zero, one and many cells of the largest type, keeping the definition present for the zero case. Separately omit the definition. Keep unrelated model inputs and capacities fixed.
- [x] At the reference revision [workspace width](../src/simulation/cell/chemistry/allocation.h) is `3 × species + reactions × (counted ? 2 : 1) + additional nucleotide terms` in scalars. [Allocation](../src/simulation/population/storage/column_setup.h) takes the largest width across profiles, switches above 192 scalars and bounds the shared buffer by the lesser of 32 MiB and one sixteenth of reported free device memory. Use **packed** counts. Probe 191, 192 and 193. Record the maximum width, batch size and launches.
- [ ] If mixed workloads regress, compare current batching with grouping by scratch requirement. Include gather, indirect addressing, mapping, divergence and extra launches in the timing. Keep a stable mapping to the original cell slots and random keys. Measure the crossover. Leave the current implementation in place if the alternative cannot recover the cost.
- [ ] Distinguish profile table bytes, mutable bytes per reserved slot, bytes per voxel, edge storage, per-step scratch, setup peak and output size. For example, 1,000 extra dense FP32 columns at 400,000 reserved slots alone require 1.6 GB. Verify actual allocations because aliases and optional columns change the estimate. Avoid same-size storage for every cell solely because one rare profile is large.
- **Exit.** Record capacity, timing and correctness for original, large homogeneous and heterogeneous models. Show the last active reaction, limiting resource and downstream effect. If a model exceeds capacity, return its estimated requirements and fail before stepping.

**C2 · Make the analysis reusable.** Depends on B1. Use the same data in B2–B4 and C1.

- [x] Start with [matched controls](../examples/flat_well/study_controls.py). Resolve reference, closed transport and blocked activation from named changes. Compare parent, metabolite and committed events at identical times, then repeat the applicable changes with palbociclib. Reject an activation override absent from that profile.
- [x] Add one-at-a-time and paired perturbations, then a two-input interaction where the single-input effects vanish. Preserve seed, founder plate and biological replicate as separate dimensions. Record uncertainty bands, unavailable frames and denominators. Reanalyze saved histories without rerunning when the underlying inputs and measurements suffice.
- **Exit.** A researcher can find the effective value and downstream consumer, explain why two identical endpoints differ internally, and reproduce the same case via exported YAML. Keep calibration separate from exploration.

**C3 · Extend only when composition loses an experimental distinction.** Depends on the relevant B slice and a failing test.

Use [the five challenge models](computational-primitives.md#try-to-break-the-proposed-basis) as successive clients. Start with a modification cycle, then two cycles with feedback, then a third module competing for energy. Compare separately authored modules against one explicit reference network. Execute each alone, together, in reversed declaration order where legal and with each disabled. For an order-sensitive model, preserve declared precedence and report it. Carry the test across division and restart. Reuse the same binary when changing the wiring.

Every proposed catalog entry has a decision point below. **Routing an item here does not authorize speculative implementation.** For each item first show the paired case and try the existing mechanism. Close it with a demonstrated composition, an independently verified primitive or a recorded open limitation.

| Owner and prerequisite | Catalog candidates | Trigger for extending the library |
| --- | --- | --- |
| B1 · Identity and linking | ID07, ID08, ID09, X11 | Shared imports, molecular forms, dimensions or feedback ordering remain ambiguous after ordinary profile resolution. |
| A3 and B2 · Reaction semantics and measures | B09, Q06, RX11, RX12 | Identical totals conceal a different allocation, site occupancy, compartment concentration or passive-cycle balance. |
| B2 · Material transport | Q07, T08, T09, T10, T11 | A changing compartment, powered transfer, voltage, osmotic flow or trafficking intervention changes an observable the current law cannot distinguish. |
| B3 · Regulatory and temporal state | R09, R10, R11, R12, G09, G10 | Ratios, truth tables, latency, rolling exposure, message processing or processive occupancy fail the catalog controls. |
| B3 · Inheritance and randomness | Q08, D11, L15, N08, N09 | Explicit representation changes, locus identity, heritable changes or matched random histories are necessary for a measured distinction. |
| B4 · Space and edges | F11, F12, M12, M13, L16 | Prescribed flow, fixed geometry, simple shapes, a static matrix or contact counts lose a relevant spatial difference. |
| C1 · Numerical methods | B10, A09, A10, A11, A12, A13, A14, A15 | Existing updates fail a demonstrated feasibility, convergence, event timing, distribution or cost target. Test an independent small reference before adopting another solver. |
| C1 and C2 · Execution and reuse | X12, X13, X14, X15 | Measured redundant work, scratch inflation, repeat setup or an intervention depending on observed live state blocks an actual experiment. |
| C2 · Experimental analysis | O11, O12, O13 | Local comparisons cannot isolate interaction effects, identify an ambiguous parameter or choose a discriminating observation. |

The [feedback manifest](../examples/flat_well/feedback/model.yaml) composes two modification cycles and a load using one ATP supply. Its native YAML matches an [independent explicit reaction list](../tests/fixtures/wells/feedback-reactions.yaml). The [integration tests](../tests/python/integration/test_feedback.py) check omission, reordering, division and replay. The optional shuttle distinguishes the same cargo at different local volumes. Surface-density regulation, energy ratios, electrical potential, trafficking delays and variable compartment topology still need distinct intervention cases.

**C4 · Integrated acceptance.** Both arms of the [full reference pair](well-progress.md#full-reference-pair) completed with reconciled events and measured ledger residuals on the pre-migration build. The [migration comparison](biological-systems/gpu.md#domain-migration-checks) covers four smaller cases and cross-build checkpoint recovery.

Repeat a small coupled run after each joined capability. Before declaring the architecture successful, run the [unchanged culture procedure](../examples/flat_well/README.md#reproduce-the-integrated-well-test) with a matched control, exposure, wash, measured outputs and checkpoint. Reconcile lineages and physical ledgers. Repeat the affected feature interactions with a different cell profile and compound. Scale to the [full-well design](flat-well-assay-plan.md#5-verify-reuse-and-assay-scale-execution) only after memory and output preflight. A 25,000-cell short probe does not cover the full 120-hour experiment. Keep numerical conformance, transfer to another configuration and agreement with measurements as distinct claims.

- [ ] Apply the [GPU release check](biological-systems/gpu.md#release-evidence) to the complete paired protocol. Include the late, crowded interval, representative saves and restart. Record any hardware, size or duration still untested.

## 5. What every implementation change must prove

| Gate | Required evidence |
| --- | --- |
| [Directory and composition boundaries](#a0--enforce-directory-and-composition-boundaries-in-ci) | `make check-boundaries` passes locally and in host CI. Cover new dependency rules and composition paths with both permitted and forbidden cases. |
| Model inputs | Two settings with the same executable, explicit override, inherited and disabled behavior, invalid combination, Python and direct YAML. A public change includes a documented migration. |
| Numerical meaning | Independent calculation, depleted and excess supply, zero and boundary cases, eligible states, time and space refinement where relevant. Check individual products alongside totals. |
| Live state | Document the sole writer, when consumers read, units and all lifecycle transitions. Exercise seeding, insertion, daughter split, relocation, type change, ingestion or fusion where supported, death, removal, slot reuse and restore. Reject unsupported combinations before launch. |
| Compatibility | Same inputs and unchanged arithmetic should retain the same scientific payloads, stable IDs, ordering and checkpoint behavior under identical build conditions. Compare changed numerical methods under predeclared tolerances and separate stochastic distribution tests. Preserve [input fingerprint checks](../src/engine/run.cpp) and [archive ordering](../src/simulation/population/output/restart/checkpoint.cpp). |
| Performance | Apply the [GPU comparison rules](biological-systems/gpu.md#how-to-decide) to the affected workloads. Investigate median regressions above 2% in the loop or 3% in full process time. Report spread, phase costs and capacity. Check output off and on, startup and incremental build time separately. |
| Portability | Host math first. Then production Kokkos execution on one backend, followed by CUDA and SYCL with affected precision and peer cases. Keep device-specific code behind the current adapters. Record unsupported cases explicitly. |
| Evidence | Record revision, model and plate hashes, device, compiler flags, precision, seed, output directory, test result and unresolved limitations per slice. Reopen a failure in the original integrated configuration before proceeding. |

The current execution contract is insertion, due medium and boundary work, plate and transport work, intracellular substeps, then due phenotype and mechanics work. Preserve the order inside each owner, including extracellular half reactions around cell exchange. Do not fuse across resource commitments, observable time levels or random draws without proving equivalence. Snapshot writers read captured state.

### A0 · Enforce directory and composition boundaries in CI

- [x] Add a host-only `make check-boundaries` target and run it as a required step of [host-linux](../.github/workflows/ci.yml) on every pull request. Run the same command locally. It must fail on a violation in the checkout, a missed violation in a negative fixture or a rejected valid fixture. Keep these checks independent of GPU availability and out of the simulation loop.
- [x] **C++ dependencies.** Add `scripts/check_boundaries.py` to enforce the [native dependency rules](biological-systems/native.md#dependency-rules). Resolve project includes from headers and translation units using the including directory and build include roots. Check the full graph so a change in a shared header cannot bypass a rule. Print the offending include chain with file and line locations and the rule it violates. Record existing exceptions by exact edge, owner and reason. Reject new violations and stale exceptions. Allow no exceptions for new primitives.
- [x] **Study composition.** Exercise the production [profile resolver](../python/physicell/study_profiles.py) through file-based YAML and Python `with_profile()` in [the study tests](../tests/python/api/test_well_study.py). A conflicting write must fail before any well starts unless the incoming profile explicitly declares the replacement. Reject unused replacement paths and incompatible parameter units. Preserve the existing distinction between omission and an explicit disable. Run the checks on tracked study fixtures, including the [inline and split pilot](biological-systems/studies.md#a-tested-file-layout).

| Regression to prevent | Must pass | Must fail |
| --- | --- | --- |
| A primitive acquires resident state | A regulation header uses precision and host/device annotations. A population pass consumes the primitive. | The primitive includes `simulation/population/storage/chemistry/resident.h` directly, through a relative path or through a helper. Verify the diagnostic names the entire chain. |
| File order silently changes a setting | The [oxygen overlay](biological-systems/studies.md#trace-a-value-across-files) declares its exact `replaces` path. Deselecting the file restores the base value in both wells. | Keep both values and remove only the declaration. Assert resolution fails at the oxygen diffusion coefficient path and the launch count stays zero. |

## 6. First pull request

Start with **A0 and A1 only**, split into characterization and extraction commits. The first review should make the chemistry response reusable while leaving every experiment intact.

1. Freeze the existing regulator outputs, host sizes and representative timings. Add the two-activator contrast, a disabled control and a mixed-profile canary. Land the [A0 CI checks](#a0--enforce-directory-and-composition-boundaries-in-ci) before extracting production code.
2. Follow the [file order for the first extraction](biological-systems/native.md#first-extraction-in-file-order). Extract the response math. Keep the existing packed regulator shape until a change earns its cost. Migrate both reaction and capacity consumers and eliminate duplicated evaluation.
3. Run host, Python and native checks. Attach paired GPU results for the affected cases and the A0 mechanics baseline. Resolve unexplained regressions before taking on identifiers and ownership.

Run the starting checks from the repository root with matching builds. Run the final command on a compatible node with the native CLI.

```bash
make check-boundaries
make check-molecular PRECISION=fp32
make check-molecular PRECISION=fp64
python3 -m pytest -q tests/python/api/test_{intracellular_chemistry,protein_synthesis,well_study}.py \
  tests/python/tools/test_study_config.py
python3 -m pytest -q --require-gpu \
  tests/python/integration/test_{intracellular_chemistry_run,protein_synthesis_run,culture_run,well_workloads}.py
```

Use the existing [backend checks](../make/tests.mk) for broader verification. Do not mix pre-existing documentation drafts, new equations, config syntax redesign or a bulk symbol rename into the first extraction.

## 7. Reproduce the preparation probe

This Bash example uses synthetic values and a temporary directory. It recreates the paired pilot using a minimal local concentration table. The generated exposure label differs from the historical run. Counts should agree at the reference revision. The additional chain exists only to measure preparation work. This does not call the native CLI.

```bash
set -eu
export PYTHONPATH=python
export PYTHONDONTWRITEBYTECODE=1
WORK=$(mktemp -d)
printf 'Gemcitabine,0,10\n' > "$WORK/concentrations.csv"
python3 examples/flat_well/culture_study.py "$WORK" "$WORK/frozen" \
  --size pilot --replicate 1 --well R1-T2 --drug Gemcitabine \
  --program response --condition medium
python3 - "$WORK/frozen/study.yaml" <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys
import yaml
from physicell.study import WellStudy

print("added lines species reactions read_s resolve_s validate_export_s")
def run(path, count):
    with TemporaryDirectory() as folder:
        overlay = Path(folder) / "scale.yaml"
        if count:
            names = [f"probe_{i}" for i in range(count + 1)]
            network = {
                "species": [dict(name=n, initial_fmol=int(i == 0), inventory={"probe": 1})
                            for i, n in enumerate(names)],
                "reactions": [dict(name=f"move_{i}", law="first_order", rate=0.01,
                                   driver=a, reactants={a: 1}, products={b: 1})
                              for i, (a, b) in enumerate(zip(names, names[1:]))],
            }
            evidence = dict(status="synthetic", source="Generated scaling fixture",
                            condition="Independent conserved chain", method="First order",
                            uncertainty="No biological interpretation", conversion="fmol and 1/min")
            cell = dict(name="epithelial", phenotype=dict(intracellular_chemistry=network))
            overlay.write_text(yaml.safe_dump(dict(name="scale", revision="1", evidence=evidence,
                                                  settings=dict(cell_definitions=[cell]))))
        t0 = perf_counter()
        study = WellStudy.from_yaml(path)
        if count:
            study = study.with_profile(overlay)
        t1 = perf_counter()
        cases = list(study.resolve())
        t2 = perf_counter()
        output = []
        for case in cases:
            case.model.validate()
            output.append(case.model.to_yaml())
        t3 = perf_counter()
        assert len(output) == 2
        for text in output:
            profile = yaml.safe_load(text)["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
            if count:
                last = next(r for r in profile["reactions"] if r["name"] == f"move_{count-1}")
                assert list(last["products"]) == [names[-1]]
        print(count, len(output[0].splitlines()), len(profile["species"]), len(profile["reactions"]),
              round(t1-t0, 3), round(t2-t1, 3), round(t3-t2, 3))

for n in (0, 256, 1024):
    run(Path(sys.argv[1]), n)
PY
```
