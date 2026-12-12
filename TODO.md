# TODO

The standalone CUDA port covers the supported 3D timestep. This list tracks the remaining scientific validation, model coverage, and scaling work. Use the [removal ledger](REMOVALS.md) for recovery paths, the [current storage breakdown](docs/gpu-space-decisions.md#current-slab-build) for device allocations, and the [CUDA validation record](#cuda-validation-record) for historical test results.

## 1. Check scientific behavior against the reference

- [ ] **Run a preregistered multi-seed comparison on a representative growing model.** Use a supported 3D model with motility, cell division and death, and an active extracellular rule. Pin the upstream version, preserve initial state and observable definitions, and set comparison margins before looking at the results. Archive seed-level outputs and report intervals for population by type, spatial structure, and a field observable across the run. Label synthetic pilot evidence separately. The [spheroid fixture](examples/spheroid/README.md) already compares seed ensembles against an older CPU fork with synthetic inputs.
- [ ] **Measure throughput on that same workload.** Report simulated minutes per wall-clock second with and without its intended snapshot cadence. Show setup, loop, and output time, starting and ending cells, hardware, and memory. Archive configs and raw logs. Keep the 90M capacity fixture as a separate case.
- [ ] **Reproduce the original 2D setup on matched inputs.** The original default used 2D diffusion and motility over 7,200 simulated minutes. The current bundled 0.5-minute 3D smoke test uses different starting cells. Restore CUDA 2D diffusion and planar mechanics for this comparison. Match the field and motion dimensions, initial state, rules, timestep schedule, and duration. Compare 2D, planar cells with a 3D field, and fully 3D only when the scientific question calls for those variants.
- [ ] **Audit when cells observe changes.** Compare the first diffusion and secretion step, coefficient refresh after a rate or volume change, update order within a voxel, the ordering of rules, phenotype and mechanics, and the final time and snapshot stamps. Exercise voxel crossings and out-of-domain cells. Verify that combining passes or dropping caches preserved the behavior expected by these tests.
- [ ] **Measure the effect of the new random streams.** CUDA seeds generated positions and orientations on-device and changes how later draws are assigned. Compare fixed initial states first, then compare the generated distributions independently. Run a multi-seed ensemble with motility and spontaneous events enabled. Set tolerances before running for outcomes such as cell counts by type, event rates, spatial distributions, and integrated cytokine. The [three-seed comparison](#cuda-validation-record) saw up to 20.5% difference in integrated cytokine and motivates a larger check.
- [ ] **Measure the effect of interaction ordering.** CUDA proposes events before applying them and gives contested ingestion and fusion claims cell-ID priority. Compare with the old per-cell loop on shared targets, chains of interacting cells, attacks that continue across steps, and cells that divide or disappear while attached. Permute IDs while keeping geometry and types fixed to see whether the winner policy biases outcomes. Check volume, nuclei, damage, conserved custom data, and both endpoints of each attachment after events.
- [ ] **Audit shared and omitted state.** Recheck which quantities are immutable by type, which vary by cell, and which are derived or written only to output. Cover transitions that can change that distinction, including death, rupture, fusion, transformation, and asymmetric division. Check per-cell overrides, custom schemas and conserved flags, motion history, absolute rupture thresholds, and fields read by output consumers. Keep FP64 as the reference for any future precision change.

### CUDA validation record

After the engine refactor, ARC job `11669757` passed CUDA integration and snapshot parity against the pre-refactor executable. The [engine architecture](docs/engine-architecture.md) describes the timestep and snapshot rules covered by the comparison. See the [90M smoke result](docs/scale-benchmark.md#active-benchmark-results) for the snapshots-off run.

ARC job `11664809` passed the native integration suite and standalone resident fixtures on one A100-SXM4-80GB. The deterministic CPU comparison disabled motility and spontaneous division. The field matched exactly, the maximum absolute cell-value difference was `6.66e-16`, and neighbor order and forced removal order matched. Separate fixtures exercised division, asymmetric division, conserved custom variables, apoptosis, removal, fusion, phagocytosis, springs, ongoing attacks, and type transformations.

In a snapshots-off fixture, 948 starting cells and 393,216 voxels advanced 6.21 simulated minutes. The one-thread CPU build took 12.515 s in the loop and 14.27 s end to end. The resident A100 build took 0.476 s and 3.13 s. CPU and CUDA finished with 951 and 950 cells, respectively. Peak host RSS was 399 MiB on CPU and 580 MiB with CUDA. Nsight recorded 32.35 MiB of peak CUDA-tracked allocations, 17,745,932 bytes uploaded at startup, zero copies during timesteps, and a 20-byte final population summary. Summed kernel times were 415.6 ms for diffusion, 15.0 ms for force and motility, 4.0 ms for secretion, and about 3.2 ms for linked-bin updates and motion.

CUDA draws use the seed, phase epoch, stable cell ID, and draw purpose. The OpenMP reference uses a different stream. With motility enabled, seeds 5, 23, and 101 ended at 48 cells on both backends. Seed 101 showed the largest integrated cytokine difference, 20.5% of the larger total. The field matched exactly when seed 101 ran for the same duration with motility disabled. See the [scale benchmark](docs/scale-benchmark.md#force-and-position-integration-in-one-pass) for the later GPU snapshot parity and 90M results.

## 2. Specify the original scientific model after the numerical baseline

- [ ] **Freeze the reference.** Use the imported Dante implementation at `3e222d2` for the original model and the runnable CPU build at `44570c1` for the existing 3D parity fixture. Record the code, XML, CSV rules, initial state, seeds, solver settings, and outputs for each comparison. Dante’s default XML points to an experiment-generated `ic_000055.csv` outside the imported tree. Recover it if available. Otherwise label the matched-input fixture as a reconstruction and record the substitution.
- [ ] **Translate the paper’s enforceable model rules into TLA+ checks.** Inventory every claim in the [PhysiCell paper and its supplement](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1005991) that can become a software check. Map each claim to its source section or equation, applicable configuration, and a TLA+ invariant, transition rule, or trace property where practical. Cover phase scheduling and state visibility, contact eligibility, lifecycle transitions, lineage, and conserved quantities. Give continuous equations and stochastic rates numerical or statistical reference checks where a bounded TLA+ abstraction cannot establish accuracy. Record ambiguities and disagreements between the paper and code, including diffusion versus secretion order, before choosing a reference. Use the checks on historical CPU and current CUDA traces. Keep storage layout and traversal order out of the scientific spec unless the model explicitly requires them.
- [ ] **Model-check small, concrete scenarios.** Use a few cells and voxels and supply stochastic choices as nondeterministic inputs. Check when a rule sees a changed concentration or secretion rate, which cells can divide or be removed, how daughters inherit state, what happens when multiple cells claim the same target, and when attachments disappear. Check that division or ingestion accounts for quantities marked conserved and that the substrate budget accounts for sources, sinks, decay, and boundary flux. Use the historical CPU and CUDA traces to check the same scenarios against the spec. Record each divergence as a bug, an agreed model change, or an open question.
- [ ] **Validate the numerical and biological assumptions separately.** TLA+ can check the permitted events and their ordering. Compare diffusion and mechanics against numerical reference cases and check sensitivity to timestep and voxel spacing. For the chosen tissue model, cite the evidence for the rules and parameters, then compare predictions to measurements where available. For a pancreatic islet, examples include a measured hormone response over time or changes associated with cell arrangement and proximity to vessels.

## 3. Decide which removed capabilities a target model needs

- [ ] **Inventory field and cell-model gaps.** Check fixed-concentration boundaries, intracellular substrate tracking and transfer, more than eight substrates, additional live-cycle models such as Ki-67, legacy division orientation, per-cell uptake/export/mechanics overrides, and custom schemas that differ by type. Review the retired spectral, 1D, and explicit diffusion solvers if a reference experiment depends on them.
- [ ] **Inventory rule and extension gaps.** Verify the supported CBHG v3 rule subset and reject unsupported inputs or targets with useful diagnostics. Review pressure, contacts, custom data, and other signals or targets as needed. Identify models that require custom contact, phenotype, mechanics, or dosing callbacks, or intracellular work from PhysiBoSS, dFBA, or RoadRunner. Capture the smallest reference fixture for each capability we decide to restore.
- [ ] **Check published models before selecting the equivalence workload.** The rules paper’s hypoxia example runs in 2D and uses pressure-controlled cycle entry. Its tumor–immune example also uses damage and contact signals and rules that regulate attack. These require model capabilities beyond the current resident rule evaluator. Keep these rules in any comparison that claims to reproduce those models. [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC13012569/) · [Published model inputs and rule tables](https://github.com/PhysiCell-Models/grammar_samples)
- [ ] **Decide whether the target model needs PhysiMeSS.** Determine whether extracellular matrix fiber orientation, cell–fiber forces, or remodeling affect the intended outcomes. If needed, start with a small CPU fixture and use it to decide how fibers should be stored, indexed, and assigned to GPU partitions. See `3e222d2:addons/PhysiMeSS/README.md`.
- [ ] **Review workflow compatibility.** The [Python bindings](docs/python-bindings.md) cover full runs and saved data. Check who needs a CPU-only runner, PhysiGym or interactive Python stepping, repeated in-process episodes, old rule CSV formats and rule exports, legacy reports and MultiCellDS readers, in-engine SVG or POV-Ray, or the retired project and experiment scripts. Preserve the historical build and recover specific entry points when a reproduced experiment depends on them.

## 4. Inspect memory and scale under realistic workloads

- [ ] **Measure the remaining host RAM peaks.** Generated-only populations seed directly in VRAM. Profile CSV and initial-parameter distributions, snapshots, and setup separately. Measure anonymous host RAM, file-backed RAM, peak VRAM, and actual bytes written. Evaluate bounded staging for the file-backed paths and check that it preserves accepted input and output.
- [ ] **Check snapshot compatibility and cost.** Check labels, units, IDs, timestamps, and cell and spring graphs against a pinned CUDA reference. Confirm that diagnostics and downstream scripts work with JSON manifests. Measure snapshot cadence, formatting, and readback separately. If resumable checkpoints are needed, define the state required for a restart and test a stop-and-resume against an uninterrupted run.
- [ ] **Exercise capacity and index limits.** Drive population growth, high-degree spring and attack graphs, dense voxel occupancy, repeated allocation and deletion, and long-lived ID creation. Verify failure diagnostics and state at capacity exhaustion. Account for reserved slots, optional features, contacts, and scratch separately when reporting VRAM. Audit 32-bit IDs, indices, and counters before designing a global population that exceeds their range.
- [ ] **Profile the representative workload.** Use the rule-driven benchmark from section 1. Measure ordered commits, voxel maintenance, allocation, and launch overhead with the intended populations and outputs.
- [ ] **Define the multi-GPU correctness checks before scaling out.** Specify the interaction and diffusion behavior across partitions, when cells migrate between owners, how stable IDs and links survive migration, and how random draws depend on partitioning.
- [ ] **Implement spatial partitioning and distributed diffusion.** Compare one- and multi-GPU runs using the same scientific checks. Measure communication and memory at partition boundaries.

### Single-GPU optimization targets

Use the [GPU performance hill-climb plan](docs/gpu-hillclimb.md) for the 90M live-cell, 90M-slot workload and acceptance checks. Choose experiments from the latest time and allocation breakdown. Compare competing prototypes before adopting a new architecture. Judge changes against the configured model and use legacy parity for changes that claim to preserve the existing numerical method.

- [x] **Measure GPU time by phase at 90M.** ARC job `11665825` traced the original build at 90M and 135M slots with snapshots off. Use the [current 90M-slot timing](docs/scale-benchmark.md#active-benchmark-results) for end-to-end comparisons.
- [x] **Use fine bins and spatial work assignment for compact mechanics.** Both 90M fixtures ran fastest at 10 µm with threads assigned in bin order. This is the automatic choice for compatible models. The shared-memory sorted-row cache was slower than spatial dispatch alone. [Spatial dispatch benchmark](docs/scale-benchmark.md#spatial-work-assignment)
- [ ] **Profile the current slab build.** Break down force evaluation and movement, window staging, indexing, and secretion. Count candidate and accepted pairs before comparing tighter bin rejection or geometric tiles. Include peak VRAM and contact coverage. Seek hardware counters where permitted before attributing the cost to stalls or arithmetic.
- [ ] **Measure secretion memory traffic.** Compare narrower data access and time it with the full secretion step on the current layout.
- [ ] **Reduce peak VRAM at 90M.** Account for fields, indexes, scratch, and reserved slots. Use measured savings to decide when to increase the population and how large a run to try.
- [x] **Dispatch secretion by voxel and substrate.** The compact index reduced the logical launch from 450M to about 19M threads per diffusion step on the 90M fixture. The voxel recurrence keeps dense-row order. Bitwise field checks cover shared and empty voxels and population changes. [Compact secretion comparison](docs/scale-benchmark.md#compact-secretion-membership)
- [x] **Remove serial secretion rebinning.** Stable radix builds the secretion ranges and shares key and sort scratch with compact mechanics. Both compact paths passed the linked comparison after voxel crossings. [Resident timestep](src/cuda/resident_cells.cuh)
- [ ] **Profile ordered mechanics with contacts enabled.** The mechanics list remains for order-sensitive contact events and automated springs. Measure its rebin cost on an event-enabled workload and compare ordered parallel commits with an explicitly specified event selection rule. Validate any alternative secretion solver against the configured transport model.
- [ ] **Remove a full-field permutation from diffusion.** Permute directly from the Y layout to the Z layout between the sweeps. Keep the Thomas solver and final field layout. Check field parity on asymmetric grids and with a mix of diffusing and non-diffusing substrates. [Diffusion passes](src/cuda/detail/runtime_cuda_backend.cuh#L1193)
- [ ] **Reduce VRAM and work tied to reserved slots.** The fixed-population comparison below isolates the cost of the 45M spare slots. For growing populations, size scratch and phase work by active cells or events where possible. Test growth, slot reuse, and capacity exhaustion before changing the allocation policy. [Scratch allocations](src/cuda/detail/resident_population.cuh#L189)

### CUDA time and memory audit

#### 90M benchmark baseline

The matched workload starts and finishes with 90M cells, uses five substrates, and advances 7.2 simulated seconds with snapshots disabled. The CUDA runs reserve 90M slots. Both use one A100-SXM4-80GB. CUDA times are medians of five runs per build.

| Metric | Upstream CPU | CUDA baseline from PR #1 | Rolling-slab CUDA in PR #2 |
|---|---:|---:|---:|
| Hardware | 12 Xeon Gold 6132 cores | 1 A100-SXM4-80GB | 1 A100-SXM4-80GB |
| Simulation loop | 2,386.57 s | 1.046 s | 0.949 s |
| End-to-end wall time | 3,088.87 s | 2.044 s | 1.858 s |
| Peak host RSS | 453.99 GiB | 203 MiB | 204 MiB |
| Peak sampled VRAM | 0 | 28.65 GiB | 20.61 GiB |

The CPU baseline used 12 OpenMP threads and serial secretion to preserve update order within each voxel. Setup took 670.03 s. The rolling-slab CUDA build was about 1,660× faster end to end against that measured CPU baseline. [CPU setup and logs](docs/benchmarks/upstream-cpu/README.md) · [Rolling-slab runs and allocation breakdown](https://github.com/matthewpeterkort/PhysiCell/blob/d1a116137e7e09423dfe3e94b4969e1978f6b702/docs/gpu-space-decisions.md#current-slab-build)

ARC job `11669757` repeated the 90M fixture after the engine refactor. This single smoke run took 0.949 s in the simulation loop and logged three mechanics passes of 30 slab windows each. The field counters recorded zero concentration transfers. [Engine smoke run](https://github.com/matthewpeterkort/PhysiCell/blob/d1a116137e7e09423dfe3e94b4969e1978f6b702/docs/scale-benchmark.md#active-benchmark-results)

#### Historical 135M-slot trace

| Phase | Time in the trace |
|---|---:|
| Mechanics, including motility and pair traversal | 8.196 s |
| Ordered moved-bin commit | 3.575 s |
| Secretion and uptake | 0.518 s |
| Diffusion sweeps, permutations, and decay | 0.082 s |
| Position integration | 0.180 s |
| Mechanics packing | 0.111 s |
| Phenotype updates | 0.095 s |
| Moved-row selection | 0.046 s |
| Remaining loop time, including launch gaps | 0.077 s |
| Device seeding and initial bin ordering, outside the loop | 0.527 s |

Mechanics and moved-bin commits account for about 91% of the 12.88 s loop in the 135M-slot trace. Halving both would save about 5.9 s if other work costs the same. The trace gives lower priority to diffusion, CUDA Graphs, and launch-count reductions for this workload. Springs, attacks, division, and snapshots require separate traces. The ARC reports are in `~/physicell-gpu-design.86YAWi`.

| Reserved slots for the same 90M cells | Peak device allocations tracked by Nsight | Loop time |
|---|---:|---:|
| 135M | 77.02 GiB | 12.880 s |
| 90M | 51.71 GiB | 12.862 s |

Removing 45M unused slots saved 25.31 GiB of tracked allocations, about 604 bytes per unused slot. Both runs completed with 90M cells. This comparison uses the Nsight allocation timeline, which excludes the untracked overhead included in the NVML peak in the benchmark documentation.

#### Dispatch and data layout

| Secretion design | Logical threads per step on the 90M grid | Tradeoff |
|---|---:|---|
| Historical slot-head dispatch | 450.0M at 90M slots | Scans slots to find the head of each voxel. No separate occupied-voxel index. |
| Current all-voxel dispatch | 19.0M | Uses compact row ranges. Empty voxels exit early. |
| Dispatch over occupied voxels | 19.0M at near-full occupancy, 1.9M at 10% occupancy | Requires maintaining the occupied-voxel list as cells move. A compact 32-bit list costs up to 14.5 MiB before scratch on this grid. |

Three CPU prototypes produced bitwise-equal FP64 fields for dense, sparse, and skewed membership, including moves and invalid rows. The CUDA build adopted all-voxel dispatch with the ordered recurrence. Measure the cost of maintaining an occupied-voxel list on sparse tissue layouts before changing that dispatch.

For mechanics, compare candidate filtering and rebin costs together. A 5,184-cell host geometry prototype at 24 cells per voxel reproduced the same 9,814 ordered directed contacts with three designs. The current coarse-bin traversal tested 356,328 candidate distances. An X-sorted range per bin tested 134,402. Splitting bins into eight sub-bins and testing their bounds first took 105,421, about 70% fewer candidates. These are work counts for uniform fixed-radius geometry. GPU timings must include index maintenance, order-preserving merges, and variable radii.

- [ ] **Reduce secretion work after fixing dispatch.** Skip known identity cell–substrate updates using type defaults and explicit handling for rule or per-cell overrides. Compare per-substrate lanes with a warp cooperatively loading the ordered cell rows in a voxel. Keep the original FP64 recurrence as the reference. Composing updates as affine transforms can expose more parallelism in dense voxels and changes rounding, so benchmark and validate it separately. [Secretion arithmetic](src/cuda/detail/resident_operations.cuh#L44)
- [x] **Shrink mechanics scratch before changing precision.** The historical 48 B input and 24 B velocity redesign saved 88 B per slot. Compact spatial mechanics now uses a 16 B force record and fuses movement into the force kernel. [Resident layout](src/cuda/resident_cells.cuh)
- [x] **Compare smaller and spatially ordered mechanics inputs.** The 24 B force record can read strengths from type data and capture IDs only for snapshots. Gathering compact geometry in bin order with precomputed type-pair strengths cut the loop to 1.095 s at the control's peak VRAM. A 24 B record in cell order saved 2.01 GiB and took 1.364 s. [Geometry comparisons](docs/scale-benchmark.md#spatial-geometry-and-particle-simulation-techniques)
- [x] **Eliminate the transient force output in compact spatial mechanics.** Fused movement saved 24 B per slot. It added 55 ms relative to separate motion on the saved 90M fixture and 45 ms on the denser fixture. [Force and motion comparison](docs/scale-benchmark.md#force-and-position-integration-in-one-pass)
- [x] **Share secretion and death rates.** Keep type defaults in the type table and allocate FP64 columns for rates changed by rules or initial overrides. The baseline record drops from 384 B to 304 B. [Resident cell layout](src/cuda/resident_cells.h#L77)
- [ ] **Compare phase-oriented and spatially tiled layouts.** Prototype splitting the remaining cell fields by phase or packing nearby cells together. Benchmark bytes read per accepted contact and per phenotype update. Audit volume rates against overrides, death transitions, and type changes. Prefer lossless storage changes before testing reduced precision.
- [ ] **Remove repeated geometry work.** Measure the per-cell reach atomic and repeated neighbor loads on the current fine grid. Compare batching reach updates by voxel and precomputing eligible type-pair force factors. Cache gradients only if repeated reads by nearby motile cells pay for a field-sized cache. Check boundary coverage, contact sets, and forces against the reference. [Pair traversal](src/cuda/detail/runtime_common.cuh#L675)
- [ ] **Optimize diffusion beyond the extra permutation.** Compare coalesced layouts, tiled permutations, and a batched tridiagonal kernel. Measure DRAM throughput and lane utilization at short and long axis lengths. Evaluate inverse denominators or parallel line solvers separately because they change operation order. Keep boundary flux and diffusion error checks with any solver change. [Tridiagonal sweep](src/cuda/detail/runtime_cuda_backend.cuh#L1123)

#### Next VRAM targets

The [GPU space decision record](docs/gpu-space-decisions.md) reports the 90M experiments. Use the [hill-climb protocol](docs/gpu-hillclimb.md#measure-the-candidates) to compare layout changes.

Estimates use the saved 90M-slot fixture unless the target concerns another workload. Keep configured behaviors and snapshot values observable. Store an override where a cell genuinely differs from its type, and test replacements against the FP64 reference before changing defaults.

- [x] **Share transient index buffers.** Mechanics reuses the two radix row buffers after secretion consumes them. Snapshots retain the pre-move index when they need it.
- [x] **Share phenotype coefficients by profile.** Move 48 B of FP64 coefficients to two tables with 32-bit profile IDs. Keep distinct imported values and select profiles through transformation, death, and lysis.
- [x] **Allocate pressure and orientation by use.** Snapshots retain both fields. Division retains orientation even with snapshots disabled.
- [x] **Shrink the fine-grid reach bounds.** Share an outward-rounded FP32 bound across eight bins and keep FP64 contact and force calculations.
- [x] **Skip empty attachment storage and unnecessary growth reserve.** Allocate adjacency when models can attach. Size slots to the initial population when division is unavailable, with a 64-slot floor. Preserve explicit slot limits.
- [x] **Stage force inputs in the slab window.** Share the existing radix allocation with two position windows and one force record window. Retain the full geometry path for overflow and contact capture. [A100 results and parity checks](docs/gpu-space-decisions.md#current-slab-build)
- [ ] **Derive compact mechanics voxels and compare scratch sharing.** Recomputing mechanics membership from FP64 positions could save up to 4 B per slot, about 0.34 GiB at 90M. Check voxel crossings, domain exits, and ordered-path membership. Reusing scratch for the diffusion permutation buffer could save about 145 MiB. Check its lifetime through slab fallback and snapshot capture.
- [ ] **Revisit optional rupture, motility, and custom state with phase-specific storage.** Preserve the absolute threshold across phase entry and division, motility history across redraws, and conserved custom state through population events. Compare sparse and dense columns at representative occupancy.
- [ ] **Size active attachment storage by actual edges.** The layout probe measured compact traversal on sparse and dense graphs. Test a mutable edge pool and compact proposals with endpoint cleanup, attachment limits, and order-preserving traversal under churn.
- [ ] **Grow dividing populations in chunks.** The allocator probe reduced the high-water mark of growing storage. Combine it with direct indexing and sorting, then validate daughter placement, stable IDs, slot reuse, and configured capacity exhaustion at scale.

#### Events, startup, and output

- [ ] **Make rare events cost roughly what they touch.** Compact actual division and removal flags in parallel before the ordered commit. The no-event guard already avoids the population scan when nothing happens. For attacks, replace the full-population search per removal with a verified reverse index or one batched pass. For springs and interactions, compare compact proposal queues with the current serial spring pass and capacity-wide interaction sort. Resolve independent groups in parallel only after testing shared targets, chains, attachment limits, and event ordering. Measure these workloads with events enabled. [Population commit](src/cuda/detail/resident_operations.cuh#L487) · [Springs](src/cuda/detail/resident_operations.cuh#L1212) · [Interaction sort](src/cuda/detail/resident_timestep.cuh#L129)
- [ ] **Compare sparse event and spring storage.** Size transient event storage by proposals and persistent spring storage by actual edges on sparse workloads. Compare against per-row slots under high degree and rapid churn. Keep symmetry, attachment order, stable identity through compaction, and clear overflow diagnostics. [Allocations](src/cuda/detail/resident_population.cuh#L444)
- [x] **Measure startup and move mechanics stencil construction to CUDA.** The generated population path skips the host mechanics mesh and topology buffers. See the [startup breakdown](docs/scale-benchmark.md#shared-cell-rates-and-startup).
- [x] **Use implicit host voxel geometry and initialize uniform fields on CUDA.** The 90M run no longer materializes host voxel objects or stages a uniform concentration array for upload. [Field startup comparison](docs/scale-benchmark.md#implicit-host-geometry-and-cuda-field-initialization)
- [x] **Remove duplicate seed and import work.** Generated cells leave reach bounds to the first mechanics pass. Field import detects duplicate rows with one bit per voxel instead of scanning previously seen rows.
- [ ] **Bound file-backed initialization.** Stream CSV and MATLAB fields without a full host concentration staging array. Keep voxel placement, duplicate checks, and initial snapshots. For ordered mechanics, compare atomic insertion and per-voxel ordering with stable local scatters or a segmented rebuild. Keep seed replay and voxel order.
- [ ] **Bound snapshot memory and transfer volume.** Compare tiled cell readback and device-side contact prefix sums with the full-population downloads and host offset build. Preserve the last completed mechanics graph across phenotype-only steps. Measure the cost of keeping that state every mechanics step and evaluate retaining a compact graph or the minimum inputs needed to reconstruct it. Include pinned staging and overlapped writes only where the transfer and disk timings justify them. [Snapshot path](src/cuda/detail/resident_operations.cuh#L443)
- [ ] **Test launch and phase fusion after the profile.** Evaluate CUDA Graph replay when short kernels leave device gaps. Compare fusion only for stages with compatible dependencies. Mechanics still needs old positions while computing forces, so a fused force-and-position pass needs a stable read view. Include mixed configurations with rules, births, deaths, springs, and snapshots in the comparison.
