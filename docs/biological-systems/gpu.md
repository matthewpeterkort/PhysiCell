# GPU execution and scalability checks

[Engine architecture](../engine-architecture.md#where-to-change-the-code) · [Open acceptance work](../TODO.md) · [Timing decisions](#how-to-decide)

Use these checks to decide whether a change preserves the cost of an existing experiment and whether a larger experiment fits. The source identifies risks. A device trace and matched timings establish which ones matter.

## Run the first comparisons

Use the test environment from the checkout root. Keep a reference CLI built from `c4f8ce4` at `build/reference/project_gpu` and a candidate at `./project_gpu`. Use the same toolchain and target for both. Set a fresh output directory for each comparison.

```sh
export PYTHONPATH="$PWD/python:$PWD/tests/python"
make check-boundaries
make check-molecular
python3 -m pytest -q --require-gpu tests/python/integration/test_well_workloads.py
python3 tests/python/compare_well_runs.py build/reference/project_gpu ./project_gpu build/well-pair
python3 tests/python/well_workloads.py build/large active --reactions 4096
./project_gpu build/large/model.yaml --run-dir build/large/native --capacity 1024 --snapshots on --snapshot-format compact
```

The [generator](../../tests/python/well_workloads.py) uses the editable synthetic recipe in [`records.workload`](../../tests/fixtures/wells/experiment.yaml). Use `chain --seed-last` to fund the terminal conversion directly. Use `mixed --large-cells 0` to keep an unused definition and `off` to omit chemistry. The [integration cases](../../tests/python/integration/test_well_workloads.py) verify material, contacts, movement and growth. The [comparison script](../../tests/python/compare_well_runs.py) alternates both builds and records each run in `runs.jsonl`. Pair zero warms up the builds. Each remaining pair contributes to the median and range.

The script compares cell counts and elapsed simulated time on every run. With saves enabled it also checks the binary, matrix and CSV payloads. The native timer includes final drain and teardown. The process timer includes startup. Profile separately to attribute phase costs. These measurements leave full-scale capacity, late crowding and cross-device scaling open.

## Reference workloads

Freeze the cases before comparing builds. Keep small deterministic inputs under `tests/fixtures/wells/` and generate the large inputs from tracked recipes. Extend the [storage cases](../../tests/python/storage_cases.py) where they already exercise the required path. Save the command, resolved YAML, plate hash, seed, revision, build flags, backend, device, precision, slot width, capacity and output schedule for each run.

| Case | Change one dimension at a time | Verify the work occurred |
| --- | --- | --- |
| Original core | Run the unchanged [tumor–immune case](../../examples/tumor_immune/model.yaml), a [fixed population](../validation.md#reproduce-the-large-population-check) and a growing case with chemistry absent. | Compare live rows, movements, divisions and final state. Check for new columns, launches or transfers when features are absent. |
| Active chemistry | Use the [well workload generator](../../tests/python/well_workloads.py) to compare 256, 1,024 and 4,096 reactions. Include sparse activity, broad activity and competition. | Count evaluated reactions, positive requests, funded extents and substeps. Record actual packed terms and the conserved inventory. |
| Mixed profiles | Cross the packed workspace boundary at 191, 192 and 193 scalars. Omit the large definition, include it with zero cells, then use one, a minority and all cells of that type. | Check type counts, maximum stride, scratch bytes, rows per batch, launches and peak memory. Compare each population to itself on the reference build. |
| Mechanics | Run the same growing, moving plate at low and high density. Vary footprint outliers, adhesion and contact observation independently. Exercise the spatial and linked paths with supported inputs. | Count occupied bins, candidate pairs, accepted contacts, moving cells and divisions. Preserve contact identities and contact-dependent outcomes. |
| Coupled well | Combine active chemistry, shared fields, growth, contact and medium replacement. Compare uniform and clustered occupancy at fixed cell count and mesh. | Check voxel claimants, realized uptake, field balance, stable lifetimes and reporter samples across the exchange. |

Start with a runnable case on the reference GPU. Increase one dimension at a time. For a rejected size, record the input, failing allocation or validation, available memory and largest successful case. Compare speed only at sizes both builds complete. Record any loss of supported capacity separately.

For storage changes, separate allocations by live cells, reserved slots, voxels and edges. Report bytes per reserved slot alongside peak device memory. Check when scratch buffers can be reused during fallback and snapshot capture. Repeat the comparison at a second density or movement rate.

## Chemistry and allocation

[The current kernel](../../src/simulation/intracellular/population/advance.cpp) assigns one Kokkos range iteration to a cell row and loops over substeps. [Resource sharing](../../src/simulation/intracellular/device/allocation.h) can scan reactions and species again as different pools run out. [Column setup](../../src/simulation/population/storage/column_setup.h) selects scratch from the widest packed profile. These are three separate costs.

1. For the broad-activity fixture, seed independent conserved conversions or reversible pairs so that many reactions remain active throughout the timed interval. Supply synthetic values in the fixture. Verify early, middle and late extents. A chain with only the first pool supplied tests propagation and can leave most reactions idle.
2. For contention, compare ample supply with a shared limiting pool and then multiple pools that exhaust in different rounds. Count allocation rounds, scanned terms and granted amounts. Hold the allocation policy fixed across builds. Compare ordered results, shared budgets and keyed random draws.
3. If per-cell work dominates, compare the existing range loop against a Kokkos team per cell for independent rate evaluation. Use the same initial state and ordered commitment. Account for team synchronization, scratch, reductions and small populations. Keep ordered or state-dependent work serial unless equivalence is demonstrated.
4. If a rare profile drives batch count or divergence, compare grouping by required scratch against the original mixed order. Include grouping, dispatch and mapping back to slots. Preserve stable IDs, draw keys, division, compaction and replay.

For each candidate layout, describe which values adjacent workers read together. Inspect traffic for shared tables, per-cell columns and scratch separately. Compare dense traversal with a compact list of eligible rows only when sparse activity dominates. Include the cost of constructing and refreshing the list as cells change state.

## Mechanics and neighbor search

[Mechanics dispatch](../../src/simulation/mechanics/population/advance.cpp) packs geometry and selects a spatial or linked traversal. The [implicit bin search](../../src/simulation/mechanics/contact/forces.h) adds a population-wide maximum extent to each search radius. A rare large footprint can widen the search even for ordinary cells. [Interactions and springs](../../src/simulation/population/setup_data.h) can change the selected path.

1. Freeze positions, types, volumes and velocities for the first step. Change only the configured footprint distribution. Compare no outlier, one outlier and a minority of large cells. Record actual search reach, bin occupancy, candidates and accepted contacts per cell, including the busiest cells.
2. For a small plate, enumerate pairs independently and check the expected neighbors, forces and displacements. Include a contact across a bin boundary. Repeat with a raised cell using the [multilayer tests](../../tests/python/integration/test_multilayer_run.py). Preserve the contact order wherever it affects outcomes.
3. Run the growing plate through movement, bin crossings and division. Compare matched intervals before crowding and during crowding. Trace geometry packing, bin construction and sorting, pair forces, link updates, contact capture and motion separately. Record bytes for geometry, indices, edges and temporary buffers. Verify that each intended path ran.
4. If candidate work grows while contact counts stay comparable, test a tighter conservative bound against the current search. Include index rebuilds and memory. Reject any missed pair. Compare like-for-like builds within each path because enabling adhesion can change the physical work.

## How to decide

- **Compare equivalent work.** Use `a190413` for supported original workloads and `c4f8ce4` for the well baseline. Include the immediate parent for large migrations. Compare identical inputs and settings within each backend. For a new mechanism, report its enabled cost separately and compare its disabled path with the parent.
- **Time without profiling.** Warm up both builds. Alternate at least five runs per build on the same device. Report raw runs, paired changes, median and range. Measure the completed simulation loop, full process and analyst workflow separately. Repeat with saves off and representative saves on. The [CLI wall timer](../../src/simulation/run/run.cpp) includes final output drain when saves are active. Use a completed-device timing boundary before final capture for the loop. Avoid a fence per kernel.
- **Profile separately.** Use `PHYSICELL_REPORT_PHASE_TIMES=1` and `PHYSICELL_REPORT_STATE=1` for diagnostics. Use Nsight Systems for CUDA launches, transfers, waits and gaps. Inspect the limiting kernel with Nsight Compute for memory traffic, occupancy, divergence, register use and spills. Collect equivalent timings and available counters on the target SYCL GPU. Label SYCL CPU results as correctness evidence. Keep extra work counters out of timed builds.
- **Account for the whole step.** Report milliseconds per due chemistry and mechanics update, active cell updates per second, simulated hours per wall hour, peak device memory and maximum runnable capacity. Show phase costs beside the whole run. Document the launch, transfer and synchronization counts per due phase. A new batch or barrier needs a measured reason.
- **Protect update order.** Combine kernels only if the trace identifies launch or traffic cost and the same consumers see the same committed state. Preserve field supply, allocation order, event visibility, sampling and restart. Include extra scratch and any spills in the comparison.
- **Decide before merging.** Investigate median slowdowns above 2% in the loop or 3% in full process time. Hold a change for unexplained regressions, reduced capacity or mismatched results. When spread obscures the threshold, repeat and mark unresolved results inconclusive. Adopt a new execution strategy only where a repeatable gain survives its full overhead.

## Release evidence

For a release that changes a supported well path, run a paired well with 25,000 starting cells through 120 simulated hours. Include representative saves, a medium change and a matched restart. Record peak live rows, reserved slots, memory, output volume and early versus late throughput. Check field and molecular balances, cell events and observation denominators against the uninterrupted control. Repeat affected cases on each target backend and precision. If a release claims multi-GPU support, include peer traffic and synchronization on a supported topology.

The [archived 25,000-cell paired run](https://github.com/matthewpeterkort/PhysiCell/blob/bb1e3c2d89e0840aea8442ec0c6c7001a28d92a4/docs/well-progress.md#full-reference-pair) completed 120 simulated hours and reconciled six inventories. Its synthetic inputs establish execution at that revision, not biological agreement or the cost of later builds. Attach raw run records, separate traces and correctness checks to future changes, and identify untested combinations.

## Regulation extraction results

The A1 comparison used the source at `c4f8ce4` and the extracted regulation functions on an ARC A40 with CUDA 13.0.2, Kokkos 5.3.1, FP32, 32-bit slots and `-O3 -std=c++20 -arch=sm_86`. Runs used 256 starting cells, a capacity of 1,024 and a 12-minute synthetic simulation. The mechanics case grew to 512 cells. The chemistry and mechanics traces came from separate runs.

The first extraction constructed a response object for each factor. In ARC job 11827860, five alternating runs per build with saves off gave native medians of 211.05 ms for the reference and 217.53 ms for the candidate. The ranges were 210.76 to 213.25 ms and 217.31 to 220.38 ms. The candidate crossed the investigation threshold. A comparison of the compiled alternatives in job 11827881 led to a borrowed signal reader and scalar arguments to `apply_positive_hill`. The packed record and the shared state remain unchanged.

The final build passed 80 CUDA integration cases in each precision in job 11827890. The SYCL CPU run passed 23 selected cases in job 11827891. This checks the shared path on a second backend. A SYCL GPU throughput measurement remains open. Local host checks passed in FP32, FP64 and FP64 with wide slots. The host precision comparison reported a one-step difference in one of 20 lifecycle samples, within the existing bound.

The [coverage inventory](../../tests/fixtures/wells/coverage.csv) lists the controls exercised by ARC job 11827907. All 36 selected CUDA FP32 test cases passed. Each status covers only the named observable for that fixture. The mixed case verifies activity in the rare type. It leaves competition between types for a shared extracellular supply open. The compressed paired study verifies controls and restart over a short schedule. The full-duration population and biological predictions remain unverified.

### Matched device runs

Each cell shows the median and range in milliseconds for the native timer, with saves off. Runs alternate builds on the same A40 after warm-up. Each pair uses identical YAML and plate bytes. These small cases isolate the extraction. They do not establish the cost of a full well.

| Case | Pairs | Reference | A1 | ARC job |
| --- | ---: | --- | --- | --- |
| 256 active reactions | 12 | 210.47 (210.21 to 227.47) | 210.31 (209.76 to 212.09) | 11827910 |
| 1,024 active reactions | 5 | 921.84 (921.07 to 923.00) | 920.38 (919.63 to 921.63) | 11827896 |
| One large cell among 256 | 12 | 102.42 (102.00 to 137.46) | 101.94 (101.22 to 150.02) | 11827910 |
| Growth and contact | 12 | 15.78 (15.24 to 15.92) | 15.66 (15.26 to 18.75) | 11827910 |
| Chemistry omitted | 12 | 12.21 (11.78 to 13.41) | 12.18 (11.86 to 13.57) | 11827910 |

With saves on, all compared matrix, binary and CSV payloads matched. The 4,096-reaction case also matched in a separate correctness run. The last product increased at each sample in the two largest reference models. The original tumor–immune case matched between `c4f8ce4` and A1. A separate comparison with `a190413` in job 11827879 had too much timing variation to estimate cumulative cost.

Nsight Systems jobs 11827848 and 11827889 recorded 826 launches for active chemistry and 854 for mechanics on each build. Each active run dispatched chemistry 97 times. The chemistry kernels accounted for about 98% of the summed kernel times in that fixture. Register counts for the two chemistry paths matched the original counts of 216 and 222 in job 11827892. No speedup is claimed.

The two traces also matched in transfer count and bytes in each direction. In job 11827915 both chemistry objects had 437 static local load or store instructions across the two paths. This count includes explicit workspace access. It does not isolate spill traffic.

The short runs showed more variation in process time than in kernel time. Job 11827914 repeated the saves-off cases with the reference, an identical copy of the reference and A1, rotating the order for 18 measured rounds. Chemistry-off process medians were 294.0, 294.3 and 295.5 ms. Mechanics medians were 298.3, 298.6 and 296.6 ms. Mixed medians were 406.8, 383.1 and 383.8 ms. Even the identical binaries differed by more than the 3% investigation threshold in the mixed case. The earlier process slowdown did not reproduce. These short cases cannot resolve small differences in startup cost.

## Packed chemistry and mixed populations

The [native layout report](../../src/simulation/intracellular/setup/layout.h) uses the compiled types and resolved reaction tables. Pass the intended capacity to `--validate`. For 600,000 FP32 slots in the reference pair, the packer reported 26,648 table bytes, 261,600,000 bytes for 109 internal pools, 633,600,000 bytes for 132 rate and extent pairs, and a maximum workspace of 599 scalars per row. One profile used redistribution. The pool and flux figures describe a filled reservation. Physical pages, solver state and peak memory are separate.

[Allocation](../../src/simulation/population/storage/column_setup.h) sizes temporary storage by the widest profile. On an A40, ARC 11828004 verified that 191 and 192 scalars used no global workspace. At 193 scalars and 1,024 slots, the allocator reserved 790,528 bytes and one batch covered capacity. Each case completed with 256 cells. The current path preserves cell order and draw keys. A grouping strategy for rare wide profiles still needs a measured crossover.

[The profile scaling script](../../tests/python/profile_scaling.py) enabled movement, contact and 32 regulated conversions. Every input started with 256 cells and a 1,024-slot capacity. ARC 11827972 used one A40 and CUDA FP32. Each run reached 512 cells with identical IDs and summed to 44.16113008 fmol of the final product. Each timing is the median and range of three native measurements with snapshots off after a separate correctness run.

| Profiles | Pool names | Pool reservation | Median ms | Range ms |
| ---: | --- | ---: | ---: | ---: |
| 1 | Shared | 256 KiB | 40.34 | 39.79–40.38 |
| 8 | Shared | 256 KiB | 43.19 | 42.98–43.19 |
| 8 | Private | 2 MiB | 43.42 | 43.35–43.62 |
| 32 | Shared | 256 KiB | 48.28 | 48.28–48.84 |
| 32 | Private | 8 MiB | 49.31 | 49.24–49.73 |

The current storage uses a dense union of named pools across types. Reuse names only for a shared molecular identity. Private names increase the reservation even when only a few cells use them. A sparse layout would need to preserve state during a type change, removal, division, slot reuse and checkpoint replay. These short timings are exploratory.

```sh
PYTHONPATH=python:tests/python python tests/python/profile_scaling.py ./project_gpu build/profile-run \
  --capacity 1024 --reactions 32
```

ARC 11827933 compared the A1 binary with the extracted kinetics and allocation on the same A40. With saves enabled the scientific payloads matched. With saves disabled the native medians for 256 active reactions were 211.042 and 211.174 ms. Growth and contact gave 16.316 and 16.203 ms, mixed profiles 102.848 and 104.003 ms, and disabled chemistry 12.584 and 12.913 ms. The last pair crossed the investigation threshold and the ranges overlapped. These numbers precede the later permeation and ledger changes. They establish no speed guarantee for the final binary.

## Snapshot cost and removal accuracy

The original 25,000-cell vehicle in ARC 11827943 finished at 414,658 residents. Its temporary directory at the final frame contained 85,415,781,819 bytes. The conservative 436,800,000,000-byte preflight used 600,000 slots × 3,000 bytes × 241 samples plus 5,000 bytes per reserved slot for a checkpoint. It budgeted for full occupancy at every time. The frame at 30 min had 25,270 residents and 61,436,468 bytes across all files.

| Per-cell FP32 payload | Scalars | Bytes |
| --- | ---: | ---: |
| Internal pools | 109 | 436 |
| Last-step rates | 132 | 528 |
| Accumulated extents | 132 | 528 |
| Other dense state | 221 | 884 |
| Dense matrix | 594 | 2,376 |

The separate ID, lineage, graph and shared files added about 55 bytes per cell at that sample. The 132 channels include 127 explicit or generated reactions and five translation and energy diagnostics. The optional [flux selection](../settings-reference.md#intracellular-chemistry-and-replication) reduces the matrix on the host after state capture. The GPU performs the same arithmetic and transfers the same captured values. With a single requested rate, flux output falls to 4 bytes per cell plus one well-wide summary. Per-cell values omitted from the matrix are unavailable for later analysis.

The full run exposed accumulated FP32 error after 5,544 cells washed out at 1,440 min. At 1,470 min, ARC 11827992 reproduced a ligand receipt sum of 0.6736770696 fmol and a removal total of 0.6736508859 fmol. Summing the saved cargo in FP32 in file order gave 0.6736534946 fmol. The original discrepancy exceeded the existing relative limit of 0.00002. The [removal accumulator](../../src/simulation/intracellular/state/resident.h) now sums into doubles. It adds four bytes per removed quantity for the entire FP32 well. The per-cell pools and rates keep their selected precision. Both arms of ARC 11828008 matched the ligand receipt sum at this sample. The largest first-wash discrepancy across all six tracked inventories was below 6 × 10⁻¹⁶ relative. Existing removal checks remain in force.

ARC 11828004 passed eight CUDA cases and reproduced the final matrix from a legacy FP32 wash checkpoint. ARC 11828005 passed six checks using the SYCL CPU backend. ARC 11828026 passed the many-cell removal and bidirectional compartment replay cases. SYCL GPU performance, full-scale replay and end-to-end paired timing against the original core remain open.

## Domain migration checks

After the directory and ownership changes, ARC 11828056 built the CUDA FP32 CLI from a clean source tree. Job 11828061 compared the previous and migrated executables on the same A40. All 522 compared matrix, binary, CSV and frame manifest files matched byte for byte. The four cases were mechanistic chemistry (104), gene expression (159), communication (219) and attachment (40). Restoring a pre-migration gene expression checkpoint yielded the same final cell matrix. Five further coupled CUDA checks passed. Job 11828057 built SYCL and passed four production cases on an Intel CPU. Both host precisions passed 120 tests each. These checks cover numerical behavior on the exercised paths. A speed comparison of the complete migration is still open.
