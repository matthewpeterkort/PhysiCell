# 90-million-cell scale benchmark

Use the [90M YAML model](../config/scale_a100_90m.yaml) with the current CUDA executable. It carries the workload from the XML used by ARC job `11665675` at CUDA revision `9215fa0`. The [historical XML](https://github.com/matthewpeterkort/PhysiCell/blob/87edfc2894505a1f400504bbc7599c2b1116e887/config/scale_a100_90m.xml) uses a repo-relative output path. Snapshots are disabled.

See the [GPU space decision record](gpu-space-decisions.md) for newer A100 measurements and the [upstream CPU comparison](benchmarks/upstream-cpu/README.md) for the matching workload on MathCancer PhysiCell 1.14.2.

For the same workload at higher population counts on one node, see the [multi-GPU scaling measurements](benchmarks/nvlink/README.md).

## Workload

| Parameter | Value |
|---|---|
| Population | 90,000,000 starting and final cells, split evenly across tumor, T cell, and macrophage definitions |
| Device capacity | 90,000,000 slots for the active benchmark. Historical near-full run reserved 135,000,000. |
| Domain | 4,680 µm per side, with 30 µm spacing and 156³ = 3,796,416 field voxels |
| Substrates | 5, with diffusion, decay, secretion, and uptake specified in the YAML |
| Time | 0.11 min configured, 0.12 min reported after the last step. Diffusion, mechanics, and phenotype intervals are 0.01, 0.05, and 0.10 min |
| Initialization | Generated on-device, seed 5, initial total and nuclear cell volumes of 150 and 50 µm³ |
| Disabled | CSV positions, initial parameter distributions, rules, spontaneous division and death, automated springs, attack, fusion, phagocytosis, snapshots |
| Other settings | Regular 3D grid, motility and chemotaxis as configured, virtual wall enabled, no fixed-concentration nodes or internalized substrate tracking |

This is a synthetic capacity test. It uses smaller initial cell volumes than the default fixture and does not model a full tissue or its dynamics over a long period.

## Run on an A100

From the repo root on a CUDA-capable Linux host with GNU time installed:

```sh
make -j8 NVCC_FLAGS="-O3 -std=c++20 -arch=sm_80" project_gpu
PHYSICELL_GPU_CELL_CAPACITY=90000000 BIOFVM_REPORT_TRANSFERS=1 \
  /usr/bin/time -v ./project_gpu config/scale_a100_90m.yaml
```

The YAML selects adaptive slabs with windowed position and force inputs. Set `PHYSICELL_GPU_MECHANICS_WORK=spatial` to repeat the run with the full spatial view. To measure GPU memory, run the sampler in a separate terminal during the simulation and retain the samples for the simulation process.

```sh
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits --loop-ms=100
```

## Active benchmark results

A [paired layout check](benchmarks/nvlink/placement.csv) on one A100 in job `11677924` kept the same 90M inputs. Sharing fixed volume components by type reduced sampled process VRAM from 15,104 to 12,356 MiB. The median loop time was 0.616 s with sharing and 0.620 s without it across three timed runs each. The [longer comparison](benchmarks/nvlink/README.md) also checks the volume values, cell state, and field fingerprints after 500 diffusion steps.

### Before sharing volume components

[ARC job 11677769](benchmarks/spheroid/capacity-90m.csv) ran this YAML five times on one A100-SXM4-80GB. The median loop took **0.6313 s** (0.6309–0.6325 s), and the median whole process took **1.065 s**. Peak host RSS was 207 MiB. A separate Nsight pass measured [14.33 GiB of device allocations](gpu-space-decisions.md#allocation-trace-before-volume-sharing), about 171 bytes per live cell including the field and scratch. Device allocations exclude driver and context memory. A separate [process sample](benchmarks/spheroid/gpu-process.csv) measured 15,102 MiB (14.75 GiB) including that overhead.

The run advanced all 90M cells through 12 diffusion updates and three mechanics updates in each trial. The [GPU trace](benchmarks/spheroid/gpu-trace.csv) includes 90 mechanics kernel launches across the slab windows. The [day-long benchmark](benchmarks/spheroid/README.md) measures growth, death and snapshots with a tuned CPU comparison.

### Historical rolling slab comparison

ARC job `11669699` measured the rolling-force slab build on one A100-SXM4-80GB with CUDA 13.0.2. Each of five runs used 90M slots, finished with 90M cells, and advanced 7.2 simulated seconds with snapshots disabled. The median loop took **0.949 s**, or **7.59 simulated seconds per loop second**. The whole process took **1.858 s** with **20.61 GiB peak sampled VRAM** and **204 MiB median peak host RSS**. [Paired runs, denser fixture, and byte breakdown](gpu-space-decisions.md#earlier-184-byte-slab-build)

After the engine refactor, ARC job `11669757` ran the same fixture once. All 90M cells completed the run in **0.949 s** of loop time. The three mechanics passes each used 30 slab windows. The field counters reported zero concentration transfers. [Engine schedule and counters](engine-architecture.md#timestep-and-snapshots)

## Upstream CPU comparison for the capacity fixture

The following table preserves the historical rolling slab build on the GPU side. The upstream 1.14.2 adapter ran this short fixture once on 12 Xeon Gold 6132 cores. It used the same initial positions, five substrates, and timestep schedule. It serialized secretion within the CPU adapter to preserve update order for cells sharing a voxel. Starting orientations were matched and the engines used different subsequent random streams. [Adapter, timing, and effective inputs](benchmarks/upstream-cpu/README.md)

| Metric | Upstream CPU | Rolling-slab CUDA |
|---|---:|---:|
| Simulation loop | 2,386.57 s | 0.949 s |
| End-to-end wall time | 3,088.87 s | 1.858 s |
| Simulated minutes per end-to-end wall second | 0.0000388 | 0.0646 |
| Peak host RSS | 453.99 GiB | 204 MiB |
| Peak sampled device VRAM | 0 | 20.61 GiB |

The CPU run spent 670.03 s in setup. On this fixture the loop ratio was about 2,515× and the end-to-end ratio about 1,662×. A separate 900K-cell preflight measured the runtime cost of serial CPU secretion. Long runs with evolving populations, active rules, and scheduled outputs need their own comparison. [CPU logs and preflight sensitivity](benchmarks/upstream-cpu/README.md#what-the-cpu-adapter-changes)

## Historical performance measurements

The historical linked trace at 90M live cells and 90M slots took **12.862 s** in the simulation loop and used **51.71 GiB** of Nsight-tracked peak device allocations.

ARC job `11667669` ran five alternating pairs on one A100-SXM4-80GB on `cnode-11-0` with the saved XML, 90M slots, and snapshots disabled. Each run finished with all 90M cells and reported 0.12 simulated minutes. The candidate includes compact mechanics bins and the wide-contact coverage fix. Both the CUDA regression suite and the pinned linked comparison passed before timing. The timings are profiler-free. Process VRAM comes from NVML samples at 100 ms intervals. [Comparison protocol](gpu-hillclimb.md)

| Metric | Linked | Compact candidate |
|---|---:|---:|
| Median simulation loop | 12.939 s | 11.622 s |
| Simulation loop range | 12.899–12.946 s | 11.621–11.623 s |
| Simulated seconds per wall second in the loop | 0.556 | 0.620 |
| Median whole-process wall time | 19.488 s | 18.104 s |
| Median process CPU time | 19.372 s | 17.999 s |
| Median peak host RSS | 1.405 GiB | 1.405 GiB |
| Peak sampled process VRAM | 53,384 MiB | 53,382 MiB |

The candidate cut loop time by **10.2%**. The five paired savings ranged from **1.277 to 1.325 s**. Peak memory was effectively unchanged. The run measured the combined candidate. A separate trace is needed to attribute the change to individual kernels.

### Build provenance

ARC job `11667668` built both executables with GCC 13.3.1 and NVCC 13.0.88. Host flags were `-O3 -march=x86-64-v3 -std=c++20` and CUDA flags were `-O3 -std=c++17 -arch=sm_80`.

| Input | Identifier |
|---|---|
| Linked source revision | `9215fa0270538cf9c0b07b7c7442c1e90d0c386a` |
| Candidate source base | `1c053004434f14d089dae1d7e2d7a3882389aefe` plus working-tree changes in the archived source |
| Candidate source archive SHA-256 | `355ade074329dfb279c3900931d79ac9456473282774c827e6886603f0c0f6d1` |
| Linked executable SHA-256 | `63f47f8bdb42da8f104a0256e89dec14170fe650dc452088736fde463141edc5` |
| Candidate executable SHA-256 | `a25b42c35740fe9d0c19a906ebafaca76d82ef87468818c29899d4a6e14115f0` |
| XML SHA-256 | `af5105251bb71762fa9b6d8525816b2e243fbcf196bb9a20d1f4df340565bba1` |

The ARC directory `~/physicell-archive/2026-12-11/physicell-review-fixes.3O0P4L` contains the source archives, build and test logs, executable hashes, and per-run timings and memory samples.

### Compact mechanics trace

ARC job `11667694` traced the hashed compact candidate with Nsight Systems 2025.3.2. The loop took **11.625 s**. Kernel durations below are summed across the loop and rounded. The moved-bin commit only updates secretion membership on this fixture because mechanics already uses compact ranges.

| Loop work | Time |
|---|---:|
| Mechanics forces and motility | 6.976 s |
| Ordered secretion rebin commit | 3.562 s |
| Secretion and uptake | 0.503 s |
| Position integration | 0.180 s |
| Mechanics packing | 0.109 s |
| Phenotype updates | 0.094 s |
| Diffusion sweeps, permutations, and decay | 0.082 s |
| Moved-row selection | 0.032 s |
| Mechanics radix sort and range construction | 0.012 s |

The top two kernels used **90.6%** of loop wall time. The three secretion rebin commits took 0.835–1.881 s apiece. Mechanics sorting and range construction together used about 0.1% of the loop. The baseline trace is `profile-11667694.nsys-rep` in the same ARC directory.

The trace reached **51.70 GiB** of live device allocations. The largest allocation was the canonical cell record at **32.19 GiB** (384 B per slot). Pair input and force output accounted for another **13.41 GiB** (160 B per slot). Locations used **2.68 GiB** (32 B per slot), secretion links **1.01 GiB** (12 B per slot), and compact mechanics keys and row buffers **1.01 GiB** (12 B per slot). The shared key and moved-row buffer adds **0.34 GiB** (4 B per slot).

### Lean mechanics scratch

ARC job `11667699` compared the compact candidate with lean mechanics scratch across five alternating pairs on one A100-SXM4-80GB on `cnode-11-0`. Both ran the same 90M XML at 90M slots with snapshots disabled.

| Metric | Compact control | Lean scratch |
|---|---:|---:|
| Median simulation loop | 11.6214 s | 10.3317 s |
| Simulation loop range | 11.6212–11.6222 s | 10.3298–10.3323 s |
| Median whole-process wall time | 18.062 s | 16.675 s |
| Median process CPU time | 17.959 s | 16.575 s |
| Median peak host RSS | 1.405 GiB | 1.405 GiB |
| Peak sampled process VRAM | 53,382 MiB | 45,828 MiB |

The scratch redesign saved **7.38 GiB** of VRAM and **11.1%** of loop wall time. It replaces the 96 B pair input with a 48 B resident record and the 64 B force output with 24 B of velocity. Pressure stays in cell state. The 4 B contact count is allocated when snapshots need it. The FP64 force calculation and traversal order are retained. The CUDA test suite and linked comparison passed, including snapshots, wide contacts, and spring events.

The follow-up trace measured **5.750 s** for forces and motility, down from **6.976 s**. Mechanics packing fell from **0.109 s to 0.068 s** and position integration from **0.180 s to 0.156 s**. Secretion rebin still took **3.563 s**.

Build flags and XML are identical to the compact comparison above. The lean executable SHA-256 is `926cb634e99cdff4c39582603315cf0c72124a3a5090a54991c27eccef3214a4`. ARC retained the source changes, `lean.sha256`, raw results, and profiler output in `~/physicell-archive/2026-12-11/physicell-lean-mechanics.jDffnC`.

### Compact secretion membership

The candidate replaces the ordered secretion lists with a stable radix sort by diffusion voxel. It builds contiguous voxel ranges after phases that can change membership. Dispatch uses one thread per voxel and substrate and preserves the FP64 recurrence and dense-row order within each voxel. Mechanics keeps the existing ordered commit for models with order-sensitive interactions or automated springs.

The CUDA suite and linked comparison passed. Compared directly with lean scratch, the candidate produced **30 bitwise-identical field snapshots** across division, removal, fusion, springs, a localized source, and an empty population. The three event cases all changed the population. The localized source retained the established transport order.

ARC job `11667732` used the same flags, XML and A100 model on `cnode-12-0`. The candidate executable SHA-256 is `845ae78f07ccaa6366d8df3b5bf405ba8805c7e18bbf8030dfc0d43646951eb9`. The job forced a rebuild and verified that the resulting executable differed from the lean control before testing or timing. ARC retained source changes and raw output in `~/physicell-archive/2026-12-11/physicell-compact-secretion.UnhZ32`.

| Metric | Lean control | Compact secretion |
|---|---:|---:|
| Median simulation loop | 10.3291 s | 6.5521 s |
| Simulation loop range | 10.3283–10.3296 s | 6.5520–6.5528 s |
| Median whole-process wall time | 16.709 s | 12.813 s |
| Median process CPU time | 16.622 s | 12.742 s |
| Median peak host RSS | 1.405 GiB | 1.405 GiB |
| Peak sampled process VRAM | 45,828 MiB | 45,486 MiB |

All five pairs finished with 90M cells at 90M slots. The compact secretion path cut loop time by **36.6%** and saved **342 MiB** of sampled VRAM. The successive comparisons reduced loop time from about **11.62 s to 6.55 s** and sampled VRAM from **52.13 GiB to 44.42 GiB**.

The follow-up trace timed four secretion index rebuilds at **0.041 s** total, replacing **3.563 s** of ordered commits on the lean control. Secretion and uptake fell from **0.503 s to 0.275 s**. Mechanics forces and motility still took **5.750 s**, about **88%** of that build’s loop. Live device allocations peaked at **43.99 GiB** in the trace. The fixture reports **7.2 simulated seconds**, or **1.10 simulated seconds per wall second** in the loop and **0.56** across the whole process.

### Shared cell rates and startup

Set `PHYSICELL_REPORT_PHASE_TIMES=1` to report configuration, host field creation, cell type setup, and resident startup. The resident section also reports host model preparation, CUDA field setup, and CUDA population setup. Whole-process time minus those stages and the simulation loop captures teardown and other process overhead.

The baseline found that most of startup went to constructing the host mechanics mesh and packing its neighbor table. The candidate builds the same ordered table on CUDA and skips the host mechanics mesh for device-generated populations. The CSV and distribution path still uses the host mesh for input positioning. Device buffers use the exact stencil counts.

The resident cell record is **304 B**, down from **384 B**. Secretion and death rates come from type defaults unless rules or initial overrides require a mutable column. The populated columns follow cells through division and swap-removal. Snapshot output reconstructs the original fields in bounded batches. At 90M slots each extra FP64 column costs **0.67 GiB**. The saved fixture has no mutable rate columns.

ARC job `11667854` ran five alternating pairs on one A100-SXM4-80GB on `cnode-12-0`. The instrumented control used the previous layout and startup code. The workload used the same XML, 90M slots, and disabled snapshots. Each run finished with all 90M cells.

| Metric | Instrumented control | Shared rates and CUDA stencil |
|---|---:|---:|
| Median whole-process wall time | 12.940 s | 8.986 s |
| Whole-process range | 12.895–12.959 s | 8.980–9.046 s |
| Median simulation loop | 6.552 s | 6.382 s |
| Median time outside the loop | 6.388 s | 2.604 s |
| Median process CPU time | 12.867 s | 8.936 s |
| Peak sampled process VRAM | 45,486 MiB | 38,364 MiB |
| Median peak host RSS | 1.405 GiB | 0.616 GiB |
| Traced device allocation peak | 43.99 GiB | 37.04 GiB |

The allocation peaks come from separate Nsight traces. The candidate's cell allocation is **25.48 GiB**, down from **32.19 GiB**. It spends **3.84 ms** building the stencil on CUDA. Secretion and uptake fell from **0.275 s to 0.170 s** in the traces. Mechanics still takes **5.748 s**.

| Startup phase, median wall time | Instrumented control | Shared rates and CUDA stencil |
|---|---:|---:|
| Configuration and cell type setup | about 0.002 s | about 0.002 s |
| Host field | 0.912 s | 0.907 s |
| Resident startup, total | 4.567 s | 0.829 s |
| ↳ Host model preparation | 3.338 s | 0.000081 s |
| ↳ CUDA field setup | 0.511 s | 0.468 s |
| ↳ CUDA population setup | 0.394 s | 0.361 s |
| Process overhead outside timed stages, including teardown | 0.909 s | 0.875 s |

The CUDA suite and linked reference comparison passed. The final-build check also exercised CSV rate overrides and checked that mutable values survive daughter inheritance and swap-removal. The optimized host and device instructions matched the timing build after removal of an unused local variable.

The ARC artifacts are in `~/physicell-archive/2026-12-11/physicell-state-startup.YQ0EcS`. The instrumented control executable SHA-256 is `ea553465d4803ab494bffe82d19a205812117c35c8a3087ea989dc8f7f2cf360`. The timed candidate executable SHA-256 is `c60afe476fd33da8c7837804934d2e425cd9f302737c19cf268abc3d8479638a`. The final executable SHA-256 is `7bc73302ea1bb18548107c7fa345762e8c0a45d81d120409fd059e94c2008a90`.

### Implicit host geometry and CUDA field initialization

The resident host mesh now keeps axis coordinates and voxel dimensions. The input and output paths use grid indexing to derive positions and volume. Uniform fields pass one value per substrate to CUDA and allocate the full concentration array only on the device. Varying CSV and MATLAB fields still use the existing host import buffer and one device upload. Resident runs reject fixed boundary nodes at setup and skip the dense boundary scan.

ARC job `11667896` ran five alternating pairs on one A100-SXM4-80GB on `cnode-12-0` using the saved XML, 90M live cells, 90M slots, and snapshots disabled. Each run finished with all 90M cells. The control is the final executable from the shared-rates comparison above.

| Metric | Control | Implicit geometry and CUDA fill |
|---|---:|---:|
| Median whole-process wall time | 8.995 s | 7.429 s |
| Whole-process range | 8.973–9.028 s | 7.420–7.499 s |
| Median simulation loop | 6.383 s | 6.380 s |
| Median time outside the loop | 2.613 s | 1.049 s |
| Median host field setup | 0.907 s | 0.000246 s |
| Median overhead outside timed stages, including teardown | 0.877 s | 0.306 s |
| Median peak host RSS | 631.2 MiB | 202.6 MiB |
| Peak sampled process VRAM | 38,364 MiB | 38,364 MiB |
| Explicit field uploads | 151,856,640 bytes | 0 bytes |

The five field-fill kernels took **90 μs** total in the follow-up trace. CUDA tests and linked snapshot parity passed. The new fixtures exercised nonzero uniform initial values and verified the CSV and MATLAB fields against the historical CPU snapshots. The candidate executable SHA-256 is `c6aa06b10c86b7ec124dd76a6564e4fa0eac3dcf0e3f2a7725fbee7a4b41bbdc`. Raw results, archived source changes, and the trace are in `~/physicell-archive/2026-12-11/physicell-implicit-field.Cb5I5S`.

### Generated-cell seeding and file import

Generated-cell initialization leaves the per-voxel reach bound to the first mechanics pack, which computes it from current radii before the force pass. Initial snapshots run before that pack and contain no mechanics contacts. Cell state, random draws, and initial positions are initialized as before.

CSV and MATLAB import now check duplicate locations with one bit per voxel. A 65,536-voxel field uses an 8 KiB bitmap. The old duplicate scan compared each row against every earlier row, up to 2.15 billion comparisons on that fixture. The new importer also reads the first row of headerless CSV inputs and accepts CRLF line endings. File-backed fields still stage concentrations on the host.

| Measurement | Before | After |
|---|---:|---:|
| CUDA seed kernel, 90M live cells | 355.1 ms | 323.3 ms |
| Host field setup, 65,536-voxel CSV | 5.676 s | 0.131 s |
| Host field setup, 65,536-voxel MATLAB | 5.492 s | 0.073 s |

The numbers are medians of three alternating pairs per workload. ARC job `11667990` timed the seed kernel with Nsight on the saved 90M fixture. Job `11667998` timed field setup on a 64×64×16 grid with five substrates and no cells or snapshots. The final executable's device code matched the profiled executable byte for byte after the host CSV parser update. Final validation checked linked GPU snapshot parity, historical CPU field parity for labeled CSV and MATLAB, headerless CSV with CRLF, and duplicate rejection in both formats.

The logs and traces are in `~/physicell-archive/2026-12-11/physicell-seeding-import.Q3sElY`. The final executable SHA-256 is `58b20d17482ddf880d03cba425ede1b353ade2492f58564d827b61b236b25f9b`.

### Mechanics and motility profile

ARC job `11668012` profiled the saved 90M fixture with snapshots off on an A100-SXM4-80GB on `cnode-11-0`. The production control is the final executable from the seeding and import comparison. The diagnostic build moved the existing motility calculation into its own launch before neighbor traversal. It passed linked snapshot parity against that control. Pair counting ran separately and replayed the same neighbor traversal for a sampled set of rows before movement. The split and the counters are limited to the diagnostic build.

| Kernel work across the three mechanics passes | Median over three paired profiles |
|---|---:|
| Production fused kernel | 5.7490 s |
| Split neighbor traversal and force evaluation | 5.7086 s |
| Split motility | 0.0369 s |
| Split kernels combined | 5.7455 s |

The combined split stayed within 4 ms of the fused baseline. The split attributes about **99.4%** of the measured mechanics time to neighbor traversal and force evaluation.

The diagnostic sampled **21,972 cells per pass** using one row per consecutive group of 4,096 slots, with the sampled offset changing each pass. Across three passes, **65,916 sampled cell evaluations** tested **5,349,961** directed candidate distances, excluding self-pairs. **135,824** passed the distance prefilter and qualified as contacts on this fixture. That works out to **81.2 distance tests and 2.06 accepted contacts per sampled evaluation**, or **39.4 tests per contact**. These ratios describe the saved fixture and do not measure how the traversal kernel divides time between memory access and arithmetic.

ARC job `11668013` attempted an Nsight Compute hardware-counter profile. ARC returned `ERR_NVGPUCTRPERM`. The Nsight Systems timings and the sampled pair counts are available. The hardware-counter breakdown of stalls, occupancy, and memory throughput remains open.

ARC retained the diagnostic source archive, reports, and raw counts in `~/physicell-archive/2026-12-11/physicell-mechanics-profile.miYvSF`. The diagnostic executable SHA-256 is `fd62bed2444225a12bb66e1e57b48c009206371dc8602980a1e3e05946778e61`.

### Fine mechanics bins

The compact mechanics pass rejects bins by distance to their box and current maximum interaction extent, then applies the existing pair evaluator to the remaining rows. The current default is 10 µm with spatial work assignment. Set `PHYSICELL_GPU_MECHANICS_BIN_WIDTH=15` for the lower-memory fine grid or `30` to reproduce the coarse baseline. Runs with order-sensitive interactions or automated springs that can attach use the ordered 30 µm path.

ARC job `11668090` compared five alternating runs per width on one A100-SXM4-80GB on `cnode-11-0`. ARC job `11668091` ran three per width in a fresh allocation on `cnode-12-0` using a 3,900 µm cube. The latter has 1.73× the cell density of the saved 4,680 µm fixture. Both cases use 90M live cells, 90M slots, five substrates, the same schedule, and snapshots disabled. Each comparison used the same binary for all widths and measured timing without the profiler.

| Fixture | Bin width | Median loop | Median whole process | Peak sampled VRAM |
|---|---:|---:|---:|---:|
| Saved 90M | 30 µm | 6.383 s | 7.492 s | 38,364 MiB |
| Saved 90M | 15 µm | 2.264 s | 3.377 s | 38,174 MiB |
| Saved 90M | 10 µm | 1.949 s | 3.054 s | 39,002 MiB |
| Denser 90M | 30 µm | 8.815 s | 9.916 s | 38,010 MiB |
| Denser 90M | 15 µm | 2.960 s | 4.053 s | 37,900 MiB |
| Denser 90M | 10 µm | 2.477 s | 3.570 s | 38,378 MiB |

The saved-fixture traces measured **5.831 s**, **1.712 s**, and **1.396 s** across the mechanics packing, index-build, and force kernels at 30, 15, and 10 µm, respectively. The force and motility kernel itself accounted for 5.750 s, 1.617 s, and 1.296 s of those totals. The denser fixture XML SHA-256 is `fff50e7fcd61fa974cb69299ba08248d7d0f8f2c7bbee13f25570b53b774875f`.

At both widths, native tests and pinned CUDA snapshot parity passed. The snapshot comparison checks exact contact sets because the fine grid can visit neighbors in a different order. A host test of the new traversal matched **12,432 directed contacts**, plus forces and pressure, against an all-pairs oracle on 300 cells with variable radii and adhesion reach.

The executable and source hashes, XMLs, logs and reports are in `~/physicell-archive/2026-12-11/physicell-fine-mechanics.PWCPPE`. The executable SHA-256 is `2571fd1b413f1d084020ab44157cb2fcaa852fc6bee79c62ee072be23626c7e2`.

### Spatial work assignment

All three work assignments used the 10 µm index and the same pair evaluator. Spatial ordering maps each thread through the existing sorted row array and scatters results to the owning cell slot. The cache prototype used the same ordering and cooperatively staged the block's 128 rows plus up to 32 rows on either side. The compiler reported 15 KiB of shared memory per block, and the cache had no population-sized device allocation. Its load and synchronization costs are included in the force-kernel duration.

The build measured here adopted spatial order for fine bins. Set `PHYSICELL_GPU_MECHANICS_WORK=dense` to use simulation row order in a comparison. The ordered 30 µm event path still uses dense work assignment. The cache prototype is retained in the ARC archive.

| 10 µm work assignment | Saved 90M loop | Whole process | Force and motility kernels | Global mechanics packing | Packing, index and force kernels | Peak sampled VRAM |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 1.948 s | 3.058 s | 1.296 s | 0.081 s | 1.396 s | 39,002 MiB |
| Spatial | 1.432 s | 2.540 s | 0.780 s | 0.081 s | 0.879 s | 39,002 MiB |
| Spatial with shared cache | 1.585 s | 2.689 s | 0.932 s | 0.081 s | 1.032 s | 39,002 MiB |

The saved fixture timings are medians of five alternated runs per mode in ARC job `11668147`. Kernel totals come from separate Nsight Systems traces. In job `11668150`, the denser 90M fixture took 2.476 s, 1.649 s, and 1.905 s respectively across three runs per mode. Peak VRAM on that fixture was 38,378 MiB for all modes. Both prototypes passed CUDA tests and linked snapshot parity.

ARC retained the source archives, binaries, profiles, and raw samples in `~/physicell-archive/2026-12-11/physicell-spatial-work.mL1cHb`. The experimental executable SHA-256 is `6c99cafe7b816a7aa6678672f9bb60b7ab20f91534ae3ba829dabbd404515900`.

ARC job `11668154` rebuilt the final checkout without the cache prototype, passed the CUDA suite and snapshot parity at both fine widths, and replayed the saved 90M workload with spatial order selected by default at 10 µm. It measured 1.431 s in the loop and 2.48 s whole-process. The final executable SHA-256 is `4a3b7055efeee8f22ee1612e8e73ccedc6fa6ade6540dad28d7bd9a0b8db0e00`.

#### Runtime by phase at 10 µm

These are summed kernel durations from the spatial dispatch trace in ARC job `11668147`. Wall-clock timings above come from separate profiler-free runs.

| Loop phase | GPU kernel time |
|---|---:|
| Neighbor forces and motility | 0.780 s |
| Secretion and uptake | 0.170 s |
| Position integration | 0.150 s |
| Phenotype | 0.107 s |
| Diffusion sweeps, permutations, and decay | 0.082 s |
| Mechanics geometry packing | 0.081 s |
| Mechanics and secretion index kernels | 0.058 s |

Device population seeding took 0.334 s outside the loop. The profiler-free spatial run medians differ by about 1.11 s between whole-process and loop time, including setup and teardown. Snapshots and order-sensitive events are disabled in this benchmark.

ARC job `11668158` checked the new automatic default with no mechanics overrides. The CUDA suite, including ingestion and springs, and pinned snapshot parity passed. A same-node replay on one A100-SXM4-80GB took **2.51 s end to end**, **1.433 s in the loop**, and **203 MiB peak host RSS**. Forcing 30 µm on the same executable took **7.48 s end to end** and **6.383 s in the loop**. Both runs advanced 7.2 simulated seconds with 90M cells and snapshots disabled. The executable SHA-256 is `497c4a554632a125ed8b084bb684e4b0347a19316b765d59784186779413914d`.

### Spatial geometry and particle simulation techniques

ARC job `11668163` compared three layouts at 10 µm on one A100-SXM4-80GB. All three use spatial thread assignment and FP64 mechanics. The 32 B record reads repulsion and adhesion from the type table. The spatial version additionally gathers the record and FP64 coordinates into compact bin order before the force pass. It writes results to their original cell slots.

| Geometry layout | Saved 90M loop | End-to-end wall time | Force and motility | Geometry packing | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| 48 B per row, existing coordinates | 1.432 s | 2.532 s | 780 ms | 81 ms | 39,002 MiB |
| 32 B per row, existing coordinates | 1.338 s | 2.440 s | 694 ms | 73 ms | 37,630 MiB |
| 32 B record plus 24 B coordinates in bin order | 1.152 s | 2.299 s | 451 ms | 129 ms | 39,690 MiB |

The table reports medians of five alternated runs. Loop ranges were 1.431–1.433 s, 1.338–1.339 s, and 1.151–1.152 s, respectively. Kernel durations come from separate Nsight Systems traces. On the denser fixture, three alternated runs per mode gave median loops of 1.652 s, 1.500 s, and 1.207 s. Both prototypes passed the CUDA suite and pinned snapshot parity, including contact sets after voxel crossings. Sources, run logs, NVML samples, and traces are in `~/physicell-archive/2026-12-11/physicell-geometry.co6rYX`.

#### Fine-grid width and type-pair strengths

ARC job `11668204` compared a denser grid and a small table of FP64 adhesion and repulsion factors precomputed per type pair. The table is used when all factors are finite and nonnegative. Otherwise the prototype uses the existing calculation. Each configuration ran five times on the saved fixture and three times on the denser fixture.

| Layout and width | Saved 90M loop | Denser 90M loop | Saved peak VRAM |
|---|---:|---:|---:|
| 32 B in cell order, 10 µm | 1.346 s | 1.508 s | 37,630 MiB |
| 32 B in cell order, 7.5 µm | 1.427 s | 1.548 s | 39,236 MiB |
| 32 B in cell order with type-pair factors, 10 µm | 1.315 s | 1.463 s | 37,630 MiB |
| 32 B in cell order with type-pair factors, 7.5 µm | 1.394 s | 1.501 s | 39,236 MiB |
| 32 B plus coordinates in bin order, 10 µm | 1.160 s | 1.218 s | 39,690 MiB |
| 32 B plus coordinates in bin order with type-pair factors, 10 µm | 1.123 s | 1.160 s | 39,690 MiB |

The narrower grid increased loop time and peak VRAM on both fixtures. Precomputed factors saved 37 ms on the saved fixture and 58 ms on the denser fixture with spatial geometry. The 7.5 µm candidate passed the CUDA suite and snapshot parity against the 10 µm control. Its test copy used a 7 µm domain for the single-bin replay so the fixture still fit in one bin. Spatial geometry with precomputed factors also passed snapshot parity. Sources and logs are in `~/physicell-archive/2026-12-11/physicell-particle-techniques.Fc6uYo`.

#### Compact spatial geometry

ARC job `11668181` moved stable IDs out of the force record and into the existing snapshot capture path. Removing the ID and alignment padding reduced the force record to 24 B. A separate 24 B of FP64 coordinates in bin order brought total spatial geometry storage back to 48 B per slot, equal to the control's pair record. The prototypes kept the coordinates and force accumulation at FP64.

| Layout at 10 µm | Saved 90M loop | Denser 90M loop | Force and motility | Saved peak VRAM |
|---|---:|---:|---:|---:|
| Previous spatial-dispatch baseline | 1.430 s | 1.650 s | 779 ms | 39,002 MiB |
| 24 B in cell order | 1.364 s | 1.544 s | 723 ms | 36,942 MiB |
| 24 B plus coordinates in bin order with type-pair factors | 1.094 s | 1.124 s | 397 ms | 39,002 MiB |
| Same spatial geometry, packed during bin-offset marking | 1.091 s | 1.122 s | 396 ms | 39,002 MiB |

The saved fixture used five alternate runs per mode and the denser fixture used three. Folding the geometry gather into offset marking saved roughly 3 ms in the loop. The separate gather is the simpler candidate. ARC job `11668271` confirmed it with five alternating pairs on a fresh GPU allocation. The loop fell from 1.432 s to 1.095 s and end-to-end time fell from 2.519 s to 2.196 s. End-to-end ranges were 2.497–2.535 s and 2.190–2.201 s, respectively. CUDA regression checks and snapshot parity passed. Sources and logs are in `~/physicell-archive/2026-12-11/physicell-geometry-snapshot-ids.bu3XGT` and `~/physicell-archive/2026-12-11/physicell-spatial-geometry-confirm.ekkgwn`.

#### Force and position integration in one pass

ARC job `11668275` tested a force kernel that reads the pre-move spatial geometry and integrates each cell's motion before writing back to the canonical slot. It eliminates the 24 B per-slot temporary velocity array. The fused path is limited to compact mechanics. Ordered interactions and automated springs retain their separate stages.

| Layout at 10 µm | Saved 90M loop | End-to-end wall time | Denser 90M loop | Saved peak VRAM |
|---|---:|---:|---:|---:|
| Previous spatial-dispatch baseline | 1.431 s | 2.510 s | 1.651 s | 39,002 MiB |
| Compact spatial, separate motion pass | 1.095 s | 2.179 s | 1.124 s | 39,002 MiB |
| Compact spatial, fused motion pass | 1.150 s | 2.235 s | 1.169 s | 36,942 MiB |

Five alternate runs on the saved fixture gave loop ranges of 1.430–1.432 s, 1.093–1.095 s, and 1.149–1.150 s, respectively. The denser fixture used three runs per mode. Fusion saved 2.01 GiB of peak VRAM on both workloads and cost 55 ms on the saved fixture and 45 ms on the denser fixture relative to separate motion. The CUDA suite and pinned snapshot parity passed. Sources and timing logs are in `~/physicell-archive/2026-12-11/physicell-fused-motion.mZOI6r`.

In separate traces, the spatial force kernel used 397 ms and the standalone position integrator used 150 ms. The fused kernel used 603 ms for both. The compiler reported 86 registers per thread for both spatial force variants. The trace establishes the runtime tradeoff, while the cause of the fused kernel's higher combined cost remains unmeasured.

The CUDA branch now selects the fused spatial path automatically for compatible models. ARC job `11668289` rebuilt that default without experimental settings. The CUDA suite and pinned snapshot parity passed at the automatic 10 µm setting, at 15 µm, with dense fine-bin assignment, and with the 30 µm control. The release executable SHA-256 is `6dad2f506afc5e0ee0d3107f66692c639ddd70a3d0cf8c1cd9e583b38a6c6ae8`. Logs are in `~/physicell-archive/2026-12-11/physicell-space-release.LDNkhx`.

#### Buffered neighbor lists

LAMMPS and GROMACS amortize neighbor-list construction by including a margin beyond the force cutoff and reusing the list while particles stay within that margin. ARC job `11668205` measured how large such a margin would have to be for this benchmark. It used a 480 µm cube with 97,101 cells at the saved fixture's density and the same time schedule. The largest displacement at the first post-mechanics snapshot was 7.495 µm. Taking the two largest per-cell sums of displacement and reach growth gave a conservative margin of 14.983 µm.

A sample of the initial coordinates averaged 2.042 directed neighbors per cell within the configured cutoff and 43.650 within the cutoff plus that margin. Extrapolating those counts to 90M yields 1.02 GiB for an unbuffered list and 14.97 GiB for the conservative buffered list, using 32-bit row IDs and offsets. These are storage estimates and exclude build scratch or rebuild bookkeeping. A global list with this margin would be a poor starting point for the initial relaxation of the uniformly generated fixture. Reuse on more settled workloads, using per-region bounds or incremental pruning, remains unmeasured. The probe and its logs are in `~/physicell-archive/2026-12-11/physicell-skin-probe.T2C8AD`. [LAMMPS neighbor lists](https://docs.lammps.org/stable/Developer_par_neigh.html) · [GROMACS cluster-pair and dynamic pruning design](https://arxiv.org/abs/2006.09167)

#### Bytes per reserved slot

On the saved 90M fixture, fused movement reduced the NVML high-water mark from 39,002 MiB to 36,942 MiB, or from 454.4 B to 430.4 B per reserved slot. This divides total process VRAM by capacity. The dedicated arrays below account for 408 B per slot on the compact spatial path with snapshots and ordered events disabled.

| Per-slot allocation | Bytes |
|---|---:|
| Canonical cell state | 304 |
| Position and mechanics and diffusion bin IDs | 32 |
| Mechanics inputs and pre-move coordinates in bin order | 48 |
| Two 32-bit row arrays per spatial index, two indexes | 16 |
| Two shared 32-bit sort-key arrays | 8 |
| Total | 408 |

The 304 B cell record contains 128 B of volume and damage state, 96 B for orientation, previous velocity, motility and bias direction, 48 B of other scalars, and 32 B of IDs and flags. The mechanics reach and two grids' offset arrays account for another 1.16 GiB on this fixture. The concentration field and its diffusion transpose buffer use another 0.28 GiB. The remaining roughly 0.44 GiB includes solver tables, CUDA and CUB workspace, and allocation overhead. These numbers depend on the grid and any enabled snapshot, rule, spring, or interaction state.

## Historical near-full results

The figures below used 135M reserved slots. Set `PHYSICELL_GPU_CELL_CAPACITY=135000000` to reproduce that historical run.

| Metric | 90M on one A100 |
|---|---:|
| Peak sampled VRAM, including CUDA overhead | 77.45 GiB |
| Peak host RSS | 1.40 GiB |
| Peak sampled anonymous host RSS | 1.29 GiB |
| Whole process wall time | 19.64 s |
| Simulation loop wall time | 12.88 s |
| Process CPU time | 19.41 s total, 16.57 s user and 2.83 s system |
| Field traffic | 151,856,640 bytes uploaded at startup, zero field downloads |
| OS block I/O | 0 bytes read, 8 KiB written |

Wall time excludes the build and queue wait. CPU time is cumulative process time. Host RSS is process peak measured by Linux `wait4`. VRAM was sampled every 100 ms. The job wrote no simulation snapshots.

### Host staging comparison

These were all GPU runs with snapshots disabled. The pre-fix runs still built the initial population on the CPU before uploading it. The 9M rows have the same number of live cells and reserved slots and advance one diffusion step. They use different random streams and mechanics and phenotype intervals. The 72M row is a different workload.

| Population | Initialization | Peak host RSS | Peak VRAM | Whole process |
|---|---|---:|---:|---:|
| 9M live, 13.5M slots | Host | 6.41 GiB | 8.13 GiB | 26.75 s |
| 9M live, 13.5M slots | Device | 325 MiB | 8.13 GiB | 1.76 s |
| 72M live, 120M slots | Host | 51.01 GiB | 68.81 GiB | 226.17 s |
| 90M live, 135M slots | Device | 1.40 GiB | 77.45 GiB | 19.64 s |

ARC retained the device results in `~/physicell-archive/2026-12-11/physicell-device-seeds.nnZUHe/near-full-results.jsonl` (job `11665675`) and the host-staging results in `~/physicell-archive/2026-12-11/physicell-a100-scale.PPrEd9/scale-results.jsonl` (job `11665529`).

## Historical CPU comparison

ARC job `11665794` ran the historical CPU `project` binary used for the parity checks, with the resident CUDA mode unset. The corresponding CPU build target is available at `44570c1`. The job used Xeon Gold 6326 cores with OpenMP bound to cores. For the smaller tests, the XML used 300,000 or 1,000,000 initial cells per type and grid widths of 34 or 50 voxels per axis to keep roughly the same density. The physics settings, simulated duration, and snapshots-off setting were held fixed. The CPU uses its own random stream.

| Live cells | OpenMP threads | Peak host RSS | Whole process | Simulation loop | Total CPU time |
|---|---:|---:|---:|---:|---:|
| 900,000 | 1 | 2.29 GiB | 17.01 s | 14.28 s | 16.92 s |
| 900,000 | 8 | 2.31 GiB | 6.99 s | 4.10 s | 24.30 s |
| 900,000 | 16 | 2.31 GiB | 5.82 s | 2.87 s | 29.26 s |
| 3,000,000 | 1 | 7.73 GiB | 66.09 s | 56.97 s | 65.85 s |
| 3,000,000 | 16 | 7.73 GiB | 20.23 s | 10.39 s | 99.69 s |

### Historical 90M CPU projection

The 900K- and 3M-cell runs led to a 90M projection of roughly 230 GiB peak host RSS and about 10 minutes end to end at 16 threads. That projection used the historical CPU build at `44570c1`. Calibration logs are in `~/physicell-archive/2026-12-11/physicell-cpu-scale.SZ9BxB/calibration.log`.

For the measured 90M comparison, use the [upstream CPU benchmark](benchmarks/upstream-cpu/README.md). The PhysiCell 1.14.2 adapter used 12 OpenMP threads and serial secretion. It measured 51.48 minutes and 453.99 GiB peak host RSS.
