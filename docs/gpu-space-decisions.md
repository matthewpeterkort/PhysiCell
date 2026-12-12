# GPU space optimization decisions

The [core record](../src/cuda/population/state.cuh) is **64 bytes**. Four FP64 volume components occupy another **32 bytes** for mutable cells. Positions, voxel indexes, optional columns, numerical fields and scratch are separate. Memory figures below distinguish CUDA allocations from process VRAM sampled by the driver.

## Memory placement

Keep the data used by transport and mechanics on the GPUs. The first question for another field is whether two cells can ever need different values. The next is how often the GPU needs those values.

| Data | Placement | Reason |
|---|---|---|
| Identity, phase, motion history, total volume, radius, positions and indexes | VRAM | Mechanics, transport and population changes read these repeatedly. |
| Nuclear volume, fluid volume and the two solid volumes | One FP64 record per type in VRAM when [provably constant](../src/cuda/population/volume_equilibrium.h), otherwise a mutable column | Sharing requires unchanged driving terms and exact reconstruction of the original volumes. Enabled transitions, death, interactions or per-cell overrides keep individual values. |
| Spare slots on one GPU with independent births | [Back columns as the population grows](../src/cuda/population/column_storage.cuh) | Virtual addresses remain stable. Unused rows beyond the growth reserve need neither device pages nor host memory. |
| Captured orientation, pressure, contact IDs and counts, plus one mutable death rate | Optional mapped host columns | On the spheroid, `--host-columns on` pins 52 bytes per slot with 64-bit contact IDs. The model decides which columns exist. |
| Mutable compartment values for spare capacity | Optional [pinned host column](../src/cuda/population/volume_storage.cuh) | A tail of N slots moves 32 × N bytes off the cards. The first occupied slots remain in VRAM. Large active tails use up to 24 MiB of device staging per GPU. |
| Volume targets, rule values and optional behavior state | Per-type profiles and model-dependent GPU columns | Preserve independent values whenever an update can write them. |
| Saved cell matrices | Host buffers and ordinary files | Large compact projections reuse two batches. The remaining host allocations include the field, profile IDs, graph data and individual records when sharing fails. |

For a growing model, measure the default first. Moving an unused tail may save no physical memory when the allocator has already deferred those pages. `--host-volume-slots 50000000` requests 1.49 GiB of page-locked host RAM across the process. It forces a mutable column, so leave it unset on a static model that can share volumes. Pinned memory counts against the host allocation even while those slots are empty. The [transfer schedule](../src/cuda/population/phenotype_transfer.cuh) runs the same phenotype kernel in both placements. No solver runs on the host.

On one A100 the 90M loop took 0.615 s with all 96 bytes of the original record in VRAM. Moving one eighth of those records to mapped RAM increased it to 6.305 s. Isolating the 32-byte column and moving just its last eighth took 0.647 s, compared with 0.600 s for the corresponding device-only layout. These are medians of three short runs. See [placement trials](benchmarks/nvlink/placement.csv).

## Growing spheroid

The [one-million-cell model](benchmarks/spheroid/model.yaml) reserves two million slots for growth. Its full output adds 56 bytes per reserved slot. The host captures one consistent frame at a time. Both the compact writer and its legacy mode retain all 86 logical cell values and the recorded adjacency lists for this model.

On one A40 the 120-minute model grew from 1,000,000 to 1,179,483 cells. In [job 11678023](benchmarks/nvlink/ram-runs.csv) the default reduced sampled process VRAM from 798 to 632 MiB at the same 415 MiB peak host RSS. Mapping the optional host columns reached 570 MiB and 506 MiB of host RSS. All four snapshots matched by SHA-256 across configurations. See [the larger test and timing controls](benchmarks/nvlink/README.md#system-ram-and-growth).

The table gives the full allocation budget if every slot is backed. The peak row comes from the earlier allocation trace and excludes the CUDA context.

| Device storage per reserved slot | Saves off | Full saves |
|---|---:|---:|
| Core state including total volume, phase, flags, stable ID and previous velocity | 64 B | 64 B |
| Mutable volume components | 32 B | 32 B |
| Position and both voxel indices | 32 B | 32 B |
| Retained motility vector | 24 B | 24 B |
| Orientation for output | 0 | 24 B |
| Sorted pre-move positions | 24 B | 24 B |
| One-type force radii | 8 B | 8 B |
| Mutable apoptosis rate | 8 B | 8 B |
| Pressure | 0 | 8 B |
| Contact IDs and counts | 0 | 8 B |
| Separate radix keys | 0 | 8 B |
| Sort rows and offsets for the two grids | 8 B | 16 B |
| **Total per slot** | **200 B** | **256 B** |
| **Earlier allocation peak** | **414.0 MiB** | **520.8 MiB** |

The field adds 27,000,000 bytes for one FP64 substrate on a 150³ grid. Mechanics uses 6,750,008 bytes of masks and prefixes. The balance covers reduction scratch, the model and control data. The output path retains mechanics membership across transport steps so a later snapshot can recover the previous contact graph. Field readback, profiles and graphs use bounded staging. Host RAM for a captured frame still scales with population and contact count.

In the [one-hour test](benchmarks/spheroid/sustained.md), 156M slots at 256 B accounted for 37.19 GiB. The 620³ field added 1.78 GiB, and the 1,906,624,000 mechanics bins needed about 0.44 GiB for occupancy masks and prefixes. The A100 process used 40,828 MiB at the first simulated minute and 40,830 MiB at one day. That build backed all slots up front. The current allocator can defer physical pages on eligible single-GPU runs.

## What changed

- [Column planning](../src/cuda/population/columns.cuh) inspects seeds and configured operations together. The standard live cycle doubles its solid targets on entry and halves them on division. If this returns the original values exactly, the model supplies defaults. Imports, incompatible cycle transitions, asymmetric division and interactions can require independent values. A rupture threshold is stored when a reachable transition checks it. A nonpolar division needs no orientation column unless the run records it.
- [Coefficient profiles](../src/cuda/population/profiles.cuh) deduplicate FP64 values by bit pattern. The compiler walks death transitions to establish whether phase determines the profile. If two histories disagree or the model needs per-cell state, it allocates an extra eight bytes per slot for the references. Profile sharing preserves the solver's update order.
- [Mechanics](../src/cuda/population/mechanics.cuh) can store a single radius per neighbor when the population has one type. The owning cell supplies mobility and the type supplies adhesion, repulsion and wall settings. Mixed populations retain explicit geometry records. The search bound rounds outward and the actual pair forces use FP64.
- [Spatial indexing](../src/cuda/population/spatial_index.cuh) reuses the alternate row array for voxel ranges. Sparse grids can represent occupied bins by masks and prefix counts. The sorted spatial buffer can back radix keys when no contact graph needs its contents. A shorter active prefix reduces work as cells disappear. The virtual addresses and strides stay fixed as new pages become available.
- [Diffusion](../src/cuda/field/diffusion.cu) uses one concentration field. The X sweep stages adjacent rows in shared memory and preserves each line's arithmetic order. Y and Z sweep the same field directly.

## Current slab build

In ARC job `11677924`, the [90M fixture](scale-benchmark.md#active-benchmark-results) used 12,356 MiB of sampled process VRAM with three shared volume records, down from 15,104 MiB with a 32-byte compartment record for each cell. This saved 2.68 GiB (18.2%) with no reduction in floating-point precision. The medians were 0.616 s and 0.620 s respectively for the loop. The [600M breakdown](benchmarks/nvlink/README.md#how-600-million-cells-fit) includes the field and process overhead.

The current [motion layout](benchmarks/nvlink/motion-layout.csv) also omits a retained vector for types whose motion is disabled and whose initial vector is exactly zero. It requires generated, fixed groups with immutable membership. This saves 24 bytes per eligible slot, or eight bytes averaged across the three equally sized types in the fixed fixture. At 90M it reduced sampled A40 VRAM by 686 MiB. Growth, removal and arbitrary imports retain the dense layout.

### Allocation trace before volume sharing

The [earlier 90M trace](benchmarks/spheroid/gpu-allocations.csv) reserved one slot per starting cell and disabled output and population changes. Nsight Systems measured **15,386,172,211 bytes (14.33 GiB)** or **171 bytes per live cell** including field and scratch, excluding driver overhead. The workload used 20.04 GiB at the earlier 184-byte layout in job `11677441`.

| Allocation | Bytes |
|---|---:|
| 96-byte state × 90M | 8,640,000,000 |
| Locations | 2,880,000,000 |
| Motility | 2,160,000,000 |
| Shared rolling geometry and key scratch | 720,000,000 |
| Two reusable spatial row buffers | 820,025,864 |
| Five-substrate field | 151,856,640 |
| Other device allocations | 14,289,707 |

The two-million-slot spheroid and the fixed 90M fixture have different storage requirements. Extrapolate from the model, slot count and grid dimensions that a run actually uses.

## Earlier 184-byte slab build

The remaining sections preserve earlier design trials, including process-level memory samples. Those samples include context overhead and use a different measurement from the allocation table above.

Adaptive slabs stage a single window of 16 B force records alongside two windows of pre-move FP64 positions. The next slab carries forward old positions for cells that have moved. On the saved fixture, all three windows fit in the same allocation as the radix keys. The fallback handles a layer whose halo cannot fit by releasing the window scratch and allocating full geometry before any cell moves. Compact models that capture snapshot contacts use the full spatial view throughout.

ARC job `11669699` measured five alternating runs per build on the saved 90M fixture and three on a denser 3,900 µm cube. It used one A100-SXM4-80GB, CUDA 13.0.2, and `-O3 -std=c++17 -arch=sm_80` for CUDA. Timings are medians of profiler-free runs. NVML samples the simulation process every 100 ms.

| Fixture and metric | Slabs with full force inputs | Slabs with rolling force inputs |
|---|---:|---:|
| Saved median loop | 0.94394 s | 0.94883 s |
| Saved loop range | 0.94365–0.94818 s | 0.94870–0.94916 s |
| Saved median whole process | 1.858 s | 1.858 s |
| Saved peak sampled VRAM | 21.95 GiB | 20.61 GiB |
| Dense median loop | 0.96477 s | 0.96911 s |
| Dense median whole process | 1.882 s | 1.879 s |
| Dense peak sampled VRAM | 21.64 GiB | 20.30 GiB |

Rolling force geometry saves 1.34 GiB on both fixtures and adds about 5 ms to the saved run's simulation loop. Median host RSS was about 204 MiB. The release executable SHA-256 is `d8d407729e71ce73d1b6fc39ea7d2d437a7fb600390794acf372bf78c308c7d8`. [All 16 raw timing rows](benchmarks/gpu-space/rolling-11669699.jsonl)

The CUDA suite and pinned JSON snapshot parity passed. Separate 12,000-cell runs forced window narrowing and full-view fallback. Both matched the full spatial view byte for byte for initial and final cell data and final field data. Those trajectory runs exported cell and field data with contact capture disabled.

| Slot-sized allocation on the saved fixture | Bytes per reserved slot | 90M allocation |
|---|---:|---:|
| Resident cell state | 184 | 15.42 GiB |
| Locations and voxel indices | 32 | 2.68 GiB |
| Shared radix row buffers | 8 | 0.67 GiB |
| Shared radix keys and force and position windows | 8 | 0.67 GiB |
| Total | 232 | 19.45 GiB |

Field buffers, voxel metadata, library scratch, and CUDA overhead account for the remaining 1.16 GiB of the measured device peak. The full peak is about 246 B per reserved slot. [Resident allocations](../src/cuda/population/setup.cuh) · [Benchmark fixture and run command](scale-benchmark.md)

## Historical 232 B resident record

ARC job `11668517` passed the CUDA suite and the pinned GPU snapshot comparison, then ran five alternating pairs on the saved fixture and three per layout on the denser fixture.

| Saved 90M fixture | Pushed control | Selected layout |
|---|---:|---:|
| Median simulation loop | 1.149 s | 1.046 s |
| Loop range | 1.1485–1.1498 s | 1.0452–1.0471 s |
| Median whole process | 2.219 s | 2.044 s |
| Peak sampled VRAM | 36.08 GiB | 28.65 GiB |
| Peak sampled VRAM per reserved slot | 430 B | 342 B |
| Median peak host RSS | 203 MiB | 203 MiB |

The selected layout saved 7.42 GiB of VRAM and 9.0% of loop time. The denser fixture took 1.066 s and 28.35 GiB, compared with 1.169 s and 35.47 GiB for its control. The 232 B cell record is one part of the 342 B per reserved slot. Other device memory includes the locations, sorted geometry, index arrays, field buffers, and CUDA overhead. [Raw runs and build hashes](benchmarks/gpu-space/)

A separate CUDA trace measured 604 ms for forces, motility, and fused movement, 120 ms for secretion, 115 ms for both mechanics packing passes, 81 ms for diffusion sweeps and permutations, and 67 ms for phenotype. Device generation took 276 ms before the loop. The resource replay recorded 2.02 s of process CPU time, zero filesystem input blocks, and eight output blocks. Field upload and download counters were zero. [Kernel totals](benchmarks/gpu-space/kernels-release.csv) · [Resource replay](benchmarks/gpu-space/verify-11668522.log)

At default capacity, the pushed build reserved 135M slots for the same 90M live cells and peaked at 53.18 GiB. Exact reservation used 90M slots and 28.65 GiB with all selected changes. On the 3M dormant-springs fixture, the combined change reduced peak VRAM from 1,926 to 1,432 MiB and loop time from 8.25 to 0.25 s. Skipping the ordered spring pass when every attachment rate is zero removes a full-population serial loop.

## Layout experiments

| Layout | Saved fixture loop | Peak sampled VRAM | ARC job |
|---|---:|---:|---:|
| Pushed fused-mechanics control | 1.150 s | 36,942 MiB | `11668289` |
| Shared sort rows | 1.150 s | 36,254 MiB | `11668330` |
| Shared rows and coefficient profiles | 1.119 s | 32,820 MiB | `11668417` |
| Add optional pressure, with FP64 bin bounds | 1.401 s | 32,134 MiB | `11668433` |
| Add optional orientation, with FP64 bin bounds | 1.093 s | 30,074 MiB | `11668443` |
| Round each bin's bound outward to FP32 | 1.079 s | 29,682 MiB | `11668435` |
| Share each FP32 bound across 2×2×2 bins | 1.047 s | 29,340 MiB | `11668440` |
| Optional rupture, with per-bin FP32 bounds | 1.170 s | 28,996 MiB | `11668451` |

Times are medians from profiler-free runs, and VRAM is sampled per process every 100 ms. The pressure-only split makes the dense state record exactly 256 B. Mechanics slowed with both FP64 and FP32 bounds at that stride. The 232 B record with orientation moved out recovered the time. The underlying memory-transaction behavior remains unmeasured.

## Storage changes

- **Share the radix sort rows.** Secretion consumes its sorted rows before mechanics reuses the buffers. A snapshot can request the previous mechanics contact graph after the next phenotype pass, so that path keeps its own row buffers. The fixed-capacity run saved 688 MiB in the isolated test.
- **Share immutable coefficients.** Separate volume and damage profiles preserve exact FP64 values. Necrosis and lysis select volume profiles, and transformations select the new type's damage profile while retaining the existing volume coefficients. The fixed-capacity run saved 3.35 GiB beyond the shared sort rows. Imported overrides keep their own profiles. The memory benefit shrinks with the number of distinct profiles.
- **Allocate pressure and orientation when needed.** Snapshots retain both values. Models that can divide also retain orientation for daughter placement even with snapshots disabled. The fixture needs neither column. Rupture thresholds, motility history, and mutable custom values still have stateful readers. Existing type-shared custom defaults already avoid a per-cell column when values are uniform and unconserved.
- **Keep rupture in the dense record.** The sidecar prototype lowered the per-bin layout by 686 MiB and added 91 ms to the loop. Retest the threshold as part of a phase-specific layout where the mechanics stride can be kept independent of phenotype storage.
- **Share the fine-grid broad-phase extent.** Each tile stores the maximum cell radius or adhesion reach across eight bins, rounded upward to FP32. The wider bound can admit extra candidate pairs. Position, radius, contact checks, and forces still use FP64. The tile saved 342 MiB and 32 ms relative to one FP32 bound per bin on the saved fixture. The denser fixture also improved.
- **Reserve attachments and slots from model capabilities.** A model with no way to create an attachment can omit adjacency and detach scratch. It keeps the configured mechanics traversal. A model with no enabled division transition reserves the starting population, with a floor of 64 slots. Dividing models retain growth headroom, and explicit capacity overrides still set the hard limit.

On the 3M-cell import stress test, 1M cells drew independent FP64 damage-rate overrides. One-pass hash interning brought the cell setup stage down to 2.5 s from 6.1 s in the earlier tree-based prototype. The pushed build's setup took 0.4–0.5 s on this input. The selected layout's loop took 40 ms versus 43 ms for the control. The normal 90M fixture uses a few shared profiles and generates cells on-device. [Import timing](benchmarks/gpu-space/verify-11668522.log)

## Prototypes for growing and event-rich models

The A100 layout probe used a 3M-row symmetric graph and checked that dense adjacency and compact ranges returned the same order-sensitive checksum. At degree two, compact rows and their edge scratch used 60 MiB versus 380 MiB for the fixed-degree layout. At degree eight they used 196 MiB. Both used 380 MiB at degree 16. The compact graph probe covers traversal. A mutable implementation still needs to preserve endpoint order, limits, and both sides of each edge through division and removal.

With 352 B records growing from 10M to 15M slots, contiguous replacement peaked at 8.85 GiB while 1M-slot chunks peaked at 4.92 GiB. The probe checked initial writes and preservation through growth. Keep exact reservation for models with no division. For growth, benchmark chunk indexing and sort scratch together before replacing contiguous storage. [Probe measurements](benchmarks/gpu-space/layout-probe.log) · [Remaining work](../TODO.md#real-population-churn)

## Allocation audit for longer runs and snapshots

- **Separate the growth limit from committed storage.** A model that permits division reserves 50% headroom by default. For 90M starting cells that is 45M extra slots. At 96 B, the cell records alone account for 4.02 GiB of that reserve. Locations, orientation, sort buffers, and enabled features add to it. Test chunked growth against the current fixed reservations and measure the peak across a growth transition. [Capacity selection](../src/engine/resident_population_setup.cpp) · [Device allocations](../src/cuda/population/setup.cuh)
- **Measure edge occupancy before switching representations.** With automated springs and a degree limit of 12, counts, neighbor slots, and detachment scratch cost 100 B per reserved slot, or 8.38 GiB at 90M slots. That cost is independent of how many attachments exist. Measure degree and edge churn over time before deciding how to store ordered adjacency and temporary detachment candidates. [Spring allocations](../src/cuda/population/setup.cuh)
- **Bound the rest of the captured frame.** The [projected row writer](../src/output/projection.cpp) already streams large compact cell matrices. Next measure the [contact graph](../src/output/snapshot_graphs.cpp), the field, imported cells and the full-record path. Preserve ordered edges, frame times and all FP64 values. [Writer comparison](benchmarks/nvlink/writer.csv) · [Earlier 72M host samples](benchmarks/spheroid/host-memory-72m.csv)

## Historical experiments with optional migration bias

Gradient-driven motility recomputes bias direction on redraw and carries the resulting velocity between redraws. The resident build stores direction in a separate array when snapshots or a motile type with a fixed bias direction need it. Imports, inheritance, type changes, and removal compaction carry the array when present. The fixed cell record is 208 B, down from 232 B. [Allocation and motility](../src/cuda/population/setup.cuh)

ARC job `11669561` passed the GPU suite and pinned snapshot parity. Five alternating pairs used the saved YAML fixture and 90M slots on the same A100. Peak VRAM comes from per-process samples every 100 ms.

| Saved 90M fixture | YAML control | Optional bias |
|---|---:|---:|
| Peak sampled VRAM | 28.65 GiB | 26.64 GiB |
| Median simulation loop | 1.04668 s | 1.04559 s |
| Loop range | 1.04625–1.04715 s | 1.04485–1.04610 s |
| Median whole process | 2.071 s | 2.037 s |
| Median peak host RSS | 203.5 MiB | 203.5 MiB |

## Recompute mechanics reach from type and radius

The packed mechanics row is 16 B, down from 24 B. It keeps its FP64 radius and reads the relative reach from the cell type, which the force loop already uses. The device multiplies them with the same FP64 rounding as the former packed value. The pre-move positions and spatial order remain available to forces and snapshot contact reconstruction. [Pair traversal](../src/cuda/cell/forces.cuh) · [Packed row](../src/cuda/population/state.cuh)

ARC job `11669562` passed the GPU suite and pinned snapshot parity. Five alternating pairs compared the reach change against the optional-bias build. Every pair saved 686 MiB, with overlapping loop-time ranges.

| Saved 90M fixture | Optional bias | Optional bias and computed reach |
|---|---:|---:|
| Peak sampled VRAM | 26.64 GiB | 25.97 GiB |
| Median simulation loop | 1.04528 s | 1.04609 s |
| Loop range | 1.04491–1.04825 s | 1.04546–1.04642 s |
| Median whole process | 2.033 s | 2.030 s |
| Median peak host RSS | 203.9 MiB | 203.9 MiB |

Both changes save 2.68 GiB versus the YAML control, leaving about 310 B of peak process VRAM per reserved slot. The benchmarks use fixed populations with snapshots disabled. Growth, active springs, and streaming snapshot estimates above require their own runs.

## Snapshot-only target and shared radix keys

The phenotype solver derives the cytoplasmic target from the nuclear target and target ratio. The snapshot column also records intermediate values during division, fusion, and phase entry. Those updates and the initial imported value move to a separate array allocated when output needs it. The fixed resident cell record drops from 208 B to 200 B.

On the spatial mechanics path with contact capture disabled, the two radix key buffers and packed positions share one allocation. Offset construction consumes the keys before position packing writes that allocation. The sorted row indices live separately. Capturing contacts keeps the position allocation separate because export can read it after a subsequent index build.

ARC job `11669592` passed the CUDA suite and pinned snapshot parity. Five alternating pairs compared both cuts against the 16 B force-record build on one A100.

| Saved 90M fixture | Control | Both cuts |
|---|---:|---:|
| Peak sampled VRAM | 25.97 GiB | 24.63 GiB |
| Median simulation loop | 1.04600 s | 1.03727 s |
| Loop range | 1.04563–1.04760 s | 1.03675–1.03759 s |
| Median whole process | 2.014 s | 1.992 s |

The two cuts together saved 1,374 MiB in every pair. Build and run logs are in `~/physicell-archive/2026-12-11/physicell-space2.kH44Op` on ARC.

## Rolling position window prototype

The compact mechanics index orders bins by z layer, so each slab is a contiguous range of sorted rows. The CUDA prototype gathers 16 layers plus a halo sized from the maximum interaction reach. The next slab copies old positions for already moved neighbors from the previous window. Force traversal keeps its bin and neighbor order and uses FP64 throughout. A 12,000-cell, 0.62-minute run with multiple slabs produced byte-identical initial and final cell MAT files and the final field MAT file. The parity run disabled graph capture for the prototype.

| Saved 90M fixture | Whole-population position view | Rolling position window |
|---|---:|---:|
| Peak sampled VRAM | 24.63 GiB | 23.29 GiB |
| Median simulation loop | 1.03722 s | 1.04704 s |
| Loop range | 1.03716–1.03818 s | 1.04641–1.04765 s |

Five alternating pairs are in ARC job `11669614` under `~/physicell-archive/2026-12-11/physicell-slab.jPIHyq`. Separate Nsight traces show 601 ms for the control's three force kernels and 607 ms across 90 slab force kernels. Geometry packing and staging took 66 ms and 70 ms, respectively. The fixed-window prototype stopped on overflow, so the full view remained the default at that point.

## Adaptive slab preflight

The opt-in slab path reads z-layer offsets from the compact spatial index. Before mechanics moves any cells, it plans windows up to 16 layers wide and narrows individual windows until their cells and halo fit. Each launch uses its planned row count. A layer whose halo still exceeds the limit triggers a one-time switch to the full view. The planner releases the shared scratch before allocating its replacement. If the allocation fails, the run reports the required capacity before applying mechanics movement.

ARC job `11669632` passed the CUDA suite and pinned JSON parity. Separate 12,000-cell tests forced narrower windows and the full-view fallback. Both matched the initial and final cell data and final field data byte for byte. The trajectory test captured cell and field files with contact capture disabled. The opt-in mode uses the full spatial view when snapshots request contacts.

| 90M-cell fixture | Mode | Median loop | Loop range | Peak sampled VRAM |
|---|---|---:|---:|---:|
| Saved | Full spatial view | 1.03069 s | 1.03031–1.03162 s | 24.63 GiB |
| Saved | Fixed slabs | 1.04662 s | 1.04633–1.04742 s | 23.29 GiB |
| Saved | Adaptive slabs | 1.04023 s | 1.04008–1.04111 s | 23.29 GiB |
| Flat domain | Full spatial view | 1.01570 s | 1.01566–1.01604 s | 24.63 GiB |
| Flat domain | Adaptive with forced fallback | 1.01839 s | 1.01820–1.01872 s | 24.63 GiB |

The flat domain measures 29,220 × 29,220 × 120 µm. Both fixtures used five alternating trials per mode. The separate Nsight trace measured 9.6 µs total for three layer-offset gathers. The preflight copies 1,880 bytes to the host per mechanics pass on the saved fixture and waits for the offsets. The unprofiled loop timings include this wait, host planning, and the slab launches. Logs are in `~/physicell-archive/2026-12-11/physicell-slab-plan.Y96qrM` on ARC.

## Storage candidates at the 200 B spatial baseline

The 24.63 GiB spatial control reserves 280 B per slot across cell state, locations, force inputs, old positions, and the two radix row buffers. Those arrays account for 23.47 GiB at 90M slots. The remaining 1.16 GiB includes field planes, voxel offsets and reach bounds, library scratch, and CUDA overhead. Slab mode replaces 24 B per slot of old positions with the shared 8 B per slot key allocation on the saved workload.

| Candidate | Gross saving at 90M | Correctness and performance check |
|---|---:|---|
| Type-shared migration speed | 8 B/slot, 0.67 GiB | Use a per-cell column when a rule can write speed or a seed differs bitwise from its type. Carry overrides through division and removal. Restore the type default on transformations. |
| Optional geometry type and nuclei count | 8 B/slot, 0.67 GiB | Preserve the original geometry type for division polarity and export after transformation. Retain nuclei for fusion accounting when exporting snapshots. |
| Compact packed force input | 4 B/slot, 0.34 GiB | Compare a separate FP64 radius plane and a 32-bit type and flag plane with the current 16 B record. Preserve radius bits and all type values supported by the index. Measure the pair kernel and packing together. |
| Recompute cached voxel indices | Up to 8 B/slot, 0.67 GiB | Start with the mechanics index on the compact path. Use the same bounds and floor operation on canonical F64 positions. Preserve the previous committed membership for ordered interactions. Time motion and both index builds together. |
| Share field permutation scratch | 145 MiB on the saved field | The diffusion temporary plane dies after the final sweep. It can share later spatial scratch where no snapshot needs the previous mechanics geometry. Keep ownership and fallback rebinding explicit. |
| Allocate rupture thresholds by use | Up to 8 B/slot, 0.67 GiB | Preserve the exact threshold recorded on phase entry and any later scaling. Validate which waiting transitions a model can reach through rules, death, and population changes before omitting the column. |

Previous velocity, the retained motility vector, phase timers, and mutable phenotype volumes feed the next step. Removing or quantizing these requires a different numerical representation and a separate accuracy comparison. Estimates in the table overlap where they use the same allocation or record padding.

### Migration speed and cell metadata layout comparison

ARC job `11669642` compared three layouts with a 200 B control. It used the saved 90M fixture, 90M slots, one A100, and five rotating trials per layout and mechanics mode. The selected build combines both cuts for a 184 B resident record. Geometry type retains its original value when division can read it, and snapshots retain geometry type and nuclei count. Migration speed defaults to the current type, with a dense FP64 column for applicable rules or bitwise-different seed values.

| Full spatial view | Resident state | Median loop | Loop range | Peak sampled VRAM |
|---|---:|---:|---:|---:|
| Control | 200 B | 1.03024 s | 1.02910–1.03036 s | 24.63 GiB |
| Migration speed only | 192 B | 0.92637 s | 0.92550–0.92664 s | 23.96 GiB |
| Geometry type and nuclei only | 192 B | 0.92601 s | 0.92542–0.92645 s | 23.96 GiB |
| Both cuts | 184 B | 0.93222 s | 0.93067–0.93325 s | 23.29 GiB |

| Adaptive slabs | Median loop | Loop range | Peak sampled VRAM |
|---|---:|---:|---:|
| Control | 1.03953 s | 1.03876–1.03991 s | 23.29 GiB |
| Migration speed only | 0.93961 s | 0.93747–0.94009 s | 22.62 GiB |
| Geometry type and nuclei only | 0.93942 s | 0.93868–0.93990 s | 22.62 GiB |
| Both cuts | 0.94289 s | 0.94237–0.94353 s | 21.95 GiB |

The combined layout saves another 686 MiB and takes about 6 ms longer in the spatial loop than either individual cut. A separate trace put the control's three fused mechanics passes at 593 ms and the combined layout's at 505 ms. Geometry packing fell from 66 to 61 ms. The contributions of cache behavior and compiler changes within the force kernel remain unmeasured.

All three candidates passed the CUDA suite and pinned JSON parity. JSON manifests, MAT payloads, and graph files matched byte for byte in separate fixtures with active rules, CSV overrides, division, fusion, and transformation. Build, check, and measurement logs are in `~/physicell-archive/2026-12-11/physicell-layout-cuts.xbkSbb` on ARC.

## Saved fixture selection before rolling force inputs

The [90M YAML fixture](../config/scale_a100_90m.yaml) selects adaptive slabs. The combined 184 B layout saved 1.34 GiB in slab mode and took 10.67 ms longer in the median loop than the full spatial view. Other models default to full spatial mechanics when eligible, and the environment variable can override the fixture. Contact capture uses the full view.

ARC job `11669657` verified the YAML selection with 30 windows per mechanics pass and verified the full spatial override on the same fixture. Both advanced all 90M cells through 7.2 simulated seconds. The CUDA suite and pinned snapshot comparison passed.

| Slot-sized allocation on the saved fixture | Bytes per reserved slot | 90M allocation |
|---|---:|---:|
| Resident cell state | 184 | 15.42 GiB |
| Locations and voxel indices | 32 | 2.68 GiB |
| Packed force input | 16 | 1.34 GiB |
| Shared radix row buffers | 8 | 0.67 GiB |
| Shared radix keys and slab positions | 8 | 0.67 GiB |
| Total | 248 | 20.79 GiB |

The remaining 1.16 GiB against the sampled 21.95 GiB peak includes field buffers, voxel metadata, library scratch, and CUDA overhead. [Resident allocations](../src/cuda/population/setup.cuh)

An exact cut after force staging is to derive the mechanics voxel from the stored position on compact runs. That can remove one 4 B column, about 0.34 GiB, if locations are laid out as separate columns. The ordered path still needs previous membership for event traversal. The diffusion voxel has more readers, including motility, rules, and secretion, so its recomputation needs a separate time comparison. A different low-risk experiment is to lend the 145 MiB diffusion permutation buffer from index scratch where their lifetimes are disjoint. Rebind that view on slab fallback and retain separate ownership where snapshots extend geometry's lifetime.

## Force geometry storage comparison

The earlier adaptive slab path kept the 16 B force input for the entire population. The split-array prototype stores the same FP64 radius and 32 bits of type and flags for each sorted cell. The rolling prototype stages one window of the original 16 B records alongside two windows of FP64 positions. At the saved capacity, those three windows fit in the existing radix allocation. The full spatial fallback still allocates complete pre-move geometry.

| Saved 90M fixture | Median loop | Loop range | Median whole process | Peak sampled VRAM |
|---|---:|---:|---:|---:|
| Adaptive slabs with full force inputs | 0.94315 s | 0.94250–0.94343 s | 1.858 s | 21.95 GiB |
| Split radius and metadata arrays | 1.05796 s | 1.05786–1.05843 s | 1.962 s | 21.61 GiB |
| Rolling force geometry | 0.94813 s | 0.94770–0.94843 s | 1.844 s | 20.61 GiB |

The rolling prototype saved 1,374 MiB and added 4.98 ms to the median loop. Whole-process timing ranges overlap. Peak host RSS stayed near 204 MiB. The split arrays saved 342 MiB and added 115 ms to the loop.

On the denser 3,900 µm cube, rolling geometry again saved 1,374 MiB. The median loop went from 0.96299 to 0.96741 s, and the median whole process went from 1.878 to 1.898 s. The split arrays took 1.08778 s in the loop. ARC job `11669656` rotated the three builds five times on the saved fixture and three times on the denser fixture. Raw runs, prototype sources, and build hashes are in `~/physicell-archive/2026-12-11/physicell-force-layouts.C2YmP0` on ARC.

Both prototypes passed the CUDA suite and pinned snapshot parity. In separate 12,000-cell runs, narrower slabs and a forced fallback both matched the full view byte for byte for the initial and final cell files and the final field file. Those trajectory tests exported cell and field data with contact capture disabled. The current slab path uses rolling force geometry.
