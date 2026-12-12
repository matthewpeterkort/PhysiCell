# GPU space optimization decisions

The benchmark holds 90 million live cells in 90 million slots on one A100-SXM4-80GB. It advances 7.2 simulated seconds with five substrates and snapshots disabled. The comparison alternates candidate and control runs on the same GPU. A separate denser fixture checks whether the results depend on the spatial distribution. [Fixture](scale-benchmark.md#workload) · [Measurement protocol](gpu-hillclimb.md#measure-the-candidates)

## Selected build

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

With 352 B records growing from 10M to 15M slots, contiguous replacement peaked at 8.85 GiB while 1M-slot chunks peaked at 4.92 GiB. The probe checked initial writes and preservation through growth. Keep exact reservation for models with no division. For growth, benchmark chunk indexing and sort scratch together before replacing contiguous storage. [Probe measurements](benchmarks/gpu-space/layout-probe.log) · [Remaining work](../TODO.md#next-vram-targets)
