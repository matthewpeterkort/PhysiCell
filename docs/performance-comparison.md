# Performance compared with upstream

One A100 finished the archived million-cell spheroid benchmark 55.8× faster than upstream PhysiCell 1.14.2 with comparable saved output. The synthetic glioblastoma example completed a separate one-hour test 52.1× faster on one A100 than its original CPU reference driver.

## One-day spheroid comparison

The archived test starts with one million cells on a 16 µm lattice and advances 1,440.125 simulated minutes in a 3,000 µm cube. Both engines use FP64, the same positions, rates, rule, and update schedule. The CPU baseline is PhysiCell 1.14.2 at commit [`dbd3499`](https://github.com/MathCancer/PhysiCell/tree/dbd3499250141b27600e91e501c54c46f68f2763), built with OpenMP for 46 Xeon Gold 6542Y cores. The GPU run uses one A100-SXM4-80GB. The jobs ran on separate ARC nodes with local XFS. The GPU node had eight Xeon Gold 6326 host cores.

Each timing is the median of three seeds, with one run per seed and configuration. The saved runs contain 26 frames.

| Comparison | CPU | CUDA | CPU-to-CUDA ratio |
| --- | ---: | ---: | ---: |
| Simulation loop, snapshots off | 2,744.94 s | 14.87 s | 184.7× |
| Process through file sync, full-matrix output | 2,983.91 s | 53.47 s | 55.8× |
| Process through file sync, compact CUDA output | 2,983.91 s | 17.55 s | 170.0× |

The full-matrix speedup ranges from 55.6× to 57.5× across the three seeds. The [archived report](https://github.com/matthewpeterkort/PhysiCell/blob/406a507cdfea0b0969cb2c23f6ccae0c6fd7efa5/docs/benchmarks/spheroid/README.md), [per-run timings](https://github.com/matthewpeterkort/PhysiCell/blob/406a507cdfea0b0969cb2c23f6ccae0c6fd7efa5/docs/benchmarks/spheroid/runs.csv), and [matched-run analysis](https://github.com/matthewpeterkort/PhysiCell/blob/406a507cdfea0b0969cb2c23f6ccae0c6fd7efa5/docs/benchmarks/spheroid/head-to-head.md) give the full method and profiles.

The 170.0× end-to-end result includes a smaller output format. Compact CUDA output used 76.1% fewer bytes than upstream. Across 78 saved frames, the two CUDA formats decoded to identical FP64 cell and field matrices, cell labels, ordered graphs, and timestamps. The CPU and CUDA engines use different random streams and produce different trajectories. [Full-matrix control](https://github.com/matthewpeterkort/PhysiCell/blob/406a507cdfea0b0969cb2c23f6ccae0c6fd7efa5/docs/benchmarks/spheroid/README.md#how-much-came-from-changing-the-output-format)

Separate profiles show where this workload spent time. The CPU profile assigns 1,526.59 s to mechanics, 644.57 s to phenotype and population updates, and 607.10 s to diffusion. The GPU trace assigns 6.88 s to forces and movement and 4.12 s to diffusion. These profiles came from separate runs and do not change the timing rows.

## Host and device resource use

The saved-run resource figures distinguish system RAM, GPU memory, output size, and host CPU use. Host RSS and CPU time are from seed 201. A separate replay sampled process VRAM every 100 ms, including the CUDA context. [Resource measurements](https://github.com/matthewpeterkort/PhysiCell/blob/406a507cdfea0b0969cb2c23f6ccae0c6fd7efa5/docs/benchmarks/spheroid/head-to-head.md#data-movement)

| One-day run | Upstream CPU | A100 full matrices | A100 compact |
| --- | ---: | ---: | ---: |
| Peak host RSS | 9.28 GiB | 959 MiB | 550 MiB |
| Sampled peak process VRAM | — | 950 MiB | 952 MiB |
| Median output size across seeds | 29.47 GB | 29.43 GB | 7.04 GB |
| Host CPU time, seed 201 | 53,594.7 CPU-s | 28.30 CPU-s | 5.87 CPU-s |

The upstream process averaged 18 active host cores out of 46 allocated. The full-matrix and compact CUDA runs averaged 0.53 and 0.34 active host cores out of eight, respectively. Host CPU time measures work on the host.

## Current glioblastoma timings

The synthetic glioblastoma comparison advanced one simulated hour on OHSU ARC. The process medians are 59.91 s for the CPU reference driver and 1.15 s for one A100, or 52.1×. Both use the same synthetic tissue and dose files, with snapshots disabled. The CPU driver uses the model authors' original field solver, cell container, and callbacks in FP64 on 12 Xeon Gold 6142 cores. The CUDA run uses FP32 on an A100-SXM4-80GB with eight Xeon Gold 6326 host cores. [Example benchmark](../examples/glioblastoma/README.md#performance) · [Saved measurements](../examples/glioblastoma/results/measurements.json)

At 21 simulated days with daily saves, the A100 took 339.91 s and the A40 took 304.59 s on the same synthetic input. The 8.24-hour CPU figure extrapolates from the one-hour run at constant throughput and excludes CPU snapshot writes. [A40 and A100 measurements](../examples/glioblastoma/README.md#a40-and-a100-on-the-same-synthetic-input)

| Glioblastoma run | CPU reference | A100 |
| --- | ---: | ---: |
| One-hour peak host RSS | 606–607 MiB | 211 MiB |
| One-hour sampled VRAM | — | Unmeasured |
| 21-day peak host RSS | Not measured | 264 MiB |
| 21-day sampled peak process VRAM | — | 454 MiB |
| 21-day snapshot output | Not measured | 937 MiB |

The 21-day VRAM sampler ran every 500 ms and can miss brief peaks. The snapshot output contains the initial state, 21 daily frames, and the final state.

## How the memory model changed

Upstream PhysiCell and BioFVM advance the cell population and diffusion field on the host with OpenMP. PhysiCell CUDA keeps both on the device between timesteps. It packs frequently accessed cell state into a dense array, with separate columns for values that can vary by cell. It shares type and phase values when the model can reconstruct them. The current core record is 40 bytes in FP32 or 64 bytes in FP64. Mutable volume components add 16 or 32 bytes per cell when the model needs them. Those record sizes do not include positions, voxel indexes, optional columns, fields, sort scratch, snapshots, or the CUDA runtime.

The column planner allocates mutable rates and behavior state when model rules, events, or imported cells can change them. Profile tables share repeated phenotype and volume coefficients. For eligible growing populations, the allocator reserves stable virtual addresses, backs pages for the occupied rows and a margin, and can return unused pages after removals. Models with linked interactions, springs, or attacks keep full allocations. [Storage rules](engine-architecture.md#how-storage-is-chosen) · [Column planning](../src/cuda/population/columns.cuh) · [Profile tables](../src/cuda/population/profiles.cuh) · [Column allocator](../src/cuda/population/column_storage.cuh)

The writer stages captured snapshot data in host memory. Cells move between dense slots during population changes and keep their lifetime IDs. Those IDs track cells across saved snapshots and checkpoints as their storage positions change. [Engine architecture](engine-architecture.md#cell-identity-and-limits) · [Validation guide](validation.md)

In an archived A40 growth benchmark, the population rose from 10 million to 10,922,843 cells in 20 million reserved slots and wrote three snapshots. Backing virtual pages as needed reduced sampled process VRAM from 5,496 MiB to 3,494 MiB, a 36.4% reduction. Host RSS stayed near 1,053 MiB and median time through file sync was 26.67 s with full backing and 26.68 s with demand backing. Moving optional columns and 15 million volume slots to pinned host RAM lowered VRAM to 2,832 MiB, but raised host RSS to 2,426 MiB and end-to-end time to 27.17 s. The [archived capacity report](https://github.com/matthewpeterkort/PhysiCell/blob/406a507cdfea0b0969cb2c23f6ccae0c6fd7efa5/docs/benchmarks/nvlink/README.md#system-ram-and-growth) gives the placement conditions and raw runs.

The separate 600-million-cell test illustrates the benefit and limit of sharing state. Its fixed-volume-equilibrium model stored four volume components once per cell type instead of once per cell, saving 17.88 GiB. Cell, volume, and field fingerprints matched the per-cell implementation after 12 steps. Growing or event-rich models can require mutable volume values for each cell. See [how the 600-million-cell run fits](https://github.com/matthewpeterkort/PhysiCell/blob/406a507cdfea0b0969cb2c23f6ccae0c6fd7efa5/docs/benchmarks/nvlink/README.md#how-600-million-cells-fit).

On the archived 90-million-cell fixture, the packed FP64 cell record shrank from 184 to 96 bytes during development. The later trace measured 14.33 GiB in tracked CUDA allocations, or 171 bytes per live cell including field and scratch. The current 64-byte FP64 core keeps the 32-byte mutable volume components in a separate column when the model requires them. [Archived storage analysis](https://github.com/matthewpeterkort/PhysiCell/blob/406a507cdfea0b0969cb2c23f6ccae0c6fd7efa5/docs/gpu-space-decisions.md#allocation-trace-before-volume-sharing).
