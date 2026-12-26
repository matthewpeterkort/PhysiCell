# Performance and memory layout

## Comparing the Kokkos build

The [saved timings](#glioblastoma-timings-before-kokkos) come from a retired compiled model. Use fresh measurements for the current CUDA and SYCL backends.

To measure the cost of the migration, compare the previous CUDA executable with Kokkos CUDA on the same GPU. Use the same compiler, target architecture, precision, slot width, input files, random seed and snapshot settings. Choose a model both revisions support and run it once to warm up each executable. Alternate the executables across repeated trials and report both the median and spread of wall times. Check the final cell counts and field values before comparing speed. Record peak device memory too, since the stable sort uses temporary storage.

For storage changes, report bytes per reserved slot and separate allocations that scale with live cells, capacity, voxels and edges. Measure peak scratch use during overflow handling and snapshot capture. Repeat the comparison at a second density or movement rate.

Measure Intel SYCL separately on the target device. Report the first run separately from runs with a warm SYCL kernel cache.

### CUDA voxel sort experiment

The paired ARC glioblastoma comparison found that the shared Kokkos build took longer per simulated hour. The benchmark did not time voxel sorting separately. Test the sort hypothesis by changing only the single-GPU voxel sort between two otherwise identical Kokkos builds. Keep the prior ARC comparison as context and use the Thrust build as the control for this experiment.

1. Compare saved snapshots byte for byte at the same seed and precision. Both builds must preserve the order of cells within each voxel.
2. Alternate timed runs on the same GPU with snapshots off. Compare simulation-loop medians and paired timings to distinguish an improvement from run-to-run variation.
3. Record `voxel_sort_workspace_bytes` with `PHYSICELL_REPORT_PHASE_TIMES=1` in a separate run. Compare peak VRAM and the largest usable slot capacity on the same growing model.

The CUB path reuses the existing key and row buffers and reserves one workspace per single-GPU run. Both voxel indexes share that allocation. Keep the optimization if it improves timestep time and preserves usable cell capacity. The implementation has been inspected. The speed, capacity and snapshot checks remain open.

## Glioblastoma timings before Kokkos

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

The [archived host cell storage audit](https://github.com/matthewpeterkort/PhysiCell/blob/d1a116137e7e09423dfe3e94b4969e1978f6b702/CELL_STORAGE_AUDIT.md) describes the retired CPU and hybrid layouts. For the current allocation policy, see [how storage is chosen](engine-architecture.md#how-storage-is-chosen).

Upstream PhysiCell and BioFVM advance the cell population and diffusion field on the host with OpenMP. PhysiCell GPU keeps the active cell state and diffusion field on the device between timesteps. It packs frequently accessed cell state into a dense array, with separate columns for values that can vary by cell. It shares type and phase values when the model can reconstruct them. The current core record is 40 bytes in FP32 or 64 bytes in FP64. Mutable volume components add 16 or 32 bytes per cell when the model needs them. Those record sizes do not include positions, voxel indexes, optional columns, fields, sort scratch, snapshots, or the GPU runtime.

The column planner allocates mutable rates and behavior state when model rules, events, or imported cells can change them. Profile tables share repeated phenotype and volume coefficients. For eligible growing populations, the allocator reserves stable virtual addresses, backs pages for the occupied rows and a margin, and can return unused pages after removals. Models with linked interactions, springs, or attacks keep full allocations. [Storage rules](engine-architecture.md#how-storage-is-chosen) · [Column planning](../src/core/simulation/population/storage/columns.h) · [Profile tables](../src/core/simulation/population/storage/profiles/setup.h) · [Column allocator](../src/core/simulation/population/storage/column_storage.h)

The writer stages captured snapshot data in host memory. Cells move between dense slots during population changes and keep their lifetime IDs. Those IDs track cells across saved snapshots and checkpoints as their storage positions change. [Engine architecture](engine-architecture.md#cell-identity-and-limits) · [Validation guide](validation.md)

The separate 600-million-cell test illustrates the benefit and limit of sharing state. Its fixed-volume-equilibrium model stored four volume components once per cell type instead of once per cell, saving 17.88 GiB. Cell, volume, and field fingerprints matched the per-cell implementation after 12 steps. Growing or event-rich models can require mutable volume values for each cell. See [how the 600-million-cell run fits](https://github.com/matthewpeterkort/PhysiCell/blob/406a507cdfea0b0969cb2c23f6ccae0c6fd7efa5/docs/benchmarks/nvlink/README.md#how-600-million-cells-fit).

On the archived 90-million-cell fixture, the packed FP64 cell record shrank from 184 to 96 bytes during development. The later trace measured 14.33 GiB in tracked CUDA allocations, or 171 bytes per live cell including field and scratch. The current 64-byte FP64 core keeps the 32-byte mutable volume components in a separate column when the model requires them. [Archived storage analysis](https://github.com/matthewpeterkort/PhysiCell/blob/406a507cdfea0b0969cb2c23f6ccae0c6fd7efa5/docs/gpu-space-decisions.md#allocation-trace-before-volume-sharing).
