# One million cells for one day, seed 201

This is one completed [head-to-head comparison](runs.csv) with a [full-matrix output control](gpu-control.csv). For the three-seed medians and exact commands, see the [benchmark report](README.md). All three columns start with the same population and simulate 1,440.125 minutes in the same 3D domain. Each saved run includes 26 complete observations. We timed a tuned upstream PhysiCell 1.14.2 adapter on 46 Xeon Gold 6542Y cores and the CUDA engine on one A100-SXM4-80GB with eight Xeon Gold 6326 host cores. Both used node-local XFS.

| Measurement | Upstream CPU | A100, full matrices | A100, compact |
|---|---:|---:|---:|
| Simulation loop with saves off | 2,744.940 s | 14.866 s | 14.866 s |
| Process with saves off | 2,754.415 s | 15.179 s | 15.179 s |
| Simulation loop with saves | 2,964.830 s | 52.746 s | 16.767 s |
| Process with saves | 2,976.874 s | 52.966 s | 17.018 s |
| Final file and directory sync | 4.576 s | 0.686 s | 0.424 s |
| Total with saves and sync | 2,981.450 s | 53.652 s | 17.443 s |
| Speedup through sync | 1.0× | 55.6× | 170.9× |
| Simulated minutes per wall second | 0.483 | 26.842 | 82.562 |
| Effect of enabling output, including sync | 227.035 s | 38.474 s | 2.264 s |
| Host user CPU time | 53,506.99 CPU-s | 11.88 CPU-s | 2.75 CPU-s |
| Host kernel CPU time | 87.70 CPU-s | 16.42 CPU-s | 3.12 CPU-s |
| Mean active host cores | 18.00 | 0.53 | 0.34 |
| Peak host RSS with saves | 9.28 GiB | 959 MiB | 550 MiB |
| Peak host RSS without saves | 9.20 GiB | 267 MiB | 267 MiB |
| Run directory | 29.465 GB | 29.452 GB | 7.049 GB |
| Mean bytes per snapshot including metadata | 1,133.3 MB | 1,132.8 MB | 271.1 MB |
| Mean output per wall second through sync | 9.9 MB/s | 549.0 MB/s | 404.1 MB/s |
| Final cells including dead cells | 1,067,384 | 1,068,963 | 1,068,963 |

CPU time is summed across threads. Mean active cores divide this sum by process wall time. RSS measures system RAM. The two GPU columns use a common run with output disabled. The loop clock starts after setup and includes the final save where enabled. The process clock includes startup, shutdown and writer completion. The final sync timer starts after process exit.

The output effect subtracts the unsaved process time from the saved process time plus sync. It includes differences in bookkeeping and overlap, and a little stochastic variability in the upstream runs. The output-per-second row divides directory size by total elapsed time. It describes application throughput. Neither quantity measures raw disk bandwidth.

## Where the gains came from

- **Device-resident simulation.** The [timestep](../../../src/cuda/population/timestep.cuh) advances the field, cell uptake, rule evaluation, phenotype, division, removal and movement on the A100. With saves disabled there are no concentration downloads. The host still reads a small population summary after scheduled changes.
- **Neighbor search and movement.** [Compact bins](../../../src/cuda/population/spatial_index.cuh) index cells by location. Nearby threads read spatially ordered geometry. [Mechanics](../../../src/cuda/population/mechanics.cuh) accumulates forces and integrates movement in one pass against the pre-move geometry. Launches follow the occupied part of the population arrays where events are independent.
- **Diffusion.** The [solver](../../../src/cuda/field/diffusion.cu) updates one field in place. A warp stages X-axis values in shared memory. The other two directions operate directly on the field.
- **Memory.** The [core record](../../../src/cuda/population/state.cuh) shrank from 184 to 96 bytes. Shared phase coefficients and optional columns remove repeated data. Reusing sort buffers limits temporary storage. With full output this model requires 256 bytes per reserved slot, plus field and scratch allocations. The [device allocation trace](gpu-allocations.csv) fell from 923 to 521 MiB at two million slots.
- **Snapshot output.** The GPU captures values from one point in simulated time. A background writer saves that frame while the engine advances. The [compact format](../../python-bindings.md#file-layouts) stores exact shared values once, omits repeated mesh geometry, and writes binary adjacency lists. Both GPU encodings recover all 86 cell values, fields, times and ordered graphs in these comparisons.

## Phase measurements

The [timed CPU replay](cpu-profile.json) spent 1,526.59 s on mechanics, 644.57 s on phenotype and population updates, 607.10 s on diffusion, 75.88 s on uptake and secretion, and 123.05 s inside the snapshot calls. Its initialization included 6.00 s of CSV import and 2.07 s of field and rule setup.

The [GPU trace](gpu-trace.csv) spent 6.88 s in neighbor forces, motility and integration, 4.12 s in diffusion, 1.49 s in secretion and uptake, 0.24 s in the phenotype kernel and 0.62 s on device-to-host transfers with output enabled. The [GPU timeline](gpu-window.csv) contained device work during 94.2% of the measured interval with saves and 97.6% without saves. A busy interval can contain memory transfers or lightly occupied kernels.

[Application timers](gpu-phases.csv) measured 1.884 s capturing frames after initialization, 0.111 s waiting for a previous writer and 0.025 s draining the last frame. The 25 post-startup field downloads account for 675 MB. Capture includes device operations, and writing can overlap the next timestep. These observations cannot be added to the kernel totals.

## Data movement

A separate [instrumented replay](gpu-replay.csv) measured the following on the same model and seed. We sampled device activity every 100 ms. The process VRAM includes the CUDA context and runtime allocations.

| A100 replay | Saves disabled | Full matrices | Compact |
|---|---:|---:|---:|
| Peak GPU process memory | 840 MiB | 950 MiB | 952 MiB |
| Mean GPU utilization | 95.2% | 33.6% | 89.7% |
| Mean memory activity | 29.3% | 10.3% | 28.2% |
| Mean board power | 231 W | 131 W | 221 W |
| Peak host RSS | 267 MiB | 966 MiB | 550 MiB |
| Logical reads seen by the last sample | 44.05 MB | 44.06 MB | 44.06 MB |
| Filesystem input blocks charged to the process | 0 | 0 | 0 |
| Filesystem output at 512 bytes per block | 8 KiB | 29.45 GB | 7.05 GB |

The memory activity percentage measures time with device memory traffic. It does not describe allocated memory or achieved bandwidth. Logical reads can hit the page cache. The block counts come from Linux process accounting at exit. The sampled read and write counters in the CSV may miss activity after the last sample.

The [CUDA transfer trace](cuda-transfers.csv) reports 722 device-to-host copies totalling 14,440 bytes with saves off. With compact snapshots, 2,176 copies transferred 6.397 GB to the host. Host-to-device traffic rose from 64.0 MB to 198.8 MB. Both modes copied about 15.66 GB between device buffers. The trace labels host-to-device, device-to-host and device-to-device copies with codes 1, 2 and 8.

Of [7.049 GB on disk](output-files.csv), dense cell values account for 5.501 GB, concentrations for 675 MB, neighbor lists for 670 MB and profile assignments for 202 MB. The remaining files contain metadata and defaults.

The day-long CPU run recorded output sizes and sync times. It did not collect per-process read counters. The [five-day CPU sample](cpu-five-day-samples.csv) starts after the 53rd hourly save and reports cumulative Linux counters for that separate run. The script sampled every three seconds. The table keeps the last sample for each observed count of numbered files.

## Reading the comparison

The CPU and CUDA runs use the same initial positions, rates, rule and timestep schedule. They use different random streams and handle competing or shared updates differently. For this fixture the main ordering difference concerns concentration updates by cells in a common voxel. There are no competing ingestion or fusion events. The compact search rounds a conservative search bound outward to FP32. The pair test and physical quantities use FP64. This benchmark checks numerical behavior on a synthetic model. The [trajectory comparison](README.md#longer-runs-and-trajectory-checks) does not establish that the engines are interchangeable on other models.
