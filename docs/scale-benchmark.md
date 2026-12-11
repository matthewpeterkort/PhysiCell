# 90-million-cell scale benchmark

The [benchmark XML](../config/scale_a100_90m.xml) reproduces the configuration generated for ARC job `11665675` with the CUDA runtime at `9215fa0`. The saved XML uses a repo-relative output path in place of the job’s temporary path. Snapshots are disabled in both.

## Workload

| Parameter | Value |
|---|---|
| Population | 90,000,000 starting and final cells, split evenly across tumor, T cell, and macrophage definitions |
| Device capacity | 135,000,000 slots, with 45,000,000 available for growth |
| Domain | 4,680 µm per side, with 30 µm spacing and 156³ = 3,796,416 field voxels |
| Substrates | 5, with the diffusion, decay, secretion, and uptake settings in the XML |
| Time | 0.11 min configured, 0.12 min reported after the last step. Diffusion, mechanics, and phenotype intervals are 0.01, 0.05, and 0.10 min |
| Initialization | Generated on-device, seed 5, initial total and nuclear cell volumes of 150 and 50 µm³ |
| Disabled | CSV positions, initial parameter distributions, rules, spontaneous division and death, automated springs, attack, fusion, phagocytosis, snapshots |
| Other settings | Regular 3D grid, motility and chemotaxis as configured, virtual wall enabled, no fixed-concentration nodes or internalized substrate tracking, one OpenMP thread |

This is a synthetic capacity test. It uses smaller initial cell volumes than the default fixture and does not model a full tissue or its dynamics over a long period.

## Run on an A100

From the repo root on a CUDA-capable Linux host with GNU time installed:

```sh
make -j8 NVCC_FLAGS="-O3 -std=c++17 -arch=sm_80" project_gpu
PHYSICELL_GPU_CELL_CAPACITY=135000000 BIOFVM_REPORT_TRANSFERS=1 \
  /usr/bin/time -v ./project_gpu config/scale_a100_90m.xml
```

ARC used CUDA 13.0.2, one A100-SXM4-80GB, and a job allocation of four CPU slots and 20 GiB of host memory. The XML sets the simulator to one OpenMP thread. To measure GPU memory, run the sampler in a separate terminal during the simulation and retain the samples for the simulation process.

```sh
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits --loop-ms=100
```

## Measured results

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

ARC retained the device results in `~/physicell-device-seeds.nnZUHe/near-full-results.jsonl` (job `11665675`) and the host-staging results in `~/physicell-a100-scale.PPrEd9/scale-results.jsonl` (job `11665529`).

## Historical CPU comparison

ARC job `11665794` ran the historical CPU `project` binary used for the parity checks, with the resident CUDA mode unset. The corresponding CPU build target is available at `44570c1`. The job used Xeon Gold 6326 cores with OpenMP bound to cores. For the smaller tests, the XML used 300,000 or 1,000,000 initial cells per type and grid widths of 34 or 50 voxels per axis to keep roughly the same density. The physics settings, simulated duration, and snapshots-off setting were held fixed. The CPU uses its own random stream.

| Live cells | OpenMP threads | Peak host RSS | Whole process | Simulation loop | Total CPU time |
|---|---:|---:|---:|---:|---:|
| 900,000 | 1 | 2.29 GiB | 17.01 s | 14.28 s | 16.92 s |
| 900,000 | 8 | 2.31 GiB | 6.99 s | 4.10 s | 24.30 s |
| 900,000 | 16 | 2.31 GiB | 5.82 s | 2.87 s | 29.26 s |
| 3,000,000 | 1 | 7.73 GiB | 66.09 s | 56.97 s | 65.85 s |
| 3,000,000 | 16 | 7.73 GiB | 20.23 s | 10.39 s | 99.69 s |

### 90M CPU estimate

The measured RSS scales to **roughly 230 GiB** of peak host RAM at 90M live cells, about **165×** the measured A100 run’s host RSS. Reserve **320 GiB** on one node for a first CPU trial to leave room for allocator and working-set growth. CPU-only runs use zero GPU VRAM.

At one OpenMP thread, the same linear projection gives **28–33 minutes**. At 16 OpenMP threads, multiplying the measured whole-process times by 100 and 30 gives **9.7 and 10.1 minutes**, respectively. Use **10–15 minutes** as a planning estimate with room for memory bandwidth and cache effects, about **30–45×** the A100 wall time. The 16-thread CPU measurements also project to about **50 CPU core-minutes**, compared with **0.32 CPU core-minutes plus one A100** for the CUDA run. Thread count alone cannot fix the serial startup. At 3M cells and 16 threads, about half of wall time was outside the simulation loop.

These are projections from smaller runs. Peak RSS, hardware scaling, and runtime at 90M on the CPU have yet to be measured. Raw calibration logs are in `~/physicell-cpu-scale.SZ9BxB/calibration.log`.
