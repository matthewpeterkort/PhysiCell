# One wall hour on a single A100

How far can one 80 GiB A100 advance a growing population? The runs use the same cell definitions, lattice spacing, nutrient rule and timesteps as the [one-million-cell comparison](README.md). We expanded the domain along with the population. We reserved space for daughters and aimed to occupy half the GPU at startup.

| Measurement | 64M pilot | 72M run |
|---|---:|---:|
| Initial cells | 64,000,000 | 72,000,000 |
| Reserved slots | 136,000,000 | 156,000,000 |
| Cube width | 11,920 µm | 12,400 µm |
| Field grid | 596³ | 620³ |
| Mechanics grid | 1192³ | 1240³ |
| Highest sampled population | 107,519,298 at 8.5 h | 120,951,109 at 8.5 h |
| Time advanced in one wall hour | 5 d 2 h 21 min | 9 d 0 h 7 min |
| Diffusion steps | 58,728 | 103,736 |
| Final live cells | 1,579,603 | 122,428 |
| Final dead cells | 1,851,940 | 135,446 |
| Final population | 3,431,543 | 257,874 |
| Timed loop window | 3,600.226 s | 3,600.054 s |
| Whole process | 3,617.58 s | 3,617.58 s |
| Through final sync | 3,617.58 s | 3,617.58 s |
| Host CPU used | 3,703.6 CPU-s | 184.6 CPU-s |
| Peak GPU process memory | 40,876 MiB (49.9%) | 40,830 MiB (49.8%) |
| Peak host RSS | 23.80 GiB | 20.29 GiB |
| Mean sampled GPU utilization | 98.1% | 98.5% |
| Mean sampled device power | 265 W | 289 W |
| Full snapshots | 22 | 38 |
| Output | 162.87 GB | 216.63 GB |
| Largest frame | 20.33 GB | 22.87 GB |
| Snapshot capture | 71.93 s | 60.07 s |
| Waiting for prior frame | 0.82 s | 2.27 s |
| Final writer drain | 2.54 s | 2.18 s |
| Largest surviving ID | 250,615,924 | 286,992,853 |
| Largest directed contact count | 454,756,196 | 511,607,930 |
| Final mean nutrient | 0.51955 | 0.47556 |

Population includes dead cells until removal. The highest count is a sample at 30-minute intervals, so an intervening peak could be higher. The first run used ARC job `11677608`. [Resources](resources-64m.json) · [Progress](progress-64m.csv) · [Snapshot checks](snapshots-64m.csv)

The 72M run used ARC job `11677707`. It had 40,828 MiB in use at the first simulated minute and 40,830 MiB at one day. [Resources](resources-72m.json) · [Progress](progress-72m.csv) · [Snapshot checks](snapshots-72m.csv)

Host RSS was sampled every two seconds starting 230 s after process launch. The [sample table](host-memory-72m.csv) retains the first and last reading and the lowest and highest RSS observed per 30-second window. The largest sampled RSS was 20.29 GiB, including 20.10 GiB of anonymous memory, 88.2 MiB of file-backed pages and 97.7 MiB of shared memory. The table above uses the kernel's high-water mark for the entire process.

Between the 64M and 72M tests, the engine gained tiled X diffusion, active population dispatch, shared coefficient references, one-type radius storage, blocking host waits and different host buffer reuse. These trials describe two capacity points. Use the [matched million-cell controls](gpu-control.csv) to isolate build effects.

The 72M timing uses the same CUDA sources as the final million-cell measurements. It precedes the last host-only changes to configuration, rules and MAT error handling. The [build fingerprints](builds.csv) record both source digests. The one-million-cell replays checked those host changes against stored snapshots.

![Stored and live cells and simulated days during one wall hour](hour.svg)

## Throughput changes with population

| Simulated period | Elapsed wall time | Population at end | Simulated minutes per wall second |
|---|---:|---:|---:|
| 0–6.00 h | 248.05 s | 107,847,197 | 1.451 |
| 6–12.00 h | 311.59 s | 110,060,523 | 1.155 |
| 12–24.00 h | 508.16 s | 76,439,916 | 1.417 |
| 24–48.00 h | 662.00 s | 36,881,248 | 2.175 |
| 48–72.00 h | 411.95 s | 17,791,218 | 3.496 |
| 72–96.00 h | 305.29 s | 8,577,152 | 4.717 |
| 96–120.00 h | 257.61 s | 4,154,984 | 5.590 |
| 120–144.00 h | 235.08 s | 2,016,297 | 6.126 |
| 144–168.00 h | 224.20 s | 994,228 | 6.423 |
| 168–192.00 h | 218.89 s | 496,276 | 6.579 |
| 192–216.00 h | 216.20 s | 258,717 | 6.660 |
| 216–216.12 h | 1.04 s | 257,874 | 6.728 |

The rate table uses the 72M run. A closed field, cell uptake and apoptosis drive a decline in live population. Cells take time to disappear after death. Thus a growing number of stored cells can coexist with fewer living cells. As cells disappear, contact and sorting work can fall sharply while the field grid stays large.

## Does the trajectory make sense for these settings?

In the zero-nutrient limit of this [rule](nutrient-depletion.csv), the apoptosis rate reaches 0.002 per minute. The division rate is 0.0015 per minute. At each two-minute [lifecycle update](../../../src/cuda/cell/phenotype_and_interactions.cuh), the simulation tests for death first. Only a survivor can divide. Assuming independent draws, one living cell therefore contributes an expected `(1 − 0.004) × (1 + 0.003) = 0.998988` live cells to the next step in that limit.

After 180 updates, that predicts **83.34%** of the prior live count. In the 72M run the live count went from 60,736,939 at six hours to 50,612,235 at twelve hours, or **83.33%** of its previous value. This comparison uses a limiting case. The nutrient actually experienced by individual cells varies.

[Apoptosis lasts 516 simulated minutes](../../../src/cell_model/standard_models.cpp). The first two minutes are counted at entry, so 257 cohorts of dead cells can be present after an update. Under the same approximation the expected ratio of dead to live counts is `0.004 × sum(0.998988^(-i), i = 1…257)`, about 1.175. At twelve hours the run recorded 1.175. That delay helps explain why the total population peaks near 8½ hours even as the live count falls.

## What did snapshots cost during growth?

A second allocation replayed the first simulated day with `--snapshots off`. This period includes the highest population. Both jobs used the same source, node, initial positions, seed, slot capacity and synchronization schedule. We set the replay horizon to 1,439.875 minutes to end exactly at 1,440 minutes.

| Metric | Full saves every six hours | Saves off |
|---|---:|---:|
| Elapsed at six simulated hours | 248.05 s | 235.54 s |
| Elapsed at 12 simulated hours | 559.63 s | 534.39 s |
| Elapsed at 24 simulated hours | 1,067.79 s | 1,021.95 s |
| Peak GPU process memory | 39.87 GiB | 31.73 GiB |
| Peak host RSS | 20.29 GiB | 4.49 GiB |

At the common horizon, enabling snapshots changed elapsed loop time by +4.5%. This includes capture, waiting for previous writes and output-specific bookkeeping. It excludes initialization and any file writes that continued after the 24-hour mark. The peak memory values cover each whole process. Stored population counts agreed at all 50 common checkpoints. Counts alone cannot establish that all state matched. [No-save resources](resources-72m-off.json) · [No-save progress](progress-72m-off.csv)

## What the checks cover

- All 38 snapshots in the 72M run passed the [integrity checks](inspect_scale.py). They check finite positions, radii, volumes and nutrient concentrations, nonnegative volumes and radii, binary death flags, unique in-range IDs within each frame and valid CSR rows and targets. The live core has radius one third of the domain half-width.
- The smallest recorded nutrient value was 1.91e-18. Across these frames, 0 cell observations were within 10 µm of a domain face. These are internal consistency checks. No experimental data were used to calibrate the model.
- A larger cube changes diffusion distances. At the 120-hour save, mean nutrient was 0.5366 in this run and 0.0169 in the one-million-cell CUDA run. Averaging the whole cube includes regions outside the spheroid. The larger population is a different spatial experiment.
- Available slots impose a hard growth limit even while there is free VRAM. Cell IDs and the number of addressable mechanics bins are also bounded by signed 32-bit indexing. The 72M model uses 1,906,624,000 mechanics bins. The CSR representation has a 32-bit edge offset. A larger case must meet all of these constraints.

## Method

Each job used one A100-SXM4-80GB, six CPU cores and the performance CPU frequency policy. The benchmark used local XFS. The application writes the initial state, a frame every 360 simulated minutes and the final state. The one-hour window starts after initialization and includes synchronization and output stalls. The initial writer may still be running at the start. We stopped at the first whole simulated minute at or beyond 3,600 wall seconds. Whole-process timing includes initialization and finalization. The separate filesystem sync happens after process exit.

GPU process memory, utilization and power were sampled with `nvidia-smi` every 500 ms. Utilization measures how often the device was busy. CPU time sums user and system time for the simulator process. File generation, queue time, compilation, snapshot analysis and the sampler processes are outside the reported process time.

## Reproduce the 72M run

Apply the [wall budget instrumentation](wall-limit.patch) in a disposable copy. It adds progress and a stop condition only to the benchmark build. Use a GPU node with sufficient local space. We checked for at least 400 GiB free before launch. The output volumes above include snapshot companions and the run summary.

```sh
git apply docs/benchmarks/spheroid/wall-limit.patch
make -j6 CXXFLAGS="-O3 -march=icelake-server -std=c++20" NVCC_FLAGS="-O3 -std=c++20 -arch=sm_80"
python examples/spheroid/benchmark.py cuda /tmp/spheroid-72m --prepare-only \
  --population 72000000 --capacity 156000000 --minutes 28800 --interval 360 --seed 201
PHYSICELL_GPU_CELL_CAPACITY=156000000 PHYSICELL_REPORT_PHASE_TIMES=1 BIOFVM_REPORT_TRANSFERS=1 \
  /usr/bin/time -v ./project_gpu /tmp/spheroid-72m/model.yaml --run-dir /tmp/spheroid-72m/output
python docs/benchmarks/spheroid/inspect_scale.py /tmp/spheroid-72m/output
```

The 28,800-minute configuration is a ceiling for the wall-budget run. Use the patch before running that command. Input CSV hashes, compiled binary fingerprints and source hashes are recorded in the resource files and [build table](builds.csv). The 64M run used an intermediate working tree and a runtime budget set to the same 3,600 seconds.
