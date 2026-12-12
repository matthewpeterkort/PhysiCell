# A growing spheroid on one A100 and 46 CPU cores

The comparison starts with one million cells on a 16 µm lattice. Cells move, take up nutrient, divide, die and leave the population. A rule increases the probability of apoptosis as nutrient falls. The model is synthetic. It lets us compare the engines through both growth and contraction without fitting a tissue or disease.

## One simulated day

Including the final filesystem sync, CUDA advanced **82.07 simulated minutes per wall second**. The CPU runner advanced **0.483**. That is **170.0× end to end** and **184.7× in the simulation loop with saves disabled**.

Medians across seeds 201, 202 and 203. Each median is computed separately. The speedups divide the CPU time by the GPU time.

| Measurement | 46 CPU cores | One A100-SXM4-80GB | Speedup |
|---|---:|---:|---:|
| Simulation loop, saves off | 2,744.94 s | 14.87 s | 184.7× |
| Process, saves off | 2,754.41 s | 15.18 s | 181.5× |
| Process, hourly saves | 2,978.52 s | 17.02 s | 175.0× |
| Additional sync after exit | 5.40 s | 0.46 s | — |
| Process plus sync, hourly saves | 2,983.91 s | 17.55 s | 170.0× |
| Peak host memory, hourly saves | 9.29 GiB | 550 MiB | — |
| Output, hourly saves | 29.47 GB | 7.04 GB | — |
| Host CPU time, saves off | 53,553.9 CPU-s | 0.89 CPU-s | — |
| Host CPU time, hourly saves | 53,594.7 CPU-s | 5.87 CPU-s | — |

Host CPU time sums user and system time over all threads. The upstream process averaged 18.0 active cores out of 46 allocated through the saved run. The GPU process averaged 0.34 of eight allocated host cores. Both averages exclude the separate sync.

Time through the final sync ranged from 2,981.45 to 3,013.70 s on upstream and 17.44 to 17.73 s on CUDA. Each seed ran once per configuration. The CPU and GPU jobs ran on different machines. Averages over three seeds describe this fixture and give limited evidence about variation on other hardware.

Both engines read the same positions, rates and rule. Each saved run produces 26 snapshots, including the initial state, 24 hourly observations and the state after the final step. Each process ran on a separate ARC allocation with node-local XFS. The [seed 201 comparison](head-to-head.md) breaks down CPU time, RAM, GPU activity, transfers, and I/O. See the [individual runs](runs.csv), [trajectories](trajectories.csv) and [build fingerprints](builds.csv).

## How much came from changing the output format?

We repeated seed 201 with complete FP64 cell and field matrices and text adjacency lists. This control tests a similar volume of data on each engine. Upstream writes a MultiCellDS XML manifest. The GPU builds use JSON.

| Seed 201, 26 snapshots | Process | Explicit sync | Total | Output |
|---|---:|---:|---:|---:|
| Upstream 1.14.2 | 2,976.87 s | 4.58 s | 2,981.45 s | 29.465 GB |
| CUDA, full matrices and text graphs | 52.97 s | 0.69 s | 53.65 s | 29.452 GB |
| CUDA, default compact layout | 17.02 s | 0.42 s | 17.44 s | 7.049 GB |

With nearly equal output volumes, CUDA was **55.6× faster including sync**. The compact format reduced GPU output by 76.1% and cut total time by another 3.1×. Both CUDA modes decoded to identical FP64 cell and field matrices, cell labels, ordered graphs and timestamps at every saved time. This comparison checks the GPU writer. The two engines have different stochastic trajectories.

Across the three seeds the full-matrix CUDA control took a median of **53.47 s through sync**. Compared with the same CPU median the speedup was **55.8×**. Per-seed ratios ranged from 55.6× to 57.5×. All 78 saved frames matched between the two CUDA encodings. See the [individual output controls](gpu-control.csv). These replays preserve all 86 cell values and use the same snapshot schedule.

The [earlier GPU build](gpu-control.csv) used the same two million slots and host frequency policy. It took 47.47 s in the loop with saves off and 68.76 s with saves and sync. The release took 14.87 s and 17.44 s on the same seed. The intermediate GPU build before host cleanup took 14.87 s in the loop and 17.67 s through sync as three-seed medians. The host work improved ownership and error handling. The main throughput gain came earlier.

## Longer runs and trajectory checks

A [later five-day comparison on one and seven A100s](../nvlink/five-day.md) repeated the same input five times per device count. It reports file hashes, process memory, GPU utilization and time waiting for output.

| Requested horizon | Snapshots | CPU with sync | CUDA with sync | Speedup |
|---|---:|---:|---:|---:|
| 6 hours | 8 | 575.00 s | 5.17 s | 111.1× |
| 1 day | 26 | 2,983.91 s | 17.55 s | 170.0× |
| 5 days | 122 | 7,334.94 s | 48.20 s | 152.2× |

The six-hour and five-day comparisons use seed 201. A five-day CUDA run with saves disabled took 44.40 s through process exit. With hourly saves and the final sync it took 48.20 s and wrote 15.70 GB. Only 59,900 cells remained at the end. Throughput rises as the population falls, so extrapolating these numbers to a population that keeps growing would be misleading.

| Final observation at 1,440.125 min | CPU | CUDA | Difference relative to CPU |
|---|---:|---:|---:|
| Live cells | 489,827 | 489,721 | -0.02% |
| Dead cells awaiting removal | 575,883 | 574,621 | -0.22% |
| Live cells in the core | 62,052 | 62,272 | +0.36% |
| Median live radius (µm) | 789.11 | 789.44 | +0.04% |
| Mean nutrient | 0.265915 | 0.265831 | -0.03% |

These are means across three seeds. Counts are rounded to the nearest cell. Each run has the same weight. The largest relative differences between hourly means were 0.24% for living cells, 0.27% for total population and 0.031% for mean nutrient.

At five days the single CPU run ended with 26,432 live cells and mean nutrient 0.01726. CUDA ended with 27,503 live cells and mean nutrient 0.01687. The 1,071-cell difference is 4.05% of the CPU live count. This endpoint needs replication before drawing conclusions about bias.

![Mean hourly population and differences between CPU and GPU observations](one-day.svg)

The [trajectories](trajectories.csv) give population, spatial and nutrient measurements at every save. The core includes living cells within 500 µm of the origin. Median radius is the median distance of living cells from the origin. The nutrient statistic averages every voxel, including the region outside the spheroid.

These runs show engineering agreement on a small set of observables. They do not establish biological validity or statistical equivalence. The engines use different random streams. The CPU reference retains upstream OpenMP secretion on shared voxels, while CUDA uses a stable order within each voxel. Different cell choices and trajectories can result. There were no preset equivalence margins for the million-cell experiment. The [smaller protocol](../../../examples/spheroid/validation-protocol.md) has a separate purpose.

## Where the time went

The [Nsight Systems traces](gpu-trace.csv) cover two additional day runs. Between the first Y-axis sweep and the last advance kernel, the [traced interval](gpu-window.csv) spanned 16.52 s with snapshots, including 0.95 s with no recorded device work. Without saves the interval spanned 14.88 s with 0.36 s idle. This excludes startup and the final writer drain. The trace includes 11,521 diffusion updates, 2,881 mechanics updates and 721 phenotype updates. The table groups selected operations over the full trace. Only the 22 longest operation groups were retained per run. With saves off the process still reads population counters.

| GPU work | Saves off | Hourly saves |
|---|---:|---:|
| Neighbor forces, motility and position update | 6.627 s | 6.879 s |
| Y and Z diffusion sweeps | 2.961 s | 2.962 s |
| Secretion and uptake | 1.498 s | 1.495 s |
| X diffusion sweep | 1.148 s | 1.160 s |
| Device-to-host copies | Below trace cutoff | 0.620 s |
| Packing spatial geometry | 0.571 s | 0.572 s |
| Radix sort main passes | 0.531 s | 0.533 s |
| Diffusion key and mechanics packing | 0.508 s | 0.517 s |
| Phenotype kernel | 0.242 s | 0.242 s |

A separate [diffusion experiment](diffusion-variants.csv) tested retaining the last part of each Y or Z line on the SM during back substitution. Saving 80 values per thread in shared memory cut the combined sweep times by about 6% at 150³. It nearly doubled them at 620³. We kept the direct sweeps. These are isolated kernel timings and exclude the rest of the simulation.

An unprofiled seed 201 run spent 1.88 s capturing the 25 post-startup states, 0.111 s waiting for the previous writer and 0.025 s in final drain. Initial positions and the uniform field were already available on the host. In the pre-cleanup full-matrix control, the queue wait alone took 30.49 s. [Host phase timings](gpu-phases.csv) overlap device work. Adding the two tables would double count time.

The [CPU profile](cpu-profile.json) comes from a separate seed 201 run with the same OpenMP settings and the [timing patch](cpu-timing.patch). It retains upstream parallel secretion. These are elapsed host times. The mechanics and phenotype groups include the work scheduled around those updates.

| CPU phase | Elapsed |
|---|---:|
| Field and rule setup | 2.07 s |
| Cell CSV import | 6.00 s |
| Diffusion | 607.10 s |
| Secretion and uptake | 75.88 s |
| Phenotype, division and removal | 644.57 s |
| Mechanics | 1,526.59 s |
| Snapshot calls | 123.05 s |

## What consumed the memory?

The profiled build used a 96-byte resident cell. The [current layout](../nvlink/README.md#system-ram-and-growth) separates a 64-byte core from 32 bytes of mutable volume components. CUDA reserved two million slots so it could grow past 1.5 million cells. With output enabled this model uses 256 bytes per reserved slot plus the grid, model and scratch. [Allocation breakdown](../../gpu-space-decisions.md)

| Workload | Peak tracked allocations | Peak process VRAM |
|---|---:|---:|
| 1M starting cells, 2M slots, saves off | 414.0 MiB | 840 MiB |
| 1M starting cells, 2M slots, saves on | 520.8 MiB | 952 MiB |
| 90M fixed cells, 90M slots, saves off | 14.33 GiB | 14.75 GiB |

[Allocation peaks](gpu-allocations.csv) come from CUDA memory events. The [process readings](gpu-process.csv) sample the process ID through `nvidia-smi` every 50 ms in separate replays using a RAM-backed output directory. The samples include driver and context costs and can miss brief peaks. Timed runs use node-local XFS. Host RSS includes file-backed pages. A larger run can still require substantial host memory because the writer holds a complete captured frame.

## Short-run controls

The old preflight covers only 4.125 simulated minutes. It is especially sensitive to CPU frequency, initialization and file flushing. These are medians for a run that saved the initial and final states to node-local XFS. The A100 host uses eight allocated Xeon Gold 6326 cores. The CPU simulator uses 46 Xeon Gold 6542Y cores.

| Build and host frequency policy | Process | Process plus sync |
|---|---:|---:|
| Prior GPU, default | 10.346 s | 11.218 s |
| Prior GPU, performance | 3.026 s | 3.871 s |
| Before host cleanup, default | 1.339 s | 1.497 s |
| Before host cleanup, performance | 0.406 s | 0.743 s |
| Final GPU, performance | 0.395 s | 0.715 s |
| Upstream, performance | 20.741 s | 24.960 s |

With performance settings the short test reached **52.5× at process exit and 34.9× including sync**. Including sync brings the speedup below 50×. With saves off the median loop was 0.0378 s on CUDA and 6.559 s on the CPU. [GPU trials](short-runs.csv) include five runs per condition and seven each for the last two performance-mode runs. [CPU tuning](cpu-tuning.csv) includes the native parallel and ordered-secretion variants. Older shared-storage tests are [archived separately](../../../examples/spheroid/README.md#shared-storage-export-comparison).

### CPU placement and waiting policy

We checked the short tuning decision over 60.125 simulated minutes with saves disabled. We varied the OpenMP wait policy, thread binding and NUMA placement. The [measurements](cpu-affinity.csv) include the kernel governor observed at job start. Numeric wait values set `GOMP_SPINCOUNT` with passive waiting. Interleaved trials used `numactl --interleave=all`.

| Measured governor | 46 cores, spread, passive | 46 cores, spread, active |
|---|---:|---:|
| performance | 78.74 s (3 trials) | 78.36 s (3 trials) |
| powersave | 104.69 s (3 trials) | 79.28 s (3 trials) |

The fastest challenger in the first performance-mode screen used default placement, spread binding and active waiting. Over three trials it took a median 78.36 s (-0.5% relative to the settings used for the day runs). The powersave node is a separate control. Its timings are excluded from all CPU-to-GPU ratios.

## Reproduce the comparison

The [benchmark harness](https://github.com/matthewpeterkort/PhysiCell/tree/b64d312631facabb85cc8392556ca92adf7f1d53) contains the measured single-GPU application sources. The [72M run](sustained.md) used the [earlier host setup](https://github.com/matthewpeterkort/PhysiCell/tree/26bc3d6bb3d9c2fc889d52dea2f1097d914a8a67) with the same CUDA sources. See the [source and binary hashes](builds.csv) for each run. These measurements predate multi-GPU execution.

Use one Linux CPU allocation and one Linux A100 allocation. The measured GPU build used CUDA 13.0.2, C++20, libyaml 0.2.5 and `sm_80`. The upstream adapter replaces just `main.cpp`. The core and BioFVM remain at MathCancer 1.14.2. The upstream template builds with `-O3 -march=native -fopenmp`. The code in [upstream_reference.cpp](../../../examples/spheroid/upstream_reference.cpp) controls input, schedule and output.

```sh
python -m pip install -e . PyYAML
make -j8 CXXFLAGS="-O3 -march=icelake-server -std=c++20" \
  NVCC_FLAGS="-O3 -std=c++20 -arch=sm_80" project_gpu

upstream=$(mktemp -d)
git clone --branch 1.14.2 --depth 1 https://github.com/MathCancer/PhysiCell.git "$upstream"
test "$(git -C "$upstream" rev-parse HEAD)" = dbd3499250141b27600e91e501c54c46f68f2763
cp examples/spheroid/upstream_reference.cpp "$upstream/main.cpp"
make -C "$upstream" -f sample_projects/template/Makefile -j8 PhysiCell_custom_module_OBJECTS= all
```

Use a compatible `-march` target on other hosts. Request `--cpu-freq=Performance --cpu-bind=cores` on both Slurm allocations. For the CPU run, a short screen tried 23, 32, 40 and 46 threads, close and spread binding, and active and passive waiting. We repeated the two best candidates and chose the lowest median loop time. The winning stock settings were 46 threads, `OMP_PLACES=cores`, `OMP_PROC_BIND=spread` and `OMP_WAIT_POLICY=PASSIVE`. The harness sets those variables for its CPU child.

Run these commands on their respective nodes, from the repository root. Use fresh directories on the same class of storage. Saving all six day runs needs around 110 GB of combined output space.

```sh
for seed in 201 202 203; do
  python examples/spheroid/benchmark.py cpu "/tmp/cpu-day-$seed" \
    --executable "$upstream/project" --threads 46 --seed "$seed"
  python examples/spheroid/benchmark.py cpu "/tmp/cpu-loop-$seed" \
    --executable "$upstream/project" --threads 46 --seed "$seed" --no-snapshots
done

for seed in 201 202 203; do
  python examples/spheroid/benchmark.py cuda "/tmp/cuda-day-$seed" \
    --executable ./project_gpu --seed "$seed" --capacity 2000000
  python examples/spheroid/benchmark.py cuda "/tmp/cuda-loop-$seed" \
    --executable ./project_gpu --seed "$seed" --capacity 2000000 --no-snapshots
done
```

For a single run set `--minutes 4`, `--minutes 360` or `--minutes 7200` and use seed 201. To replay the full-matrix GPU control, add `--snapshot-format legacy` to the CUDA command with a fresh directory. Use `--prepare-only` to generate the inputs without a simulator.

### Inputs and timing

- The [model](model.yaml) and [rule](nutrient-depletion.csv) are the day case for seed 201 with local input folders. The [generator](../../../examples/spheroid/experiment.py) orders integer lattice sites by squared radius with x, y and z breaking ties. The one-million-row CSV has SHA-256 `4d219441b6d2d15e2d8f09376e9a8bb13b59444271fbf6a24f7859bd78a2f547`. Each engine reads the same positions. Only the upstream adapter needs the generated XML.
- The closed 3,000 µm cube contains 150³ voxels with one dimensionless nutrient. The diffusion, mechanics and phenotype intervals are 0.125, 0.5 and 2 minutes. Both engines update while time is less than or equal to the configured end, so a 1,440-minute setting finishes at 1,440.125. There is one numbered save at 1,440 and a separate final frame.
- [benchmark.py](../../../examples/spheroid/benchmark.py) measures launch through child exit. It times `fsync` on each output file and its directory separately when saves are enabled. Input generation, scheduler wait, compilation, hashing and analysis are outside both timers. The simulator loop starts after initialization. The saved version includes writer waits, periodic output and the final save. Use the run without snapshots for the compute comparison. The upstream process still copies its input files into the output folder. The CUDA executable saves a small run summary. No direct GPU-to-storage path is used.
- The output byte count includes each file in the run directory, including any configuration copies. GB is decimal. MiB and GiB are binary. The experiment used node-local storage on separate machines. Cache state, device performance, CPU architecture and the output formats all affect elapsed time.
- Replays under Nsight and `nvidia-smi` are separate from the timing trials. Binary hashes identify the built executable for each job. The source digest in [builds.csv](builds.csv) covers `Makefile` and files under `src/`, sorted by relative path. Each digest input is the path in UTF-8, one zero byte and file contents. The CUDA-only digest uses the same procedure restricted to `src/cuda/`. For wall-budget trials these are the uploaded sources before instrumentation.

### Output verification

The [91 saved frame hashes](snapshot-sha256.csv) cover the 4-, 60-, 360- and 1,440-minute settings for seed 201 and the 1,440-minute setting for seeds 202 and 203. Hashes cover the reconstructed little-endian FP64 matrices in row-major order, the cell labels as sorted-key JSON, and each ordered adjacency list as stable IDs in the legacy text representation. Timing fields and filename differences are excluded. [Forced events and imports](event-checks.csv) compare complete legacy MAT and text graph files with the earlier GPU executable. [Portable reader checks](../../../tests/test_snapshot.py) cover old formats, signed zero, partial vectors and malformed files.

To compare output against the CUDA digests, run the [verifier](verify_outputs.py) after the simulation. It accepts either GPU format. Use `--seed 202` or `--seed 203` for the other one-day runs. It reconstructs the full matrices for one frame at a time. The hashes are exact checks on this build and configuration. A different GPU or toolchain can change floating-point results.

```sh
python docs/benchmarks/spheroid/verify_outputs.py /tmp/cuda-day-201/output
```

[One-hour capacity runs](sustained.md) use a larger domain with room for growth. The [90M fixed-population benchmark](../../scale-benchmark.md) uses five substrates, 90M slots, a different model and a much shorter horizon.
