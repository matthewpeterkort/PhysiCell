# How much fits on one CUDA host?

Start with one GPU for a growing spheroid. Use multiple cards for a population that needs the extra memory, then check whether the shorter loop offsets the cost of setup and communication. On the 90M fixed fixture, seven A100s cut a 0.613 s loop to 0.253 s. The whole process took 2.501 s with seven GPUs and 2.320 s with one. A longer run changes that tradeoff.

On the [five-day spheroid with hourly snapshots](five-day.md), one A100 finished in 49.11 s through file sync. [Keeping small phases local](five-day.md#keeping-small-phases-local) cut the seven-card median from 99.44 s to 60.30 s. All 609 snapshot files matched. The population peaked early and spent most of the run below one million cells.

## Choose the workload

- The [growing spheroid](../spheroid/README.md) starts from a CSV lattice. It exercises nutrient-dependent behavior, division, death, removal, movement and hourly output. Its output includes all cell values and contact graphs. Use it to compare simulation results and time through file sync.
- The [fixed workload](../../../config/scale_a100_90m.yaml) generates three types at approximately constant density. It runs five substrates and moving cells with no growth, death, rules, cell interactions, automated springs or snapshots. A 12-step run covers **7.2 simulated seconds**. Use it to examine memory and kernel scaling. It cannot establish long-run growth capacity.

## System RAM and growth

### Loading the 90M-cell CSV

For the [spheroid](../spheroid/README.md), [job 11678363](import-90m.csv) isolates startup on one A40. It uses seed 201, a 90M-row lattice, 180M slots and 15 µm mechanics bins. Snapshots and host offload are disabled. The model runs just two diffusion steps, one mechanics step and one phenotype update. The input file already exists when the timer starts.

| Five paired trials, median | Before | After |
|---|---:|---:|
| Host model preparation | 12.559 s | 7.939 s |
| Time from start to resident population | 14.021 s | 8.878 s |
| Simulation loop | 1.124 s | 1.124 s |
| Process | 15.499 s | 10.348 s |
| Peak host RSS | 5,680 MiB | 3,105 MiB |

The [importer](../../../src/engine/resident_population_setup.cpp) now stores the dense type index separately. It can skip 30 host bytes per cell in this case, or 2,700,000,000 bytes in total. Saving snapshots still retains all three FP64 orientation components. The [CUDA tests](../../../tests/test_column_storage.py) compare imported state with snapshots on and off, including mixed generated and imported rows, overrides and distributions. Job 11678362 passed Compute Sanitizer and matched a pinned build after voxel crossings.

The two resource runs matched all three final fingerprints and had no outside or nonfinite cells. Both peaked at 23,694 MiB of process VRAM. The separate timed runs alternate build order and omit the final scan. The reported host model time is part of startup. Field upload and preparation can overlap.

### Placing cell columns

On one GPU or several peers, the [allocator](../../../src/cuda/population/column_storage.cuh) backs spare rows before births and returns unused pages after compaction. The previous contact graph and any pending removals keep the rows they still need. A startup warning flags a reservation that could exhaust a GPU before every slot is filled. See the [allocation rules and telemetry](../../engine-architecture.md#capacity-and-mechanics-settings) for eligibility and limits.

[Regrowth tests](../../../tests/test_column_storage.py) start with 210,003 cells, remove 140,002 and then grow to 280,004. The tests check saved IDs and contact data through page release and reuse. ARC job 11678353 ran the CUDA tests and Compute Sanitizer on an A40. Reserving 400M slots triggered the growth warning in a separate check. The small population produced the same output as with 2M slots. The measurements below predate page reclamation and the wider contact IDs.

On one A40, the 120-minute spheroid grew from 1,000,000 to 1,179,483 cells. The runs reserved two million slots and wrote four compact snapshots to local XFS. In [job 11678023](ram-runs.csv) these are medians of five interleaved timings per mode. A separate [resource pass](ram-gpus.csv) sampled process VRAM every 100 ms. The simulator's peak resident set size (RSS) measures host memory.

| Placement | Process VRAM | Host RSS | Loop | Through file sync |
|---|---:|---:|---:|---:|
| Fully backed baseline, `3e3871c` | 798 MiB | 415 MiB | 5.896 s | 6.088 s |
| Default, back columns during growth | 632 MiB | 415 MiB | 5.889 s | 6.080 s |
| Default plus `--host-columns on` | 570 MiB | 506 MiB | 5.886 s | 6.099 s |
| Both plus `--host-volume-slots 1500000` | 572 MiB | 553 MiB | 5.943 s | 6.175 s |

All 24 runs produced identical SHA-256 digests of the snapshot files. The comparison excludes `run.json`, which records elapsed time. The measured build pinned 48 bytes per slot in this model. The [64-bit ID change](../../engine-architecture.md#cell-identity-and-limits) adds four bytes per slot for saved contact IDs. The host option moves pressure, orientation, contact counts, contact IDs and the mutable apoptosis rate to system memory. The GPU still computes every update. At this size the separate volume tail needed enough transfer buffers to erase its VRAM benefit.

At ten times the input, the spheroid grew from 10,000,000 to 10,922,843 cells in 60 configured minutes with 20M slots and three snapshots. [Job 11678025](ten-million-runs.csv) measured five interleaved repeats. [Job 11678029](ten-million-gpus.csv) repeated each placement for resources with frame decoding disabled. This keeps the Python parent's analysis buffers out of child process peak RSS. The files matched by SHA-256 across all 28 runs. These two jobs straddle a bounds-check change. The second job ran the revised checks and reproduced all snapshot files.

| Placement | Process VRAM | Host RSS | Loop | Through file sync |
|---|---:|---:|---:|---:|
| Fully backed baseline | 5,496 MiB | 1,052 MiB | 25.094 s | 26.669 s |
| Default | 3,494 MiB | 1,053 MiB | 25.093 s | 26.677 s |
| Default plus host columns | 2,990 MiB | 1,968 MiB | 25.086 s | 26.940 s |
| Both plus 15M host volume slots | 2,832 MiB | 2,426 MiB | 25.199 s | 27.171 s |

Deferring physical backing alone saved 36.4% of process VRAM. Adding both host options saved 48.5% against the same baseline at a 1.9% increase in median end-to-end time. Host allocation is by reserved slots. The reduction in device memory depends on how many rows would have been physically backed.

The [90M A40 trials](fixed-columns.csv) explain why movement stays in VRAM. The baseline took 3.982 s in the loop. Offloading retained motility took 10.147 s. Offloading velocity history took 11.512 s. A separate phase clock in host RAM saved 686 MiB but increased whole-process time from 4.683 to 4.948 s. Five interleaved runs followed a separate fingerprint check in each case. These were experiments, and those switches are absent from the CLI.

## How 600 million cells fit

The fixed fixture starts at exact volume equilibrium. [The sharing check](../../../src/cuda/population/volume_equilibrium.h) requires a fixed point of the FP64 update and excludes changes that could make individual values differ. Four volume components then occupy 32 bytes per type. Compared with one record per cell this saves **17.88 GiB at 600M**. In [job 11677926](placement.csv) the field, cell and volume fingerprints matched the per-cell implementation at 600M after 12 steps and at 90M after 500 steps.

Before motion storage was reduced, the 600M rolling-slab run used 79,924 MiB (78.05 GiB) on a single A100. That is 139.7 bytes per cell including the grid, scratch and CUDA overhead. The following values are calculated from row widths and grid dimensions. The process peak was sampled separately.

| Allocation | Approximate GiB |
|---|---:|
| 64-byte core record | 35.76 |
| Position and two grid indexes | 17.88 |
| Retained motility | 13.41 |
| Rolling geometry shared with two 32-bit keys | 4.47 |
| Two index arrays sized to the 882³ mechanics grid | 5.11 |
| Five FP64 concentrations on 294³ voxels | 0.95 |
| Other scratch, tables, padding and runtime overhead by subtraction | 0.47 |

The later [motion layout](motion-layout.csv) also skips the three FP64 values of a nonmotile, zero-initialized type when its slots are fixed. On one A40 at 90M, the slab peak fell from 12,202 to 11,516 MiB at a median 3.999 s in both loops. Job 11678057 checked saved values for all eight combinations of enabled motility across three types. The [exploratory runs](generated.csv) tested precomputed secretion inputs separately. No secretion approximation shipped.

[Job 11677930](placement.csv) took 4.122 s in the loop and 6.958 s for the process, medians of two timed trials. There was one slot per cell. A dividing model needs spare slots, writable volumes and potentially other columns. A contact graph also keeps geometry alive across steps.

## Scaling on A100s

The [first scaling series](runs.csv) used one host with seven visible A100-SXM4-80GB cards. The same allocation served every GPU count. A separate [state check](checks.csv) preceded each set of timings. Job 11677910 used the earlier per-cell volume layout.

| Fixed population | GPUs | Median loop | Median process | Timed trials |
|---|---:|---:|---:|---:|
| 90M | 1 | 0.613 s | 2.320 s | 5 |
| 90M | 2 | 0.398 s | 2.150 s | 5 |
| 90M | 4 | 0.308 s | 2.234 s | 5 |
| 90M | 7 | 0.253 s | 2.501 s | 5 |
| 1,000,000,002 | 4 | 2.934 s | 5.421 s | 3 |
| 1,000,000,002 | 7 | 2.329 s | 5.047 s | 3 |

The [startup experiment](startup.csv) varied the number of visible cards and the number used. In three 90M trials with the earlier layout, one visible and active A100 took a median 0.348 s to start and 0.613 s in the loop. One active card with seven visible took 1.316 s to start and 0.613 s in the loop. Seven active cards took 2.090 s to start, 0.257 s in the loop and 0.772 s elsewhere in the process. The [CUDA API trace](startup-api.csv) is a separate diagnostic. Hide unused cards when measuring launch time.

For a longer, fixed-work comparison, [job 11677941](placement.csv) repeated the same 90M geometry with 500 diffusion steps (five minutes simulated). It also timed 450M over the short interval. Each entry is the median of three trials. The cell, volume and field fingerprints matched across all four device counts for each workload. All seven devices were visible to the application in every trial.

| A100s used | 90M, five minutes, loop | 90M, process | 450M, 7.2 seconds, loop | 450M, process |
|---:|---:|---:|---:|---:|
| 1 | 20.190 s | 22.105 s | 3.001 s | 5.491 s |
| 2 | 12.752 s | 14.682 s | 1.916 s | 4.130 s |
| 4 | 8.892 s | 11.004 s | 1.306 s | 3.598 s |
| 7 | 7.229 s | 9.652 s | 1.054 s | 3.627 s |

In a longer [seven-card run](runs.csv), job 11677864 advanced 1,715,200,002 cells for 25 simulated minutes. The loop took 652.311 s and the process 655.335 s. Startup and shutdown accounted for 0.46% of elapsed time.

The [later series](placement.csv), job 11677941, shared constant volumes, reused partition storage and enabled a lower-memory movement path. The table gives medians of timed trials. The peak is the busiest card in each timed run.

| Fixed population | GPUs | Bin width | Geometry | Loop | Process | Max MiB per GPU | Trials |
|---|---:|---:|---|---:|---:|---:|---:|
| 90M | 7 | 10 µm | Spatial | 0.250 s | 2.512 s | 2,948 | 3 |
| 600M | 7 | 10 µm | Spatial | 1.377 s | 3.876 s | 17,078 | 2 |
| 2.4B | 7 | 15 µm | Spatial | 5.280 s | 8.520 s | 66,452 | 2 |
| 2.7B | 7 | 15 µm | Spatial | 5.954 s | 9.336 s | 74,702 | 2 |
| 4,000,000,002 | 7 | 15 µm | Rolling slab | 458.379 s | 461.970 s | 75,546 | 1 |
| 4.2B | 7 | 15 µm | Rolling slab | 516.332 s | 519.962 s | 79,300 | 1 |

**The 4.2B run failed the zero-outside check.** It retained 4,200,000,000 live cells and recorded zero nonfinite values, but one cell was outside the domain. The extra final-state scan brought the checked loop to 519.321 s. The separate timed run omitted that scan. The engine used fused movement and shared keys under memory pressure, with 71 geometry windows per mechanics pass. This result measures capacity only. The 2.7B spatial result had zero outside and matched an earlier run's fingerprints.

### What changed near capacity

The earlier lower-memory mode fused neighbor evaluation and movement. A [two-card Nsight Systems trace](slab-profile.csv) reproduced the slowdown. At 1,000,000,002 cells, separate movement fit in memory and the loop took 11.395 s. At 1,150,000,002, the loop took 76.225 s. On the second GPU, fused mechanics accounted for 60.668 s, gathering geometry for 12.265 s, and secretion for 1.370 s. The two cards ran concurrently. Adding their kernel times would double-count elapsed time. No cell state was offloaded to system memory in these tests.

[Commit 428d1f4](https://github.com/matthewpeterkort/PhysiCell/commit/428d1f43cb45de67b21f883afd1f2563f1ce76e1) changed the pressure path. If the largest geometry and its forces fit together, it reuses the dead key buffer and lets each GPU gather and move its own dense slots. At that revision, an oversized window could still trigger fused peer movement. [Controlled tests](force-window.csv) on two A100s showed that just splitting the kernel could make the loop slower. Keeping both data gathering and movement local was decisive.

| 1,150,000,002 cells on two A100s | Loop | Process | Peak per card | Timed trials |
|---|---:|---:|---:|---:|
| Earlier fused path, job 11677933 | 77.693 s | 80.450 s | 76,916 MiB | 1 |
| Window with local gathering and movement, job 11678039 | 9.370 s | 12.063 s | 76,640 MiB | 1 |
| Integrated build with motion savings, job 11678081 | 9.347 s | 11.912 s | 72,252 MiB | 5 |

The [integrated trials](placement.csv) matched the previous cell, field and volume fingerprints. The 4.2B measurement above predates this change. Its speedup cannot be inferred from the two-card result.

### What happens when a force window cannot fit

The current multi-GPU slab path requires either full velocity storage or enough scratch for the geometry **and** the center forces. It warns once if the full column cannot fit. The [planner](../../../src/cuda/population/slab_layout.h) checks all layers before any movement and narrows windows as needed. If even one layer plus its required neighbors cannot fit, it reports required and available bytes and stops. The single-GPU path still supports fused movement.

[Job 11678138](window-guard.log) tested the memory limits on two A100s. At 1,150,000,002 cells the full 27.6 GB velocity column did not fit. The checked loop completed in 9.55 s using 69 windows per mechanics pass, with the same three fingerprints as before. In a separate test binary we forced the velocity allocation to fail. At 3M cells the planner narrowed 11 windows to 15 and matched the reference. A concentrated 30,000-cell case stopped before movement with 440,832 bytes required and 240,000 available. The [host tests](../../../tests/test_population_limits.cpp) also check exact fit and one byte short.

[Job 11678164](window-replay.jsonl) replayed the 4.2B input with the new guard on seven A100s. The checked loop took 163.115 s and the maximum process sample was 74,722 MiB per GPU. This improved on the prior 519.321 s checked loop, but the spatial path at 2.7B still took only 6.543 s with the same number of steps and the final scan. The 4.2B run reproduced all three fingerprints and the outside cell. The driver returned a failure and skipped timed repeats. The 2.7B control passed.

### Distributing force windows across the GPUs

The earlier allocator split the entire workspace evenly among the GPUs. When mechanics reused it for smaller arrays, the beginning of an array could sit almost entirely on one card. That concentrated many peer reads on the same device. After sorting, the [workspace](../../../src/cuda/device_buffer.cuh) now divides each of the two position arrays, the pair data and any temporary forces among the GPUs. The [slab planner](../../../src/cuda/population/slab_plan.cuh) includes page alignment in its budget. The next sort reuses the combined range.

The [phase measurements](pressure-phases.csv) use a diagnostic build that forces the low-memory path on a 600M-cell input that also fits in full. On seven A100s, redistributing the arrays cut force evaluation from 2.279 to 0.516 s and the checked loop from 4.665 to 2.667 s. For generated cells with [provably fixed volume and type](../../../src/cuda/population/volume_equilibrium.h), the [secretion kernel](../../../src/cuda/population/secretion.cuh) can also read the initial volume by type. This cut secretion from 0.317 to 0.081 s and the loop to 2.432 s. All three tests used 11,098 MiB per card and matched the cell, volume and field fingerprints. These are single diagnostic runs. Growing cells still read their own volumes.

**Two A100s, five paired timings per configuration.** [Job 11678354](pressure-pairs.csv) alternated the build with the memory guard and the build with both optimizations. Both used 10 µm bins. Trial zero on each build checks the state separately. All three fingerprints matched at each size, and both builds reported zero outside and zero nonfinite values. Peak process VRAM was unchanged within each pair.

| Fixed cells and layout | Loop before | Loop after | Process before | Process after | Peak per GPU |
|---|---:|---:|---:|---:|---:|
| 90M, spatial | 0.389 s | 0.336 s | 1.099 s | 1.062 s | 8,816 MiB |
| 90M, slab | 0.532 s | 0.383 s | 1.252 s | 1.097 s | 7,442 MiB |
| 1,150,000,002, slab | 9.355 s | 6.500 s | 11.906 s | 9.183 s | 72,252 MiB |

**Seven A100s, 15 µm bins.** In [job 11678349](capacity-release.jsonl), 2.7B fixed cells passed the checks and took a median 4.673 s in the loop and 8.090 s end to end across five trials. The largest per-card sample was 71,758 MiB. These fixtures run 12 diffusion, three mechanics and two phenotype updates with snapshots off.

The **4.2B check still failed**. Its three fingerprints and the single outside cell were unchanged. The check finished in 16.764 s in the loop and 21.123 s in the process, at 74,722 MiB per GPU. The driver skipped all timed trials. This measures the cost of detecting the invalid result. The separate [five-day snapshot replays](snapshot-release.jsonl) on one and seven cards matched all 609 files from the growing spheroid.

### One outside cell at both 4B and 4.2B

[Four diagnostic runs](wall-probe.csv) generated the original cell IDs and retained those initially within 30 or 90 µm of any face. A single A40 reproduced the same crossing at both thicknesses for each domain size. These reduced populations isolate the boundary behavior. The full-population counter reports how many cells were outside and does not record their IDs.

In the 4.2B geometry, ID 3,326,008,078 began 0.0168 µm from the lower Z face and 0.0346 µm from the upper Y face. The [wall force](../../../src/cuda/cell/forces.cuh) acts on the closest face, which was Z. The first Y displacement was 0.08765 µm, leaving the cell 0.05309 µm outside the domain. The [voxel lookup](../../../src/cuda/cell/motion.cuh) marked it outside. The model has a repulsive wall, with no hard clamp. Changing the force law or clamping a crossing would change the model.

## Growth on four GPUs

[Job 11677866](growth.json) started 265M cells from a 16 µm lattice, reserved 640M slots and disabled snapshots. A one-hour loop limit stopped the simulation at 840 simulated minutes. The [sampled population](growth.csv) peaked at 445,130,103 at minute 510. At the end, 175,245,580 cells were alive and 205,873,863 dead. No cell was outside and the final observation found no nonfinite values. The loop took 3,602.49 s, the process 3,655.86 s, host RSS reached 16.53 GiB and the maximum process sample on a card was 38,024 MiB. The run wrote a summary only.

The [input generator comparison](lattice.csv) includes a byte-identical 265M-cell CSV with SHA-256 in the job record. Generation time is separate from simulation time. For the measured run the [wall-limit patch](../spheroid/wall-limit.patch) stopped the loop, and the GPU used 15 µm bins and spatial work. The starting radius was 6,375.37 µm. No matched upstream CPU result exists at this size.

### Limits on the growing model

The 16 µm lattice is embedded in a box whose half-width is 1.5 times the starting radius, rounded up to 20 µm. With 15 µm mechanics bins, the current signed voxel index permits at most 1,290 bins per axis in a cube. The last compatible half-width is 9,660 µm. Counting lattice sites inside the resulting 6,440 µm radius gives **273,142,677 starting sites**. Cells can divide within that box. This limit is specific to the [spheroid generator](../../../examples/spheroid/experiment.py) and [grid indexing](../../../src/cuda/population/spatial_index.cuh). The default 10 µm bins give a different bound.

## A40 connectivity

The production [device group](../../../src/cuda/parallel/device_group.cu) requires direct peer access and native peer atomics in both directions for every selected pair. On one tested eight-card A40 host, all 56 directed pairs allowed peer reads and writes and none supported native peer atomics. An isolated [PCIe probe](placement.csv) restricted to a fixed workload without remote atomics measured 3.983 s on one A40 versus 4.484 s on two at 90M. At 330M, one trial per configuration took 14.610 s and 32.306 s respectively. The release keeps the atomic capability check.

The [port inventory](ports.csv) found one active 100 Gbit/s InfiniBand port on each of 12 A40 servers and one 200 Gbit/s port on each of the two A100 servers. Between one pair of A40 servers the [RDMA test](rdma.csv) moved 1 GiB per trial in 1 MiB writes. The medians of five trials per direction were 98.75 and 98.75 Gbit/s for host buffers, and 98.75 and 96.95 Gbit/s for GPU buffers with DMA-BUF. The two A100 hosts reached 194.35 and 187.94 Gbit/s with host buffers. Directional tests ran separately. The [staged comparison](staged.csv) used MPI over IP on InfiniBand. Its transport also changed, so it cannot isolate the cost of staging alone.

These figures describe one pair at a time. The GPUs on a server share the link. The simulator currently runs on one host. [Cross-host partitioning](../../../TODO.md#multi-gpu) remains open.

## Reproduction

Build on Linux with the [documented prerequisites](../../../README.md#build-and-run). The ARC builds used CUDA 13.0.2, C++20 and `-O3` targeting `sm_80` on A100 and `sm_86` on A40. Use a scheduler allocation with the requested devices visible. The following examples run from the repository root.

```sh
make -j6
make check-gpu
make check-gpu-memcheck
make check-multi-gpu
python3 scripts/benchmark_multi_gpu.py --gpus 1 --cells 600000000 --geometry slab --repeats 2
python3 scripts/benchmark_multi_gpu.py --gpus 7 --cells 2700000000 --bin-width 15 --repeats 2
python3 examples/spheroid/benchmark.py cuda run-a40 --executable ./project_gpu \
    --population 1000000 --capacity 2000000 --minutes 120 --interval 60 --seed 201 --host-columns
```

The [scale driver](../../../scripts/benchmark_multi_gpu.py) changes the edge and cells per type, retains the timestep schedule, and writes a configuration digest. A checked run computes counts and 64-bit state fingerprints before timing. If any cell left the domain, the driver prints the checked result and exits with a failure before timed trials. This is a condition of the fixed workload. The engine still follows the configured boundary model. These checks cover positions, phase, identity, velocity history, radius, volume, field concentration and selected flags. They cannot establish biological equivalence or prove that every possible state matches. For the growing fixture, compare the actual snapshots as well. [The allocator tests](../../../tests/test_column_storage.py) force 300,003 births, one-slot exhaustion, removal chains and contraction to zero.

In job 11678028, all 14 Compute Sanitizer memcheck launches completed with zero reported errors. They covered the burst and overflow cases, disjoint removal chains, co-occurring births and deaths, dense and spatial ordering, an empty slab run and a 1M-cell growing model with both host options and full output. The old tail must remain readable while filling vacancies. After capture, projected reads are limited to that frame's population. The [test target](../../../Makefile) runs the allocation and compaction cases under memcheck. The [one versus two GPU suite](../../../tests/test_multi_gpu.py) also verifies snapshots when only the multi-GPU run uses host columns.

The [build manifest](builds.csv) records program and executable hashes. Program hashes cover `Makefile` and the files under `src/` in sorted path order. For each file, hash the relative path, one NUL byte and the file contents. [Kernel timings](kernel-times.csv), [overlap](overlap.csv), [NVLink samples](nvlink-samples.csv), [peer copies](peer-copy.csv), [PCIe copies](pcie-copy.csv), [volume placement](growth-placement.csv), [one-day parity](day.json) and [writer tests](writer.csv) are separate measurements. GPU memory uses process peaks sampled by the driver. Summing per-device peaks gives an upper bound because peaks can occur at different instants.
