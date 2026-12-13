# Five simulated days with hourly snapshots

For this synthetic spheroid, **one A100 finished in 49.11 s**. With seven cards, [keeping small phases local](#keeping-small-phases-local) reduced elapsed time from 99.44 s to 60.30 s in a paired comparison. The original seven-card measurement was 99.02 s on [ce1faf8](https://github.com/matthewpeterkort/PhysiCell/commit/ce1faf8de56ad194e992e3405bcd4eee9b8ddefb). The seven-GPU process spent 0.033 s waiting for the previous writer and 0.035 s on the final file sync. The extra elapsed time came mainly from advancing the simulation.

The model starts with one million cells in two million slots. The largest hourly observation was 1,677,324 cells at hour 9. By day three only 252,604 remained. By the final step only 59,900 remained, including dead cells awaiting removal. This is a test of population churn and output. It spends much of its time with little work per GPU.

## Same input and schedule

ARC job 11678037 alternated five timed trials per GPU count within one allocation of seven A100-SXM4-80GB cards and eight host cores. The process saw only the devices used in that trial. The CPU column comes from the [earlier upstream run](../spheroid/runs.csv), job 11677673, using PhysiCell 1.14.2 on 46 Xeon Gold 6542Y cores. Both jobs used seed 201, the same starting CSV and rule, performance CPU frequency, and node-local XFS. Both wrote the initial state, 120 hourly states and the final state at 7,200.125 simulated minutes.

| Metric | Upstream, 46 cores | One A100 | Seven A100s |
|---|---:|---:|---:|
| Simulation loop | 7,321.53 s | 48.67 s | 96.04 s |
| Process | 7,333.52 s | 49.07 s | 98.99 s |
| File sync after exit | 1.422 s | 0.036 s | 0.035 s |
| Through sync | 7,334.94 s | 49.11 s | 99.02 s |
| Simulated minutes per wall second through sync | 0.982 | 146.61 | 72.71 |
| Observed ratio through sync | 1× | 149.4× | 74.1× |
| User CPU time | 103,814.35 s | 8.03 s | 26.49 s |
| System CPU time | 285.68 s | 7.40 s | 10.53 s |
| Peak process RSS | 9,514.2 MiB | 551.7 MiB | 1,642.0 MiB |
| Busiest card, process VRAM | — | 908 MiB | 586 MiB |
| Sum of per-card peaks | — | 908 MiB | 3,622 MiB |
| Mean sampled GPU utilization | — | 91.29% | 64.35% |
| Output including run summary | 65.69 GB | 15.70 GB | 15.70 GB |
| Final live / dead | 26,432 / 31,269 | 27,503 / 32,397 | 27,503 / 32,397 |

Five timed single-GPU runs ranged from 49.02 to 49.44 s through sync. The seven-GPU range was 98.77 to 99.23 s. The CPU result is one observation. Each GPU timing and host resource figure is an independent median of five trials. GPU memory and utilization come from a separate 100 ms sampling pass per configuration. Summed peaks bound simultaneous usage from above for the observed samples. A sampler can miss short peaks. Utilization covers the whole board. The [raw timing rows](five-day-runs.csv) include CPU time, RSS, filesystem block accounting, launch counts and hashes. Filesystem counters exclude cached reads and do not measure DRAM or PCIe bandwidth. See [device samples](five-day-gpus.csv) and [build hashes](builds.csv).

The CPU writes full matrices and text graphs. CUDA writes compact data and binary graphs. The difference in output size contributes to the end-to-end ratios. See the [one-day format control](../spheroid/README.md#how-much-came-from-changing-the-output-format). The CPU and GPU trajectories differ. One seed cannot establish statistical equivalence.

## Time inside the GPU process

| Wall measurement | One A100 | Seven A100s |
|---|---:|---:|
| Startup including initial capture | 0.352 s | 2.287 s |
| Loop after subtracting the next four rows | 42.840 s | 91.432 s |
| Capture of subsequent snapshots | 5.685 s | 4.415 s |
| Waiting for a previous writer | 0.039 s | 0.033 s |
| Explicit CUDA shutdown | 0.090 s | 0.110 s |
| Waiting for the last writer | <0.001 s | <0.001 s |
| Process time outside startup and loop | 0.051 s | 0.659 s |

The residual includes kernel execution, submission, inter-device dependencies and waits. Capture can wait for previously enqueued CUDA work. The writer runs concurrently, including during shutdown. A short queue wait measures how little the previous writer blocked the simulation. It does not measure how long the writer worked. Independent medians need not add to the median total.

The extra seven-GPU [host column](README.md#system-ram-and-growth) resource pass took 107.55 s through sync, used 1,733 MiB of host RSS and peaked at 554 MiB on its busiest card. Its default-placement counterpart took 99.95 s, used 1,642 MiB and peaked at 586 MiB. These two samples favor keeping the columns in VRAM for this workload.

## What actually blocked the seven GPUs

Job 11678086 repeated the five-day run on node-local XFS. These are the first uninstrumented resource passes, with process memory sampled every 100 ms. The timer includes process exit and, for saved runs, an explicit sync of each file and its directory. The check after the timer removed the generated files.

| Output | Frames | Loop | Capture | Prior writer wait | Final sync | Total | Files on disk |
|---|---:|---:|---:|---:|---:|---:|---:|
| No snapshots | 0 | 91.20 s | 0 | 0 | none | 94.40 s | Run summary only |
| Compact endpoints | 2 | 92.30 s | 0.036 s | 0.003 s | 0.001 s | 94.76 s | 0.123 GB |
| Hourly compact | 122 | 96.35 s | 4.47 s | 0.033 s | 0.035 s | 98.83 s | 15.70 GB |
| Hourly full MAT and text graphs | 122 | 119.12 s | 15.86 s | 11.67 s | 0.054 s | 122.38 s | 65.91 GB |

Across three trials each, the no-snapshot control took a median 93.66 s through exit with a range of 92.98 to 94.40 s. Endpoints took 94.76 s through sync with a range of 93.92 to 94.87 s. Those ranges overlap. The hourly modes above have one uninstrumented resource pass each. [Raw timings](output-timing.csv) · [GPU measurements](output-devices.csv) · [Bytes by file type](output-sizes.csv)

Separate profiling runs used CUDA events on the primary stream around each stage, including dependent peer launches and joins. The program read the events at hourly boundaries and after the last step. These intervals include gaps between dependent kernels. The host submission timers overlap device execution, especially when the host waits for earlier work. Adding the host and device columns would double count time.

| Stage | Calls | One A100, compact | Seven A100s, compact | Seven A100s, full matrices |
|---|---:|---:|---:|---:|
| Diffusion | 57,601 | 21.25 s | 36.83 s | 36.85 s |
| Secretion index | 14,401 | 1.93 s | 10.52 s | 10.52 s |
| Secretion and uptake | 57,601 | 3.68 s | 4.17 s | 4.17 s |
| Phenotype | 3,601 | 0.52 s | 1.40 s | 1.39 s |
| Division, removal and compaction | 3,601 | 1.34 s | 1.33 s | 1.28 s |
| Mechanics index | 14,401 | 2.50 s | 18.26 s | 18.16 s |
| Geometry, forces and fused motion where enabled | 14,401 | 13.58 s | 10.63 s | 10.63 s |
| Separate movement | 14,401 on seven GPUs | Included above | 9.10 s | 9.10 s |
| **Sum of measured stages** | | **44.80 s** | **92.25 s** | **92.09 s** |

Diffusion and the two index builds explain 39.94 s of the 47.46 s difference in measured stages. In the seven-GPU compact profile, the residual after the explicit snapshot and shutdown timers was 92.96 s. The stage timers cover 92.25 s of that residual. The other 0.71 s includes work between intervals. [Stage measurements](phase-timing.csv)

The compact writer worked for 7.63 s in the background. Writing cell data accounted for 6.33 s. Full matrices raised these figures to 64.84 s and 56.14 s. The writer overlapped most of that work with timesteps. Even the run with no snapshots took over 90 s. A faster device-to-disk path alone could not remove that baseline. [Readback and writer timers](writer-timing.csv)

The [final fingerprints](output-checks.csv) matched in all three profiles. The compact files passed all 609 hash checks. For both formats we checked counts and times for every manifest and compared decoded cells and nutrient arrays at the initial state, hours 1 and 8, and the final state. This sampled comparison does not cover every graph edge across formats.

## Keeping small phases local

ARC job 11678164 repeated the five-day input on the same seven A100s. In the earlier build, every diffusion sweep dispatched kernels on all seven GPUs, then joined their streams. Sorting a small population also required a partition scan and a host read of the boundaries before each local sort. These costs persisted as the population shrank.

The revised scheduler keeps small fields and sorts on the primary GPU. Once the compacted population fits in its first memory stripe, small cell updates can run there too. The other cards still participate when the work is large. The [four-GPU diagnostics](scheduling.csv) compare alternatives on the same inputs. Moving every cell calculation to the primary in the five-day probe took 62.35 s in the loop. Limiting that change to a small active prefix took 57.26 s. Each diagnostic was one instrumented run.

The table compares uninstrumented trials with 122 compact snapshots, including file sync. Each row is a median of five paired trials. The order within pairs reversed on successive trials.

| Seven A100s | Earlier scheduling | Revised scheduling |
|---|---:|---:|
| Loop | 96.48 s | 57.23 s |
| Process through sync | 99.44 s | 60.30 s |
| Range through sync | 98.83 to 99.68 s | 59.17 to 60.71 s |
| User CPU time | 26.45 s | 10.45 s |
| System CPU time | 10.45 s | 10.03 s |
| Capture after startup | 4.20 s | 5.97 s |
| Waiting on prior writes | 0.033 s | 0.036 s |

Elapsed time fell 39.4%. The same job's one-GPU resource pass took 48.88 s. Each of the 12 runs reproduced all 609 reference digests. See the [per-run measurements](scheduling-runs.csv), [device samples](scheduling-gpus.csv) and [scheduling policy](../../engine-architecture.md#scheduling-small-phases). This comparison predates page reclamation and 64-bit lifetime IDs.

## Verification and reproduction

Each of the 13 CUDA runs matched the same [609 file hashes](five-day-sha256.csv) across all 122 snapshots. This includes manifests, cells, fields and graphs. The separate `run.json` contains wall time and is excluded. [Frame measurements](five-day-frames.csv) cover every saved time in the one- and seven-GPU resource passes. Hashing and analysis ran after the timed sync. The benchmark removed the node-local payloads after comparison.

Follow the [build instructions](../spheroid/README.md#reproduce-the-comparison). Set `CUDA_VISIBLE_DEVICES` to the allocated subset before each launch. On the measured node the build used CUDA 13.0.2 and `sm_80`. Use a fresh output directory per trial. The following command retains the output for analysis.

```sh
gpus=7
python examples/spheroid/benchmark.py cuda "/tmp/spheroid-five-days-$gpus" \
  --executable ./project_gpu --seed 201 --population 1000000 --capacity 2000000 \
  --minutes 7200 --interval 60 --gpus "$gpus" --snapshot-format compact
```

For the single-device control, use `gpus=1` and expose one GPU. Use the same seed, population, minutes and interval in the upstream adapter with `--threads 46`. The shared starting CSV has SHA-256 `4d219441b6d2d15e2d8f09376e9a8bb13b59444271fbf6a24f7859bd78a2f547`.
