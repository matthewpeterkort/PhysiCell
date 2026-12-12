# Five simulated days with hourly snapshots

For this synthetic spheroid, **one A100 finished in 49.11 s, seven in 99.02 s** on [ce1faf8](https://github.com/matthewpeterkort/PhysiCell/commit/ce1faf8de56ad194e992e3405bcd4eee9b8ddefb). The seven-GPU process spent 0.033 s waiting for the previous writer and 0.035 s on the final file sync. The extra elapsed time came mainly from advancing the simulation.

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

The CPU result is one observation. Each GPU timing and host resource figure is an independent median of five trials. GPU memory and utilization come from a separate 100 ms sampling pass per configuration. Summed peaks bound simultaneous usage from above for the observed samples. A sampler can miss short peaks. Utilization covers the whole board. The [raw timing rows](five-day-runs.csv) include CPU time, RSS, filesystem block accounting, launch counts and hashes. Filesystem counters exclude cached reads and do not measure DRAM or PCIe bandwidth. See [device samples](five-day-gpus.csv) and [build hashes](builds.csv).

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
