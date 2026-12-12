# Upstream PhysiCell CPU comparison

This benchmark uses MathCancer PhysiCell 1.14.2 at `dbd3499250141b27600e91e501c54c46f68f2763` and a CUDA build derived from `3e6ad13`. Both use the workload in the [90M-cell fixture](../../../config/scale_a100_90m.yaml). The engines use different random streams after initialization and can accumulate forces in different orders. The table below preserves the original paired results. The [current CUDA comparison](../../scale-benchmark.md#upstream-cpu-comparison-for-the-capacity-fixture) reuses this CPU run and reports the latest A100 measurements. [Upstream release](https://github.com/MathCancer/PhysiCell/releases/tag/1.14.2) · [Historical CUDA build hashes](../gpu-space/sha256.txt)

## Measured results

ARC job `11668426` completed the 90M CPU run on 12 Xeon Gold 6132 cores with a 600 GiB memory request. ARC job `11668517` ran five times with the selected CUDA layout on one A100-SXM4-80GB and four host CPU slots. Both finished with all 90M cells after 12 diffusion steps. The timings exclude compilation and queue time.

| Metric | Upstream CPU, serial secretion | CUDA, saved fixture |
|---|---:|---:|
| Simulation loop | 2,386.57 s | 1.046 s |
| Whole process | 3,088.87 s | 2.044 s |
| Peak host RSS | 453.99 GiB | 203 MiB |
| Peak sampled GPU VRAM | 0 | 28.65 GiB |
| Cumulative process CPU time | 10,061.43 s | 2.02 s |
| Filesystem input blocks | 0 | 0 |
| Filesystem output blocks | 104 | 8 |

The CPU setup stage took 670.03 s. The measured difference was 2,282× for the loop and 1,511× end to end. CPU time and filesystem counters on CUDA come from a separate resource replay.

- [CPU stdout](results/run.log), [GNU time](results/run.time), [Slurm output](results/slurm-11668426.out), and [job accounting](results/slurm-accounting.txt).
- [Effective CPU YAML](results/run.yaml), [preflight YAML](results/preflight.yaml), [preflight stdout](results/preflight.log), and [initialization check](results/seed-check.txt).
- [CPU environment](results/environment.txt), [build log](results/build.log), and [SHA-256 hashes](results/sha256.txt).
- [Paired CUDA runs](../gpu-space/runs.jsonl), [original pushed CUDA runs](results/gpu-runs.jsonl), and [resource replay](../gpu-space/verify-11668522.log).

## What the CPU adapter changes

- The benchmark entry point runs the upstream diffusion and cell update calls without writing snapshots or SVG files. It uses the CUDA fixture's counter-based position draws and initializes orientation from the same seed and draw keys.
- The adapter serializes the upstream secretion pass. Upstream 1.14.2 runs that pass over cells with OpenMP even when they share a voxel. The benchmark preserves the CUDA fixture's serial order for updates to each voxel. The upstream diffusion, mechanics, phenotype, and event code stays in use.
- The full CPU XML changes the output folder and the OpenMP thread count to 12. It keeps the 90M-cell count, 4,680 µm cube, 30 µm diffusion grid, five substrates, timestep schedule, rules, and event switches. CPU mechanics uses the upstream 30 µm neighborhood grid and CUDA uses its default 10 µm search bins. The 900K preflight uses a 1,020 µm cube and the same 12-step schedule.
- Both engines take 12 diffusion steps at 0.01 min per step and report 7.2 simulated seconds. Mechanics and phenotype intervals are 0.05 and 0.10 min. The upstream setup writes its small parsed-rules CSV even with rules disabled. Neither engine writes simulation snapshots in this benchmark.

As a sensitivity check, ARC job `11668442` alternated three 900K-cell runs with the serial secretion adapter and three with the original OpenMP pragma restored. Median loop time was 8.782 s with serial secretion and 6.326 s with the upstream parallel pass. The parallel run can race within shared voxels. This check measures the runtime cost of serialization on the preflight workload. [Raw sensitivity results](results/secretion-sensitivity.log)

## Reproduce the CPU run

From the repository root, fill a temporary directory with the harness, fixture, and pinned upstream source. Run these commands on an ARC login node or transfer the directory to ARC before submitting.

```sh
bundle=$(mktemp -d)
git clone --depth 1 --branch 1.14.2 https://github.com/MathCancer/PhysiCell.git "$bundle/checkout"
test "$(git -C "$bundle/checkout" rev-parse HEAD)" = dbd3499250141b27600e91e501c54c46f68f2763
git -C "$bundle/checkout" archive --format=tar.gz -o "$bundle/upstream.tar.gz" HEAD
git show 87edfc2:config/scale_a100_90m.xml > "$bundle/scale_a100_90m.xml"
for mode in preflight run; do
    git show "87edfc2:docs/benchmarks/upstream-cpu/results/$mode.xml" > "$bundle/$mode.xml"
done
git show 87edfc2:docs/benchmarks/upstream-cpu/main.cpp > "$bundle/main.cpp"
cp docs/benchmarks/upstream-cpu/prepare.py docs/benchmarks/upstream-cpu/run.sbatch "$bundle/"
cd "$bundle"
sbatch run.sbatch
```

The linked YAMLs describe the model settings. The bundle retrieves the original upstream adapter and exact configs from `87edfc2`, including the 12-thread setting. The job copies those configs into `results/` alongside the build log, binary and input hashes, hardware details, solver stdout, and GNU time reports. The preflight checks process success, 12 diffusion steps, final population, actual thread count, and memory headroom before starting the 90M run. Archived logs shorten the home-directory prefix to `~/`.
