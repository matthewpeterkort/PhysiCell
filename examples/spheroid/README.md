# 3D spheroid experiments

## Million-cell spheroid

Use the [timing and validation report](../../docs/benchmarks/spheroid/README.md) for the current A100 and 46-core upstream results. One million cells start on a 16 µm lattice in a 3,000 µm cube. They move, divide, take up nutrient and respond to nutrient levels through a programmed apoptosis rule. The CUDA run reserves two million slots for growth. The default benchmark duration is a simulated day with hourly snapshots.

Use [benchmark.py](benchmark.py) to run one executable per allocation. Install the Python package and PyYAML, and follow the [upstream build instructions](../../docs/benchmarks/spheroid/README.md#reproduce-the-comparison) to build the matching CPU runner.

```sh
python examples/spheroid/benchmark.py cuda /tmp/spheroid-gpu-201 --executable ./project_gpu
python examples/spheroid/benchmark.py cpu /tmp/spheroid-cpu-201 --executable "$upstream/project" --threads 46
```

Each command requires a fresh output directory. It saves the exact inputs, execution log, snapshots and a `benchmark.json` summary. Use `--prepare-only` to inspect inputs, `--no-snapshots` to isolate the timestep loop, and `--minutes 7200` for the five-day case. The [earlier comparison driver](experiment.py) runs both engines together and still supports the regression fixtures below.

The [lattice generator](lattice.py) chooses sites by squared distance from the center, breaking ties by x, then y, then z. It reuses the ordering of one plane and writes the CSV in batches. The two engines receive the same file. The [generator tests](../../tests/test_lattice.py) check partially filled shells and pin the SHA-256 of the million-cell input.

### Historical six-hour setup

Build the two executables and run from the repository root. The CPU adapter uses upstream PhysiCell 1.14.2 with 12 OpenMP threads and serial secretion to avoid concurrent updates to a shared voxel.

```sh
make -j8
python -m pip install -e .
python -m pip install PyYAML
upstream=$(mktemp -d)
adapter=$(mktemp -d)
git clone --depth 1 --branch 1.14.2 https://github.com/MathCancer/PhysiCell.git "$upstream"
test "$(git -C "$upstream" rev-parse HEAD)" = dbd3499250141b27600e91e501c54c46f68f2763
cp examples/spheroid/upstream_reference.cpp "$adapter/main.cpp"
python docs/benchmarks/upstream-cpu/prepare.py "$upstream" "$adapter"
make -C "$upstream" -f sample_projects/template/Makefile -j8 PhysiCell_custom_module_OBJECTS= all
OMP_PLACES=cores OMP_PROC_BIND=spread python examples/spheroid/experiment.py \
  --gpu ./project_gpu --cpu "$upstream/project" --out /tmp/spheroid-1m \
  --cpu-reference-label "MathCancer PhysiCell 1.14.2 with serial secretion" \
  --cpu-reference-revision dbd3499250141b27600e91e501c54c46f68f2763 \
  --rule-driven --scale-population 1000000 --cell-capacity 2000000 \
  --duration-minutes 360 --snapshot-interval-minutes 60 --cpu-threads 12 --seeds 201
```

The run directory includes the generated CSV, effective inputs, binary hashes, per-engine logs, and snapshot files. `comparison.json` reports wall times and the population, radial, and nutrient measurements. This comparison uses a synthetic model and one seed.

### Million-cell preflight

ARC job `11670017` ran seed 201 on an A100-SXM4-80GB and 12 Xeon Gold 6326 threads. Both initial snapshots contained exactly 1,000,000 live cells. Both engines advanced 4.125 simulated minutes and wrote initial and final snapshots. The whole-process measurement includes setup and snapshot writes. The simulation-loop measurement includes the final snapshot. [Recorded report](million-cell-preflight.json)

| Metric | Upstream CPU | CUDA |
|---|---:|---:|
| Whole-process wall time | 134.0 s | 41.8 s |
| Simulation-loop wall time | 70.03 s | 19.08 s |
| Final live cells | 1,005,069 | 1,005,017 |
| Final dead cells | 4,038 | 4,004 |
| Mean final nutrient | 0.9400073 | 0.9400035 |

To reproduce the preflight, use `--duration-minutes 4` in the command above and choose a fresh output directory.

The two preflight snapshots totaled 1.73 GiB of numeric payloads and graphs per engine. A CUDA replay on the same A100 model and binary completed with the same final population after disabling snapshots. It took 6.42 seconds end to end, including 5.09 seconds of host population preparation and 0.281 seconds in the simulation loop. Disabling snapshots also disables contact capture for output. ARC job `11670030`.

### Shared-storage export comparison

These measurements used earlier binaries and shared storage. The current benchmark uses node-local XFS.

Each run started with 1M cells, advanced 4.125 simulated minutes, and wrote two full snapshots to ARC's shared NFS filesystem. Each row reports the median of three runs. The A100 comparison used the same node and alternated which writer ran first. The CPU replay used 32 physical Xeon Gold 6542Y cores and the upstream adapter with serial secretion.

| Build | End to end | Snapshot export |
|---|---:|---:|
| Upstream CPU, 32 threads | 41.94 s | 21.57 s |
| A100, original writer | 41.82 s | 35.62 s |
| A100, batched writer | 27.65 s | 21.49 s |

The batched A100 writer preserved the snapshot bytes, including the contact graphs. ARC jobs `11670185`, `11670198`, and `11670189` record the hash comparison, A100 timings, and CPU timings, respectively. A separate node-local test measured the writer without shared-storage traffic.

Snapshot writes now run in the background by default. In an earlier comparison, the short NFS pair took 27.89 s synchronously and 28.03 s with background writes. A single 60.125-minute pair with four snapshots took 56.84 s synchronously and 54.84 s with background writes. Peak host RSS was 734 MiB and 776 MiB, respectively. ARC job `11670216`.

With the follow-up changes included, async output reached the final simulation state in 5.67 s versus 16.03 s for synchronous output on the short fixture. All files finished at 27.48 s and 27.20 s, respectively. The files matched byte for byte. An exact comparison also passed for all four snapshots in the one-hour model. That verification replay used temporary node-local output after the shared home directory reached its quota. The timing rows above used shared NFS. ARC job `11670359`.

Two independent follow-up tests targeted compute and host memory. Parallel selection of births and removals cut the snapshot-free 1M CUDA loop from 274 ms to 168 ms in five paired runs. The fixed-population 90M loop remained at 0.949 s. A flat lookup for dense cell IDs reduced peak host RSS from 691 MiB to 662 MiB and graph export from 1.55 s to 1.07 s in three node-local pairs. Both changes passed byte-for-byte snapshot comparisons. ARC jobs `11670222` and `11670224`.

The first compact-format test removed duplicate field geometry. On the same shared NFS workload, three paired runs took a median of 27.09 s with legacy output and 23.73 s with compact fields. The two snapshots shrank from 1.85 GB to 1.53 GB. The Python and SVG readers recovered the original field values and rendered the same cross-section. ARC job `11670468`.

The shared-cell layout further reduced the two snapshots to 0.94 GB. In five paired runs per destination on one A100 node, process wall time on RAM-backed storage was 10.22 s with legacy output and 10.19 s with compact output. Write calls fell from 5,403 to 4,992. On node-local XFS, process wall time was 10.43 s and 10.33 s. Including an explicit flush of the output files and directory brought those medians to 12.70 s and 11.58 s. These measurements used the first shared-cell encoder and local copies of the input files.

The earlier encoder packed one row at a time and compared contiguous ranges against the per-type values. In five paired runs on RAM-backed storage, it reduced combined cell encoding and writing from 2.421 s to 2.134 s and whole-process time from 10.250 s to 9.919 s. The snapshot files were byte-identical in the checked pair. ARC job `11670483`.

## Small regression fixture

The model starts with 33 cells on a 16 µm lattice inside a 32 µm sphere. Cells adhere, repel, and take up a diffusing nutrient in a closed 240 µm cube. The 20 µm grid has 1,728 voxels. Nutrient starts at 1 everywhere and has zero bulk decay. The experiment uses synthetic parameters, and nutrient concentration does not regulate division or death in this fixture. The [PhysiCell paper](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1005991) describes the modeling framework.

## Run the comparison

Build `project_gpu` on a CUDA host. The comparison uses the last standalone CPU implementation before the port removed it. The following builds the pinned source in a temporary directory. Run the commands from the repository root.

```sh
make -j8
python -m pip install -e .
python -m pip install PyYAML
ref="$(mktemp -d)"
git archive 44570c1709ea656d077878786f035928051a3c42 | tar -x -C "$ref"
make -C "$ref" -j8 project
python examples/spheroid/experiment.py \
  --gpu ./project_gpu --cpu "$ref/project" --out /tmp/spheroid-comparison
```

Use a fresh output path for each invocation. Add `--short-only` to run only deterministic parity or use `--seeds` followed by seed numbers. The CUDA engine reserves slots at startup. The example reserves 256 CUDA slots for daughters. Adjust this with `--cell-capacity`. The current engine reads [model.yaml](model.yaml). For the historical executable, the runner generates the legacy config from the same values and points both engines to [cells.csv](cells.csv). The CPU runs with one OpenMP thread. The full output includes both engines' configs, logs, snapshots, and the binary hashes and trajectories in `comparison.json`.

## Analyze the experiment

Open [spheroid.ipynb](spheroid.ipynb) from this directory in Jupyter or VS Code with NumPy and Matplotlib installed. The notebook opens with the recorded comparison. To plot another run, set `report_path` to its `comparison.json`. To launch fresh simulations, set `rerun = True` and provide the pinned `cpu_executable` path in the configuration cell.

- **Deterministic check.** The simulation saves the initial state, every minute for four minutes, and the final state. Compare timestamps, voxel geometry, cell IDs and live/dead state exactly, and check positions and nutrient concentrations against absolute tolerances of 1e-6 µm and 1e-8. The scheduler steps at the requested end time, so the final snapshot is one diffusion step beyond it.
- **Seed ensemble.** The same model enables motility, division at 0.0015/min, and apoptosis at 0.0005/min. It runs for six hours and saves hourly snapshots for eight seeds. The notebook shows live-cell count, live cells in the original 32 µm core, median live-cell radius, and mean nutrient concentration. Core counts use the fixed initial center. These comparisons describe numerical behavior in this fixture. Validation against a measured spheroid would require experimental data and a calibrated model.

## Recorded run

ARC job `11669916` ran both engines on one node with an A100-SXM4-80GB and a CPU executable built with GCC 13.3.1. [results.json](results.json) contains the binary hashes, per-snapshot errors, and seed trajectories. The 18 runs took 14.21 seconds together, including process startup and snapshot I/O.

Across all six deterministic snapshots, the nutrient fields matched exactly and the largest position difference was 2.21e-19 µm. All 33 cells stayed alive. The cells moved up to 0.00861 µm and the mean nutrient concentration fell from 1 to 0.99549.

At the end of the eight-seed run, CPU and CUDA median live-cell counts were 50 and 45 respectively. Median live-cell radius was 27.50 and 27.45 µm. The seed trajectories establish how the two builds behave on this model. Broader scientific equivalence requires other fixtures and observables.

An independent 24-seed follow-up (101–124) exhausted the default 64 CUDA slots at seed 123. ARC job `11669918` reran all 24 seeds with 256 slots and finished. Seed 123 ended with 70 occupied slots. Each of the 22 trajectories that had completed at the smaller capacity matched its rerun exactly for the recorded observables.

| Final median across seeds 101–124 | CPU | CUDA |
|---|---:|---:|
| Live cells | 48 | 46.5 |
| Live cells within 32 µm | 33 | 35 |
| Median live-cell radius | 27.40 µm | 27.77 µm |
| Mean nutrient concentration | 0.6722 | 0.6691 |

The follow-up had a smaller median live-cell gap than the first batch. The mean CUDA-minus-CPU difference was +1.46 cells. A 95% percentile interval from resampling 24 seed pairs 20,000 times was −1.58 to +4.71 cells. The interval describes sampling uncertainty on this fixture and leaves room for measurable differences. Reproduce the follow-up with `--seeds $(seq 101 124)` and the 256-slot setting above.

## Rule-driven pilot against upstream 1.14.2

This variant uses the same 33-cell starting state and six-hour schedule. It enables motility, division, and a CBHG rule that increases apoptosis as nutrient declines. The rule sets apoptosis between 0.0005 and 0.002 per minute, with half-max nutrient 0.45 and Hill power 4. The fixture uses synthetic parameters. It has one cell type and leaves contested interactions outside the experiment.

The upstream runner below uses stock 1.14.2 for diffusion, mechanics, rules, and cell events. The adapter loads the same CSV and uses the same timestep and snapshot schedule. CPU runs use one OpenMP thread. Build the reference in a separate checkout.

```sh
upstream=$(mktemp -d)
git clone --depth 1 --branch 1.14.2 https://github.com/MathCancer/PhysiCell.git "$upstream"
test "$(git -C "$upstream" rev-parse HEAD)" = dbd3499250141b27600e91e501c54c46f68f2763
cp examples/spheroid/upstream_reference.cpp "$upstream/main.cpp"
make -C "$upstream" -f sample_projects/template/Makefile -j8 PhysiCell_custom_module_OBJECTS= all

python examples/spheroid/experiment.py \
  --gpu ./project_gpu --cpu "$upstream/project" --out /tmp/spheroid-rule-pilot \
  --cpu-reference-label "MathCancer PhysiCell 1.14.2" \
  --cpu-reference-revision dbd3499250141b27600e91e501c54c46f68f2763 \
  --rule-driven --seeds $(seq 201 240)
python examples/spheroid/analyze_validation.py /tmp/spheroid-rule-pilot/comparison.json
```

The [screening protocol](validation-protocol.md) fixes the seeds, decision rule, and margins. Each run directory contains the effective YAML or XML, rule CSV, logs, and snapshots.

### Rule-driven pilot results

All 40 pairs completed on ARC job `11669998`. Each engine started with 33 cells, saved hourly snapshots, and advanced 360.125 simulated minutes. Median final live population was 42.5 on each engine. The CPU used one Xeon Gold 6326 thread and CUDA used one A100-SXM4-80GB. Wall time includes startup and snapshot I/O.

| Metric | Upstream CPU | CUDA |
|---|---:|---:|
| Median whole-process wall time | 2.426 s | 1.182 s |
| Whole-process range | 2.375–2.526 s | 1.131–1.189 s |
| Median simulated minutes per wall-clock second | 148.5 | 304.6 |

Every 90% interval fit its screening margin. Mean differences are CUDA minus upstream. The core live count shifted lower on CUDA within the chosen margin.

| Endpoint | Mean difference | 90% interval | Margin |
|---|---:|---:|---:|
| Live cells at 360 min | −0.93 | −3.10 to +1.20 | ±5 |
| Dead cells at 360 min | −0.58 | −1.63 to +0.48 | ±5 |
| Live cells within 32 µm at 360 min | −1.75 | −3.10 to −0.38 | ±5 |
| Median live-cell radius at 360 min | +0.020 µm | −0.336 to +0.366 µm | ±2 µm |
| Time-average nutrient | +0.00134 | −0.00068 to +0.00340 | ±0.02 |

Both engines logged loading the same rule. In CUDA seed 201, the final live-cell apoptosis rates ranged from 0.000759 to 0.000808 per minute. [Seed trajectories, timings, and binary hashes](rule-pilot-trajectories.json) · [Screening output](rule-pilot-screen.json)
