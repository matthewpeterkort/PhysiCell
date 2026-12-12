# 3D spheroid reference experiment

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
