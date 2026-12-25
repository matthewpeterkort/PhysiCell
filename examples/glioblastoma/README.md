# Glioblastoma and CAR T cells in 3D

The current YAML uses built-in attacks and illustrative damage and oxygen rules. The notebook and measurements below describe the retired compiled extension. See the [migration notes](../../docs/user-guide.md#migrate-compiled-model-extensions).

[Open the executed notebook](glioblastoma.ipynb) to compare two CAR T-cell schedules over 21 simulated days. You can [rerun the analysis](#rerun-the-analysis) on a laptop using the saved trials.

[![PyVista rendering of the reconstructed tissue on day 21 and a magnified 40 µm central slab](results/pbt025-day21.png)](glioblastoma.ipynb)

**Day 21, simultaneous dosing, seed 17, 21.5 µm spring break distance.** The left panel shows all 66,421 cell centers in the reconstructed PBT025 tissue. The right panel looks down through the central 40 µm. Teal marks live marker-positive tissue, gray marker-negative tissue, gold dying tissue and red CAR T cells. [Explore the 3D data](#inspect-the-tissue-in-3d).

## What this reproduces

The [PBT025 reconstruction](#reconstruct-the-mixed-tissue) uses the marker layout in [Li et al., Figure 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC12873299/#Fig2). It starts with 80,000 tissue cells, **37,110 of which are positive for at least one marker**. Both schedules introduce 100 CAR T cells for each of three antigens. The [model](model.yaml) disables tumor division, as in the [released treatment configuration](https://github.com/tony1747/Physicell_Project/blob/ad79b80264541862905fd8916fea85349151ecdf/config/PhysiCell_settings_025default1.xml#L159-L169).

Each percentage is the mean reduction in marker-positive cells at day 21 across ten runs. The recorded CUDA trials used an 18 µm spring break distance. Dying cells count as remaining until removal. The A40 times are medians and include daily snapshots.

| Schedule | [Published reduction](https://pmc.ncbi.nlm.nih.gov/articles/PMC12873299/#Tab1) | [CUDA reduction](results/pbt025.csv) | A40 median process time |
| --- | ---: | ---: | ---: |
| All three groups on day 0 | 36.0% | 36.84% | 303.12 s |
| Groups on days 0, 7 and 14 | 23.3% | 25.35% | 315.78 s |
| Day 0 with the same marker profiles shuffled across sites | — | 16.17% | 331.16 s |

Shuffling the same marker profiles across sites lowered removal in every pair, by 20.67 percentage points on average. The [generator](pbt025.py) estimates marker strengths using the authors' threshold data. Their original continuous values and exact injection sites remain unknown. See the [validation guide](../../docs/glioblastoma-validation.md) for the counts, the two-hour CPU and CUDA comparison, and the remaining uncertainties.

### Default synthetic benchmark

The [default input generator](prepare.py) assigns random marker profiles to 8,000 sites and repeats the layer ten times. The current [demo model](model.yaml) breaks existing springs at 21.5 µm and allows new attachments within 18 µm. The 21.5 µm default rounds the cutoff measured in a CPU reconstruction. The paper's original run cutoff is unknown. The projections below use the current default. The recorded performance measurements used the same inputs with the earlier 18 µm spring break distance. [Cutoff comparison](../../docs/glioblastoma-validation.md#cpu-and-cuda-checks)

![Tumor density and CAR T-cell positions in the synthetic tissue on days 1, 7 and 21](results/tissue.png)

At day 21 the 21.5 µm synthetic run retained 61,872 viable tissue cells and 118 awaiting removal. The 18,010 removed cells represent **22.51% of all 80,000 tissue cells** or **24.85% of the 72,480 marker-positive cells**. The [daily counts](results/daily.csv) cover all tissue cells. Use the table above for the comparison with the paper.

## Performance

**The measured CPU comparison is 52.1× for one simulated hour.** We measured both engines on OHSU ARC using the same synthetic tissue and dose files. CUDA used the earlier 18 µm spring break distance for all timings in this section. The [authors' configuration](https://github.com/tony1747/Physicell_Project/blob/ad79b80264541862905fd8916fea85349151ecdf/config/PhysiCell_settings_025default1.xml#L95-L102) selects 12 OpenMP threads. We found no CPU model or wall-clock measurement in the paper or supplement.

| Simulated time | Output | 12 CPU threads | One A100 | Comparison |
| --- | --- | ---: | ---: | --- |
| 1 hour, process | Off | 59.91 s | 1.15 s | 52.1× measured |
| 1 hour, engine timer | Off | 58.86 s | 0.79 s | 74.7× measured |
| 6 hours, process | Off | — | 4.93 s | GPU only |
| 21 days, process | CPU off, GPU daily | **~8.24 h estimated** | **339.91 s measured** | ~87× projected |

The one-hour rows are medians across seeds 17, 25, and 108. Each one-hour trial advanced 6,000 diffusion steps. The six-hour and 21-day rows each show a single seed-17 run. Process time includes startup and shutdown and excludes compilation and queueing. The CPU engine timer covers stepping. The CUDA timer includes finalization. The [measurements](results/measurements.json) include input hashes, the CUDA source hash, three individual trials per engine and a separate five-run output comparison.

The CPU allocation stopped at ten minutes. The **8.24 h CPU projection** multiplies 58.855 s of stepping by 504 simulated hours and adds 1.05 s of startup and shutdown once. It assumes constant throughput as the population declines and excludes CPU snapshot writes. All 21-day GPU results include daily snapshots.

Dividing that CPU estimate by the A40's **304.59 s** on the same synthetic input gives **97.4× projected**. Using the **303.12 s** median on the reconstructed tissue gives **97.9× (about 98×)**. This second ratio also compares different tissue inputs. Neither ratio has a measured 21-day CPU baseline.

### A40 and A100 on the same synthetic input

Both FP32 builds used seed 17 and one GPU. The short rows report medians of five timed runs per GPU after warm-up, separate from the three-seed CPU comparison. The full runs used separate ARC jobs with one observation per GPU. Their final cell, volume and field hashes matched.

| Simulated time | Snapshots | A40 process | A100 process | A40 engine | A100 engine |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 hour | Off | 0.99 s | 1.10 s | 0.757 s | 0.794 s |
| 6 hours | Off | 4.78 s | 4.88 s | 4.545 s | 4.603 s |
| 21 days | Daily | 304.59 s | 339.91 s | — | 339.64 s |

The A40 finished the long run in 10.4% less wall time. In separate one-hour traces the A40 spent less kernel time on diffusion sweeps (145 vs 198 ms), while the A100 ran mechanics faster (312 vs 363 ms). The host nodes and monitoring differed. These timings describe this workload and cannot rank the GPUs across models.

### Synthetic run resources

| Resource | CPU, 1 hour | A100, 1 hour | A100, 21 days |
| --- | ---: | ---: | ---: |
| Peak process RSS | 606–607 MiB | 211 MiB | 264 MiB |
| Sampled peak process VRAM | — | Unmeasured | 454 MiB |
| Snapshot output | Off | Off | 937 MiB |

The CPU reference used an Intel Xeon Gold 6142, GCC 13.3.1, FP64 and 12 physical cores. A separate driver read the CSVs and called the authors' original CPU field solver, cell container and callbacks. The A100-SXM4-80GB node provided eight host cores on an Intel Xeon Gold 6326. The CUDA build used CUDA 13.0.88, SM 80, FP32, 32-bit slots and 100,000 reserved rows. GNU time recorded host RSS. The 454 MiB reading is the largest of 679 samples of GPU process memory taken 500 ms apart, including context memory. Brief peaks can be higher.

The 21-day synthetic A100 run used seed 17. Its 23 snapshot sets include the initial state, 21 daily frames and the final state. The simulation spent 0.60 s in snapshot capture, queue waits and final drain. This excludes initial output and concurrent background writes. Node-local storage held the files.

### Where the A100 spent time

In a separate one-hour trace with output disabled, Nsight Systems recorded 60,055 kernel launches. Mechanics used 42.4% of summed kernel time and the three diffusion sweeps used 26.9%. Secretion and uptake used 7.3%, fixed field boundaries 8.5% and the three CAR T contact passes 3.2%. Ordered mechanics and the oxygen rule also contribute to this model's cost. The [notebook](glioblastoma.ipynb) breaks out the remaining work. Process timings above come from untraced runs.

## Rerun the analysis

From the repository root, create the environment if needed and open the notebook. The notebook extra includes PyVista.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[notebook]'
.venv/bin/python -m jupyterlab examples/glioblastoma/glioblastoma.ipynb
```

The notebook reads the [daily observations](results/daily.csv), [projected counts and CAR T coordinates](results/maps.npz), [PBT025 trials](results/pbt025.csv), [3D frame](results/pbt025-day21.vtp) and [measurements](results/measurements.json). The measurements include the [build hash](../../docs/CONTRIBUTING.md#gpu-checks-on-arc), input hashes, compiler flags and individual trials. The plots run without CUDA or network access.

## Inspect the tissue in 3D

From the repository root, install the visualization extra and launch the [desktop viewer](view.py) in a local graphical session. The viewer opens the bundled day-21 frame without Jupyter, CUDA or a new simulation. If you already have `.venv`, start with the install command.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[viz]'
.venv/bin/python examples/glioblastoma/view.py
```

- Switch between **Full tissue** and **Central slab**. Add `--slab` to open directly on the slab.
- Check any combination of populations. The sidebar shows each population's count in the active view and how many cells are visible. Selections carry over between tabs. Add `--color-by cell_type` to group all tissue together while keeping the CAR T types separate.
- Right-click a cell to inspect its ID, type, coordinates, radius, death flag, and tumor marker status where available. Left-drag to rotate, scroll to zoom, and Shift + left-drag to pan. Press `r` to reset the camera or `q` to close.

Pass a different exported frame as a positional argument, for example `.venv/bin/python examples/glioblastoma/view.py day21.vtp`.

In the notebook, find **What does the reconstructed tissue look like in 3D?** Set `interactive = True` and rerun that cell to rotate and zoom in Jupyter. GitHub displays the saved camera views. You can also open the [VTK point cloud](results/pbt025-day21.vtp) directly in ParaView.

The file contains the scheduled day-21 cell positions, radii, IDs, types, death flags and a derived marker flag from a simultaneous seed-17 run on one A40 at 21.5 µm. It retains 23,231 of 37,110 marker-positive cells, including those awaiting removal (37.40% removed). The central view selects the 950 cells with centers inside a 480 × 320 × 40 µm box. The white regions show gaps between visible cells in that selection.

To export your own frame after [running the reconstruction](#reconstruct-the-mixed-tissue), use the [PyVista extra](../../docs/user-guide.md#inspect-a-snapshot-in-3d) or the notebook environment. Replace the manifest path with the frame you want to inspect.

```python
from physicell import Snapshot
from physicell.visualization import cell_cloud

frame = Snapshot("output/glioblastoma/pbt025/simultaneous-17/run/output00000021.json")
cells = cell_cloud(frame)
positive = (
    (frame.cell_column("EGFR_antigen_level") >= 45)
    | (frame.cell_column("IL13_antigen_level") >= 55)
    | (frame.cell_column("HER2_antigen_level") >= 40)
)
cells["marker_positive"] = ((cells["cell_type"] == 0) & positive).astype("uint8")
cells.save("day21.vtp")
```

## Rerun the simulation

These commands run the synthetic benchmark. To compare schedules, build the executable and follow [Reconstruct the mixed tissue](#reconstruct-the-mixed-tissue).

From the repository root on a Linux CUDA host, use a fresh run directory and leave at least 1 GiB free. Install the Python package for the [snapshot reader](../../docs/user-guide.md#read-saved-cells-and-fields). For the A40 build, use `sm_86` in place of `sm_80`.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e .
make -j8 PRECISION=fp32 NVCC_FLAGS="-O3 -std=c++20 -arch=sm_80"
.venv/bin/python examples/glioblastoma/prepare.py
./project_gpu --validate examples/glioblastoma/model.yaml
./project_gpu examples/glioblastoma/model.yaml --gpus 1 --capacity 100000 \
    --snapshots on --snapshot-format legacy --run-dir output/glioblastoma/run
.venv/bin/python examples/glioblastoma/summarize.py output/glioblastoma/run output/glioblastoma/analysis
```

The [summarizer](summarize.py) writes `daily.csv` and `maps.npz` for the synthetic run. It counts all tissue rows and expects all 300 CAR T cells after day 0. For either PBT025 schedule, use the [marker-positive counter](#count-marker-positive-cells) below.

On [ARC](../../docs/arc.md), generate the inputs first. Replace the local build and simulation commands with the following submission. The launcher prints the output directory.

```sh
sbatch --partition=a100 --gpus=a100:1 --time=00:20:00 --cpus-per-task=8 \
    scripts/arc/run.sbatch examples/glioblastoma/model.yaml \
    --capacity 100000 --snapshots on --snapshot-format legacy
```

For the three-seed CPU and A100 comparison, use a copy of the synthetic model with `max_time: 59.995`, `--snapshots off` and a fresh run directory per seed. The half-step offset gives exactly 6,000 updates under the inclusive loop. The three seeds change simulation draws while keeping the input files fixed. The two engines use different random streams. In three trials at one hour the CPU marked 214–223 tumor cells dead and CUDA marked 191–209. These checks do not establish statistical equivalence.

For the separate fixed-seed output comparison, use seed 17, the same one-hour horizon and a full-data interval of 30 minutes. Run once to warm up, then measure five fresh processes for each output mode. The enabled cases write the initial, 30-minute, 60-minute and final states. The 60-minute and final outputs cover the same step.

## Reconstruct the mixed tissue

Build `project_gpu` as described [above](#rerun-the-simulation). The optional [PBT025 generator](pbt025.py) reads the upper-left panel of [Figure 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC12873299/#Fig2) from a local copy of the [version 1 article PDF](https://pmc-oa-opendata.s3.amazonaws.com/PMC12873299.1/PMC12873299.1.pdf). From the repository root, use Poppler's `pdfimages` to extract the original JPEG. The generator verifies the marker layout and writes a separate model under `output/glioblastoma/pbt025`.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e . Pillow PyYAML
mkdir -p output/glioblastoma
pdfimages -f 3 -l 3 -j PMC12873299.1.pdf output/glioblastoma/fig
schedule=simultaneous
seed=17
.venv/bin/python -m examples.glioblastoma.pbt025 output/glioblastoma/fig-000.jpg \
    --schedule "$schedule" --seed "$seed"
case_dir="output/glioblastoma/pbt025/$schedule-$seed"
./project_gpu --validate "$case_dir/model.yaml"
./project_gpu "$case_dir/model.yaml" --gpus 1 --capacity 100000 \
    --snapshots on --snapshot-format legacy --run-dir "$case_dir/run"
```

Set `schedule=sequential` for groups on days 0, 7, and 14. Use `schedule=shuffled` to keep simultaneous dosing and permute complete marker profiles. Repeat with the seeds in [pbt025.csv](results/pbt025.csv) to compare means. Use a fresh output directory for each repeat. To submit the generated model on ARC, follow the [Slurm instructions](../../docs/arc.md#run-the-21-day-glioblastoma-example).

The generator copies the current 21.5 µm spring break distance from the [demo model](model.yaml). The trials in [pbt025.csv](results/pbt025.csv) and the reduction table above used 18 µm. To reproduce them, set the earlier value in the generated model after running the generator and before validating it. See the [cutoff comparison](../../docs/glioblastoma-validation.md#cpu-and-cuda-checks) for why the default changed.

```sh
sed -i.bak 's/^\( *break_distance:\) 21\.5$/\1 18.0/' "$case_dir/model.yaml"
grep -n 'break_distance' "$case_dir/model.yaml"
```

The simulation seed changes the stochastic trajectory. The generator fixes the marker assignment seed at 1801 and the shuffle seed at 1701. Marker strengths use the midpoints of the reported five-unit bins and 90 for the highest bin. All cases use the same 300 distinct sites near the center.

## Count marker-positive cells

Run this from the repository root after a PBT025 run. For an ARC job, replace `"$case_dir/run"` with the directory printed by the launcher. Use the numbered snapshot at 30,240 minutes. The final snapshot includes one extra diffusion step.

```sh
.venv/bin/python - "$case_dir/run" <<'PY'
import sys
from pathlib import Path

import numpy as np
from physicell import Snapshot

run = Path(sys.argv[1])

def positive(frame):
    markers = (
        (frame.cell_column("EGFR_antigen_level") >= 45)
        | (frame.cell_column("IL13_antigen_level") >= 55)
        | (frame.cell_column("HER2_antigen_level") >= 40)
    )
    return np.count_nonzero((frame.cell_column("cell_type") == 0) & markers)

initial = positive(Snapshot(run / "initial.json"))
day21 = Snapshot(run / "output00000021.json")
if initial != 37110 or day21.time_units != "min" or abs(day21.simulation_time - 30240) > 0.01:
    raise ValueError("Expected the PBT025 reconstruction and its scheduled day-21 frame")
remaining = positive(day21)
print(f"{remaining:,} of {initial:,} positive cells remain. Removal was {100 * (1 - remaining / initial):.2f}%.")
PY
```

For simultaneous dosing with seed 17, the archived 18 µm A40 run retained **22,765 of 37,110** positive cells, a 38.66% reduction. The ten-seed mean was 36.84%.
