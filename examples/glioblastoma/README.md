# Glioblastoma and CAR T cells in 3D

[Open the executed notebook](glioblastoma.ipynb) to explore 21 simulated days with 80,000 tissue cells and 100 CAR T cells for each of three antigens. It shows the synthetic example on one A100, compares FP32 performance with one A40 and analyzes an optional reconstruction of the published tissue. You can rerun the analysis on a laptop.

![Tumor density and CAR T-cell positions projected through the full tissue on days 1, 7 and 21](results/tissue.png)

## What this reproduces

We used the domain, time steps and simultaneous dosing schedule from [Li et al. (2026)](https://www.nature.com/articles/s41540-025-00642-7) and adapted the [released PBT025 configuration](https://github.com/tony1747/Physicell_Project/blob/ad79b80264541862905fd8916fea85349151ecdf/config/PhysiCell_settings_025default1.xml) into [model.yaml](model.yaml). The [input generator](prepare.py) repeats a synthetic antigen map through ten layers. All tissue cells use the cancer-cell definition. It places 300 CAR T cells near the center. Tumor division is disabled, as in the released treatment configuration.

The [published loader](https://github.com/tony1747/Physicell_Project/blob/ad79b80264541862905fd8916fea85349151ecdf/custom_modules/cancer_immune_3D.cpp#L726-L773) reads a local file with coordinates and antigen levels. We could not locate the patient maps in the public release. The day-21 frame contained **61,645 viable tissue cells and 104 awaiting removal**. This leaves 18,251 of 80,000 removed, or **22.8%**. The saved `viable_tumor` and `dying_tumor` columns count all type-0 cells.

[Figure 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC12873299/#Fig2) classifies cells below all three antigen thresholds as healthy. Using the [authors’ marker counter](https://github.com/tony1747/Physicell_Project/blob/ad79b80264541862905fd8916fea85349151ecdf/main-cancer_immune_3D.cpp#L332-L410), the same synthetic run removed 18,251 of 72,480 positive cells, or **25.18%**.

The [PBT025 reconstruction](#reconstruct-the-mixed-tissue) starts with 37,110 marker-positive cells. Each row below averages ten runs. We counted dying cells still present at day 21 as remaining.

| Schedule | [Published reduction](https://pmc.ncbi.nlm.nih.gov/articles/PMC12873299/#Tab1) | [CUDA reduction](results/pbt025.csv) | A40 median process time |
| --- | ---: | ---: | ---: |
| All three groups on day 0 | 36.0% | 36.84% | 303.12 s |
| Groups on days 0, 7 and 14 | 23.3% | 25.35% | 315.78 s |
| Day 0 with the same marker profiles shuffled across sites | — | 16.17% | 331.16 s |

The spatial distribution mattered. Shuffling lowered removal in every paired run. The original continuous marker strengths and exact injection sites remain unknown. On identical reconstructed inputs at two simulated hours, the authors' CPU callbacks averaged 312.3 cells marked dead and CUDA averaged 300.9. These checks leave [scientific equivalence open](../../docs/glioblastoma-port-plan.md).

## Performance

**The measured CPU comparison is 52.1× for one simulated hour.** We measured both engines on OHSU ARC using the same synthetic tissue and dose files. The [authors' configuration](https://github.com/tony1747/Physicell_Project/blob/ad79b80264541862905fd8916fea85349151ecdf/config/PhysiCell_settings_025default1.xml#L95-L102) selects 12 OpenMP threads. We found no CPU model or wall-clock measurement in the paper or supplement.

| Simulated time | Output | 12 CPU threads | One A100 | Comparison |
| --- | --- | ---: | ---: | --- |
| 1 hour, process | Off | 59.91 s | 1.15 s | 52.1× measured |
| 1 hour, engine timer | Off | 58.86 s | 0.79 s | 74.7× measured |
| 6 hours, process | Off | — | 4.93 s | GPU only |
| 21 days, process | CPU off, GPU daily | **~8.24 h estimated** | **339.91 s measured** | ~87× projected |

The one-hour rows are medians across seeds 17, 25 and 108. Each trial advanced 6,000 diffusion steps. Process time includes startup and shutdown and excludes compilation and queueing. The CPU engine timer covers stepping. The CUDA timer includes finalization. The [measurements](results/measurements.json) include input hashes, the CUDA source hash, three individual trials per engine and a separate five-run output comparison.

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

The full GPU run used seed 17. Its 23 snapshot sets include the initial state, 21 daily frames and the final state. The simulation spent 0.60 s in snapshot capture, queue waits and final drain. This excludes initial output and concurrent background writes. Node-local storage held the files.

### Where the A100 spent time

In a separate one-hour trace with output disabled, Nsight Systems recorded 60,055 kernel launches. Mechanics used 42.4% of summed kernel time and the three diffusion sweeps used 26.9%. Secretion and uptake used 7.3%, fixed field boundaries 8.5% and the three CAR T contact passes 3.2%. Ordered mechanics and the oxygen rule also contribute to this model's cost. The [notebook](glioblastoma.ipynb) breaks out the remaining work. Process timings above come from untraced runs.

## Rerun the analysis

From the repository root, install the notebook dependencies into your Python environment and open the notebook.

```sh
python -m pip install -e '.[notebook]'
jupyter lab examples/glioblastoma/glioblastoma.ipynb
```

The notebook reads the [daily observations](results/daily.csv), [projected counts and CAR T coordinates](results/maps.npz), [PBT025 trials](results/pbt025.csv) and [measurements](results/measurements.json). The measurements include the [build hash](../../CONTRIBUTING.md#gpu-checks-on-arc), input hashes, compiler flags and individual trials. The plots run without CUDA or network access.

## Rerun the simulation

From the repository root on a Linux CUDA host, use a fresh run directory and leave at least 1 GiB free. Install the Python package for the [snapshot reader](../../docs/user-guide.md#read-saved-cells-and-fields). For the A40 build, use `sm_86` in place of `sm_80`.

```sh
python -m pip install -e .
make -j8 PRECISION=fp32 NVCC_FLAGS="-O3 -std=c++20 -arch=sm_80"
python examples/glioblastoma/prepare.py
./project_gpu --validate examples/glioblastoma/model.yaml
./project_gpu examples/glioblastoma/model.yaml --gpus 1 --capacity 100000 \
    --snapshots on --snapshot-format legacy --run-dir output/glioblastoma/run
python examples/glioblastoma/summarize.py output/glioblastoma/run output/glioblastoma/analysis
```

The [summarizer](summarize.py) uses the numbered daily snapshots. The inclusive horizon places the final file one diffusion step later. The analysis directory holds fresh `daily.csv` and `maps.npz` files. Keep local measurements separate from the published results.

On [ARC](../../docs/arc.md), generate the inputs first. Replace the local build and simulation commands with the following submission. The launcher prints the output directory.

```sh
sbatch --partition=a100 --gpus=a100:1 --time=00:20:00 --cpus-per-task=8 \
    scripts/arc/run.sbatch examples/glioblastoma/model.yaml \
    --capacity 100000 --snapshots on --snapshot-format legacy
```

For the short timing case use a copy of the model with `max_time: 59.995`, `--snapshots off` and a fresh run directory per seed. The half-step offset gives exactly 6,000 updates under the inclusive loop. The three seeds change simulation draws while keeping the input files fixed. The two engines use different random streams. In three trials at one hour the CPU marked 214–223 tumor cells dead and CUDA marked 191–209. These checks do not establish statistical equivalence.

For the separate fixed-seed output comparison, use seed 17, the same one-hour horizon and a full-data interval of 30 minutes. Run once to warm up, then measure five fresh processes for each output mode. The enabled cases write the initial, 30-minute, 60-minute and final states. The 60-minute and final outputs cover the same step.

## Reconstruct the mixed tissue

The optional [PBT025 generator](pbt025.py) reads the upper-left panel of [Figure 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC12873299/#Fig2) from a local copy of the [version 1 article PDF](https://pmc-oa-opendata.s3.amazonaws.com/PMC12873299.1/PMC12873299.1.pdf). From the repository root, use Poppler's `pdfimages` to extract the original JPEG. The generator verifies the marker layout and writes a separate model under `output/glioblastoma/pbt025`.

```sh
python -m pip install numpy Pillow PyYAML
mkdir -p output/glioblastoma
pdfimages -f 3 -l 3 -j PMC12873299.1.pdf output/glioblastoma/fig
python -m examples.glioblastoma.pbt025 output/glioblastoma/fig-000.jpg --seed 17
case_dir=output/glioblastoma/pbt025/simultaneous-17
./project_gpu "$case_dir/model.yaml" --gpus 1 --capacity 100000 \
    --snapshots on --snapshot-format legacy --run-dir "$case_dir/run"
```

Use `--schedule sequential` for the day 0, 7 and 14 groups or `--schedule shuffled` for the spatial control. Use the model path printed by the generator for each run. The simulation seed changes the stochastic trajectory while the map stays fixed.

The figure gives marker categories at 8,000 sites. We repeated each layer ten times. For each marker we estimated strengths from the [authors' threshold workbook](https://github.com/tony1747/Physicell_Project/blob/ad79b80264541862905fd8916fea85349151ecdf/threshold%20test.xlsx). The reported fractions imply one nonincreasing sequence of integer site counts across common thresholds 40 through 80. We assigned bin midpoints using seed 1801, preserving the individual counts above their respective cutoffs and the combined counts from 55 upward. The highest bin uses 90. The shuffled control permutes complete marker triples once with seed 1701. The example's distinct center dose positions remain fixed.
