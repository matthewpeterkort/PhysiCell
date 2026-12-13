# Glioblastoma and CAR T cells in 3D

[Open the executed notebook](glioblastoma.ipynb) to explore 21 simulated days on one A100. The example uses 80,000 synthetic tumor cells and 100 CAR T cells for each of three antigens. You can view the plots on GitHub or rerun the analysis on a laptop.

![Tumor density and CAR T-cell positions projected through the full tissue on days 1, 7 and 21](results/tissue.png)

## What this reproduces

We used the domain, time steps and simultaneous dosing schedule from [Li et al. (2026)](https://www.nature.com/articles/s41540-025-00642-7) and adapted the [released PBT025 configuration](https://github.com/tony1747/Physicell_Project/blob/ad79b80264541862905fd8916fea85349151ecdf/config/PhysiCell_settings_025default1.xml) into [model.yaml](model.yaml). The [input generator](prepare.py) repeats a synthetic antigen map through ten layers. It places 300 CAR T cells near the center. Tumor division is disabled, as in the released treatment configuration.

The [published loader](https://github.com/tony1747/Physicell_Project/blob/ad79b80264541862905fd8916fea85349151ecdf/custom_modules/cancer_immune_3D.cpp#L726-L773) reads a local file with coordinates and antigen levels. We could not locate the patient maps in the public release. Our day-21 frame contained **61,645 viable tumor cells and 104 awaiting removal**. Following the [source counter](https://github.com/tony1747/Physicell_Project/blob/ad79b80264541862905fd8916fea85349151ecdf/main-cancer_immune_3D.cpp#L332-L347), 18,251 of 80,000 cells had been removed, or **22.8%**. The paper reports **36.0%** for its mixed tissue baseline. Assessing biological agreement requires matched tissue, injection sites and independent replicates. See the [validation plan](../../docs/glioblastoma-port-plan.md).

## Performance

All measurements come from OHSU ARC on the [original example revision](https://github.com/matthewpeterkort/PhysiCell/tree/5b4eabaecb809401d3567e00910d89c69d7bad24), before the modular extension refactor. The [authors' configuration](https://github.com/tony1747/Physicell_Project/blob/ad79b80264541862905fd8916fea85349151ecdf/config/PhysiCell_settings_025default1.xml#L95-L102) selects 12 OpenMP threads. We found no CPU model or wall-clock measurement in the paper or supplement.

| Simulated time | Output | 12 CPU threads | One A100 | Comparison |
| --- | --- | ---: | ---: | --- |
| 1 hour, process | Off | 59.91 s | 2.14 s | 28.0× measured |
| 1 hour, engine timer | Off | 58.86 s | 1.02 s | 57.8× measured |
| 6 hours, process | Off | — | 7.00 s | GPU only |
| 21 days, process | CPU off, GPU daily | **~8.24 h estimated** | **434.08 s measured** | ~68× projected |

The one-hour rows are medians across seeds 17, 25 and 108. Both engines read identical CSV inputs and took 6,000 diffusion steps. Process time excludes compilation and queueing. The CPU engine timer covers stepping. The CUDA timer includes finalization. Host model preparation overlaps CUDA field startup. A separate input check gave median process times of 2.11 s from node-local storage and 2.12 s from RAM.

The CPU allocation stopped at ten minutes. Only completed trials contribute. The estimate multiplies 58.855 s of stepping by 504 simulated hours and adds 1.05 s of startup and shutdown once. It assumes constant throughput and excludes CPU snapshot writes. The population declines over time. The 21-day ratio compares different output policies and has no measured full-length CPU denominator.

| Resource | CPU, 1 hour | A100, 1 hour | A100, 21 days |
| --- | ---: | ---: | ---: |
| Peak process RSS | 606–607 MiB | 246–247 MiB | 296 MiB |
| Sampled peak process VRAM | — | Unmeasured | 454 MiB |
| Snapshot output | Off | Off | 937 MiB |

The CPU reference used an Intel Xeon Gold 6142, GCC 13.3.1, FP64 and 12 physical cores. A separate driver read the CSVs and called the authors' original CPU field solver, cell container and callbacks. The A100-SXM4-80GB node provided 10 host cores on an Intel Xeon Gold 6326. The CUDA build used CUDA 13.0.88, SM 80, FP32, 32-bit slots and 100,000 reserved rows. GNU time recorded host RSS. The 454 MiB reading is the largest of 867 samples of GPU process memory taken 500 ms apart, including context memory. Brief peaks can be higher.

The full GPU run used seed 17. Its 23 snapshot sets include the initial state, 21 daily frames and the final state. The simulation spent about 0.72 s in snapshot capture, queue waits and final drain. This excludes initial output and concurrent background writes. Node-local storage was used for the run.

### Where the A100 spent time

For a separate one-hour trace with output disabled, Nsight Systems recorded 59,455 kernel launches. Mechanics used 40.3% of the summed kernel time and the three diffusion sweeps used 35.5%. Secretion and uptake used 6.7%, fixed field boundaries 6.5% and the three CAR T contact passes 2.5%. The [notebook](glioblastoma.ipynb) breaks out the remaining work. These percentages describe GPU kernels only. The process times above come from untraced runs.

## Rerun the analysis

From the repository root, install the notebook dependencies into your Python environment and open the notebook.

```sh
python -m pip install -e '.[notebook]'
jupyter lab examples/glioblastoma/glioblastoma.ipynb
```

The notebook reads the [daily observations](results/daily.csv), [projected counts and CAR T coordinates](results/maps.npz) and [measurements](results/measurements.json). The measurements include the [build hash](../../CONTRIBUTING.md#gpu-checks-on-arc), input hashes, compiler flags and individual trials. The plots run without CUDA or network access.

## Rerun the simulation

From the repository root on a Linux CUDA host, use a fresh run directory and leave at least 1 GiB free. Install the Python package for the [snapshot reader](../../docs/user-guide.md#read-saved-cells-and-fields).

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
sbatch --partition=a100 --gpus=a100:1 --time=00:20:00 --cpus-per-task=10 \
    scripts/arc/run.sbatch examples/glioblastoma/model.yaml \
    --capacity 100000 --snapshots on --snapshot-format legacy
```

For the short timing case use a copy of the model with `max_time: 59.995`, `--snapshots off` and a fresh run directory per seed. The half-step offset gives exactly 6,000 updates under the inclusive loop. The three seeds change simulation draws while keeping the input files fixed. The two engines use different random streams. In three trials at one hour the CPU marked 214–223 tumor cells dead and CUDA marked 191–209. These checks do not establish statistical equivalence.
