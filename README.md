# PhysiCell CUDA

A standalone GPU simulator based on [PhysiCell 1.14.2](https://github.com/MathCancer/PhysiCell) and [Dante-Berth’s BioFVM fork](https://github.com/Dante-Berth/PhysiCell_vroom_vroom). It runs 3D multicellular models whose behavior can be expressed in YAML and the supported cell rules. The GPU advances diffusion, secretion and uptake, mechanics, and the cell lifecycle.

## Model support

| Supported | Outside the current scope |
|---|---|
| Regular 3D Cartesian grids with up to eight substrates | 2D runs, fixed-concentration boundaries, intracellular substrate tracking |
| Live cycle, apoptosis, necrosis, built-in motility, springs, and cell interactions | Ki-67 cycles, custom C++ callbacks, intracellular plug-ins |
| Extracellular CBHG v3 rules targeting secretion, migration speed, or a death rate | Other CBHG signals and targets |
| YAML models, CSV cell positions, CSV or MAT initial fields, lossless compact snapshots | Native XML loading, MultiCellDS output, direct PhysiCell Studio integration |

The [XML converter](scripts/convert_model_xml.py) translates configuration for migration. Ported models must use the supported features above. The [spheroid example](examples/spheroid/README.md) shows a complete model and analysis notebook.

## Build and run

Simulation runs require a Linux host with at least one NVIDIA GPU, the CUDA driver library, a CUDA toolkit with CUB and C++20 support, a C++20 host compiler, and libyaml development headers available to `pkg-config`.

```sh
make -j8
./project_gpu config/settings.yaml
```

The default is one GPU. To run a larger simulation across GPUs on one host, add `--gpus 2` or pass `gpus=2` to Python. Every selected pair must support direct peer access and native peer atomics. See [NVLink setup and scaling](docs/benchmarks/nvlink/README.md) for tested sizes, memory limits and guidance on choosing the GPU count.

The simulator can defer GPU allocations for growth and [move selected columns into system RAM](docs/benchmarks/nvlink/README.md#system-ram-and-growth) when capacity matters.

Edit the YAML to change the model. Relative input paths resolve from the working directory. Enable `save.full_data.enable` to write snapshots to `save.folder`.

The default [compact format](docs/python-bindings.md#file-layouts) stores FP64 concentrations, shared cell profiles and binary contact graphs. Use `--snapshot-format legacy` if an existing analysis reads the original MAT matrices directly.

On macOS you can edit models, run the host checks with `make check`, and analyze snapshots with the [Python package](docs/python-bindings.md). After installing NumPy, `make check-analysis` exercises the snapshot reader without a GPU. Run `make check-gpu` on a Linux CUDA machine and `make check-multi-gpu` with two connected devices. The [SVG renderer](scripts/render_svg.py) makes cross-sections from saved data.

Run `make tidy-unused` with clang-tidy installed to check host C++ sources for unused internal functions, aliases, and using declarations. Set `CLANG_TIDY` to select a specific executable.

## One simulated day

The [3D spheroid benchmark](docs/benchmarks/spheroid/README.md) starts with one million cells. It exercises nutrient uptake, motility, division and rule-driven apoptosis. Each saved run writes 26 snapshots to local storage. The model is synthetic.

One A100-SXM4-80GB advanced **82.07 simulated minutes per wall second**. Upstream PhysiCell 1.14.2 advanced **0.483** on 46 Xeon Gold 6542Y cores. Median time across three seeds was **17.55 s versus 2,983.91 s**, or **170× end to end**, including the final filesystem sync.

Compact GPU output used 7.04 GB per run compared with 29.47 GB upstream. The [full-matrix control](docs/benchmarks/spheroid/README.md#how-much-came-from-changing-the-output-format) measures the difference at similar output sizes and checks the values recovered from both GPU formats. CPU and GPU trajectories differ.

[CPU, GPU, memory and I/O breakdown](docs/benchmarks/spheroid/head-to-head.md) · [Inputs and commands](docs/benchmarks/spheroid/README.md#reproduce-the-comparison) · [One-hour scaling test](docs/benchmarks/spheroid/sustained.md) · [90M capacity test](docs/scale-benchmark.md)

[Engine architecture](docs/engine-architecture.md) · [Validation and remaining work](TODO.md) · [Removal ledger](REMOVALS.md)
