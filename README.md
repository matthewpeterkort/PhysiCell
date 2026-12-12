# PhysiCell CUDA

A standalone, single-GPU simulator based on [PhysiCell 1.14.2](https://github.com/MathCancer/PhysiCell) and [Dante-Berth’s BioFVM fork](https://github.com/Dante-Berth/PhysiCell_vroom_vroom). It runs 3D multicellular models whose behavior can be expressed in YAML and the supported cell rules. The GPU advances diffusion, secretion and uptake, mechanics, and the cell lifecycle.

## Model support

| Supported | Outside the current scope |
|---|---|
| Regular 3D Cartesian grids with up to eight substrates | 2D runs, fixed-concentration boundaries, intracellular substrate tracking |
| Live cycle, apoptosis, necrosis, built-in motility, springs, and cell interactions | Ki-67 cycles, custom C++ callbacks, intracellular plug-ins |
| Extracellular CBHG v3 rules targeting secretion, migration speed, or a death rate | Other CBHG signals and targets |
| YAML models, CSV cell positions, CSV or MAT initial fields, JSON snapshot manifests with MAT payloads | Native XML loading, MultiCellDS output, direct PhysiCell Studio integration |

The [XML converter](scripts/convert_model_xml.py) translates configuration for migration. Ported models must use the supported features above. The [spheroid example](examples/spheroid/README.md) shows a complete model and analysis notebook.

## Build and run

Simulation runs require a Linux host, one NVIDIA GPU, a CUDA toolkit with CUB, a C++20 host compiler with OpenMP, and libyaml development headers available to `pkg-config`.

```sh
make -j8
./project_gpu config/PhysiCell_settings.yaml
```

Edit the YAML to change the model. Relative input paths resolve from the working directory. Enable `save.full_data.enable` to write snapshots to `save.folder`.

On macOS you can edit models, run the host checks with `make check` and Homebrew’s `libomp`, and analyze snapshots with the [Python package](docs/python-bindings.md). Run simulations and `make check-gpu` on a Linux CUDA machine. The [SVG renderer](scripts/render_svg.py) makes cross-sections from saved data.

## 90M-cell benchmark

One A100-SXM4-80GB advanced **90 million cells through 7.2 simulated seconds in 1.86 s end to end**, using **20.61 GiB peak sampled VRAM**. That is **0.065 simulated minutes per wall-clock second**, based on five CUDA runs. This synthetic capacity fixture runs 12 diffusion steps and holds population constant. Division, death, rules, springs, interactions, and snapshots are disabled. [Fixture, timings, and reproduction](docs/scale-benchmark.md)

[Engine architecture](docs/engine-architecture.md) · [Validation and remaining work](TODO.md) · [Removal ledger](REMOVALS.md)
