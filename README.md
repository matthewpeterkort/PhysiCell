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

Simulation runs require a Linux host, one NVIDIA GPU, a CUDA toolkit with CUB, a C++20 host compiler, and libyaml development headers available to `pkg-config`.

```sh
make -j8
./project_gpu config/settings.yaml
```

Edit the YAML to change the model. Relative input paths resolve from the working directory. Enable `save.full_data.enable` to write snapshots to `save.folder`.

On macOS you can edit models, run the host checks with `make check`, and analyze snapshots with the [Python package](docs/python-bindings.md). Run simulations and `make check-gpu` on a Linux CUDA machine. The [SVG renderer](scripts/render_svg.py) makes cross-sections from saved data.

Run `make tidy-unused` with clang-tidy installed to check host C++ sources for unused internal functions, aliases, and using declarations. Set `CLANG_TIDY` to select a specific executable.

## Rule-driven benchmark

The [million-cell spheroid comparison](examples/spheroid/README.md#million-cell-spheroid) exercises motility, division, nutrient depletion, and rule-driven apoptosis. A paired preflight advanced 4.125 simulated minutes and saved initial and final snapshots. One A100 took 41.8 seconds end to end. Upstream PhysiCell 1.14.2 took 134.0 seconds on 12 Xeon Gold 6326 threads with serial secretion. [Preflight setup and results](examples/spheroid/README.md#million-cell-preflight)

The [90M fixed-population capacity test](docs/scale-benchmark.md) has its own fixture, memory results, and CPU comparison.

[Engine architecture](docs/engine-architecture.md) · [Validation and remaining work](TODO.md) · [Removal ledger](REMOVALS.md)
