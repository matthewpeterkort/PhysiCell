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

## Rule-driven benchmark

In a 40-seed synthetic spheroid pilot, 33 starting cells grew to a median of 42.5 live cells over six simulated hours, with motility, division, nutrient-dependent apoptosis, and hourly snapshots. One A100 delivered **305 simulated minutes per wall-clock second** end to end. Upstream PhysiCell 1.14.2 delivered **148** on one Xeon Gold 6326 thread. All five comparison intervals fit the predefined screening margins for this fixture. [Model, protocol, timings, and results](examples/spheroid/README.md#rule-driven-pilot-against-upstream-1142)

The [90M fixed-population capacity test](docs/scale-benchmark.md) has its own fixture, memory results, and CPU comparison.

[Engine architecture](docs/engine-architecture.md) · [Validation and remaining work](TODO.md) · [Removal ledger](REMOVALS.md)
