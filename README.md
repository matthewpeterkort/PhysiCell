# PhysiCell CUDA

A standalone GPU simulator based on [PhysiCell 1.14.2](https://github.com/MathCancer/PhysiCell) and [Dante-Berth’s BioFVM fork](https://github.com/Dante-Berth/PhysiCell_vroom_vroom). It runs 3D multicellular models whose behavior can be expressed in YAML and the supported cell rules. The GPU advances diffusion, secretion and uptake, mechanics, and the cell lifecycle.

## Model support

| Supported | Outside the current scope |
| --- | --- |
| Regular 3D Cartesian grids with up to eight substrates | 2D runs, fixed-concentration boundaries, intracellular substrate tracking |
| Live cycle, apoptosis, necrosis, built-in motility, springs, and cell interactions | Ki-67 cycles, custom C++ callbacks, intracellular plug-ins |
| Extracellular CBHG v3 rules targeting secretion, migration speed, or a death rate | Other CBHG signals and targets |
| YAML models, CSV cell positions, CSV or MAT initial fields, lossless compact snapshots | Native XML loading, MultiCellDS output, direct PhysiCell Studio integration |

The [XML converter](scripts/convert_model_xml.py) translates configuration for migration. Ported models must use the supported features above.

## Build and run

Simulation runs require a Linux host with at least one NVIDIA GPU, the CUDA driver library, a CUDA toolkit with CUB and C++20 support, a C++20 host compiler, and libyaml development headers available to `pkg-config`.

```sh
make -j8
./project_gpu config/settings.yaml
```

Use `./project_gpu --validate config/settings.yaml` to check the model, imports, grid and slot limits without initializing a GPU or writing output. Validation does not estimate free memory or check peer access.

Use `--capacity N` to set a total slot limit for the run. Leave space for daughter cells when the population can grow.

Start with one GPU. For a larger model on one host, use `--gpus 2` or pass `gpus=2` to Python. Every selected pair must support direct peer memory access and native peer atomics. To compare GPU counts, use the same input and output schedule and include startup and the final write.

With independent births and deaths, the engine can allocate device pages as the population grows and return them after removals. Use `--host-columns on` to keep eligible observations in pinned system RAM or `--host-volume-slots N` to reserve the last N volume records there. The [engine architecture](docs/engine-architecture.md#how-storage-is-chosen) explains when each option applies.

Edit the YAML to change the model. Relative input paths resolve from the working directory. Enable `save.full_data.enable` to write snapshots to `save.folder`.

The default [compact format](docs/python-bindings.md#file-layouts) stores FP64 concentrations, shared cell profiles and binary contact graphs. Use `--snapshot-format legacy` if an existing analysis reads the original MAT matrices directly.

On macOS you can edit models, run the host checks with `make check`, and analyze snapshots with the [Python package](docs/python-bindings.md). Install the test dependencies with `python -m pip install -e '.[test]'`. Run `make check-analysis` for the snapshot reader, lattice generator and model converter, or `python -m pytest -m 'not gpu'` for the full host Python suite. Run `make check-gpu` on a Linux CUDA machine and `make check-multi-gpu` with two connected devices. The [SVG renderer](scripts/render_svg.py) makes cross-sections from saved data.

Run `make tidy-unused` with clang-tidy installed to check host C++ sources for unused internal functions, aliases, and using declarations. Set `CLANG_TIDY` to select a specific executable.
