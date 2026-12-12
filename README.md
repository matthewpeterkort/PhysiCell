# PhysiCell

Standalone fork of [PhysiCell 1.14.2](https://github.com/MathCancer/PhysiCell) and [Dante-Berth's accelerated BioFVM fork](https://github.com/Dante-Berth/PhysiCell_vroom_vroom). The simulator runs diffusion, cell secretion and uptake, phenotype and rules, and cell mechanics on a Cartesian grid.

## Build and run

Use a Linux host with an NVIDIA GPU, a CUDA toolkit that provides `nvcc` and the CUB headers, an OpenMP-capable C++20 host compiler, and libyaml development headers with `pkg-config`. The Makefile picks up `nvcc` from your path and uses the installed toolkit. The integration checks also need Python 3 and PyYAML.

```sh
make -j8
./project_gpu
make check-gpu
```

The default run reads [config/PhysiCell_settings.yaml](config/PhysiCell_settings.yaml). Pass a different YAML file to select a model. The simulator reads the config at startup, so edits take effect on the next run. Relative input paths are resolved from the working directory. Set `save.full_data.enable` to `true` to write snapshots to `save.folder`.

Convert an existing PhysiCell XML model with the standalone [converter](scripts/convert_model_xml.py).

```sh
python3 scripts/convert_model_xml.py existing-model.xml model.yaml
./project_gpu model.yaml
```

Render a cross-section after the run with Python 3.

```sh
python3 scripts/render_svg.py output/final.json --z 0 --substrate cytokine
```

The renderer writes `output/final.svg` using the JSON manifest and its companion MAT files. Omit `--substrate` for a cells-only view or `--z` to use the domain midpoint. Use `-o` to choose a new SVG path. The field overlay uses the nearest voxel layer and scales its colors to the range in that slice. The renderer uses only the Python standard library.

Each snapshot has a versioned JSON manifest with its simulation time, mesh, substrate metadata, cell types and columns, and relative paths to the MAT and graph files. The cell matrix has one column per cell. Each manifest entry supplies a zero-based offset and width within that column. The field matrix has one column per voxel with XYZ, volume, and substrate values. The mesh file is written once and shared by the snapshots in the run.

`make check` runs the host BioFVM component tests. On macOS those tests default to Apple Clang with Homebrew's `libomp`. Use `make bench-gpu ARGS="80 80 40 5000 100"` to benchmark the CUDA BioFVM component. Set `BIOFVM_REPORT_TRANSFERS=1` to print simulation field transfer counts and bytes.

## Python

Use the Python package to run YAML models from a notebook or script and open saved cell and field arrays in NumPy. Build `project_gpu` for simulation runs. You can also analyze existing snapshots on a machine without CUDA. [Install and use the Python bindings](docs/python-bindings.md)

The [3D spheroid notebook](examples/spheroid/README.md) runs a small model from Python and compares its saved trajectories with a pinned CPU reference.

## Source layout

| Path | Responsibility |
|---|---|
| [`src/main.cpp`](src/main.cpp) | Command-line arguments and exit status. |
| [`src/engine/`](src/engine) | Run lifetime, simulation time, phase scheduling, resident population ownership, and snapshot cadence. |
| [`src/cell_model/`](src/cell_model) | Cell definitions, phenotype, signals, and behavior rules. |
| [`src/microenvironment/`](src/microenvironment) | BioFVM meshes, substrate fields, host solvers, and agent utilities. |
| [`src/cuda/`](src/cuda) | Device field solver, mechanics, and resident cell timestep. The build compiles `runtime.cu`, which includes the private `resident_cells.cuh` implementation. |
| [`src/config/`](src/config) | Load and validate YAML settings and build cell definitions and initial tissue. Model inputs live in [`config/`](config). |
| [`src/output/`](src/output) | Write JSON manifests, MAT data, and contact graphs. |
| [`tests/`](tests) | BioFVM checks and benchmarks, simulator integration tests, and snapshot parity. |

See the [engine architecture](docs/engine-architecture.md) for the run boundary and timestep sequence.

To load the [repository coding skills](AGENTS.md), run `git submodule update --init --recursive`. Git fetches the two pinned upstream repositories when you initialize them.

## 90M-cell benchmark

One A100 advanced 90 million cells through 7.2 simulated seconds in **1.86 s end to end** with **20.61 GiB peak VRAM**, about **1,660×** faster than the upstream CPU benchmark on ARC. Both runs used the same starting positions, model configuration, five substrates, and timestep schedule. Snapshots were disabled.

| Metric | Upstream PhysiCell 1.14.2 CPU | CUDA |
|---|---:|---:|
| Hardware | 12 Xeon Gold 6132 cores | 1 A100-SXM4-80GB |
| Simulation loop | 39.78 min | 0.949 s |
| Whole process | 51.48 min | 1.858 s |
| Peak host RSS | 453.99 GiB | 204 MiB |
| Peak device VRAM | 0 | 20.61 GiB |

The CPU adapter runs upstream mechanics and diffusion and serializes secretion to preserve updates within shared voxels. The engines use different random streams after initialization. The CPU column is one completed 90M run. CUDA timings are medians of five runs of the adaptive slab build with rolling force geometry. [CPU adapter, effective config, and raw logs](docs/benchmarks/upstream-cpu/README.md) · [Current A100 results and reproduction](docs/scale-benchmark.md)

## Model support

CUDA owns cell slots, stable IDs, both voxel indexes, secretion, built-in motility and forces, standard rules and lifecycle, and built-in spring and cell interactions. Generated populations without CSV positions or initial parameter distributions are seeded in their final device slots. Positions and any needed orientations use the CUDA random stream keyed by seed and stable cell ID. CSV positions and initial parameter distributions use the host loader. Snapshots read those records or the downloaded device state directly. CUDA initializes uniform fields on-device. With snapshots disabled, the engine reads back the final population summary. Adaptive slabs also read a table of layer offsets to plan each mechanics pass.

The resident mode supports regular 3D grids without fixed-concentration nodes or intracellular substrate tracking. It supports up to eight substrates, the standard live, apoptosis, and necrosis cycles, and extracellular rules targeting secretion, migration speed, or a death rate. Configuration errors identify unsupported models or state. `PHYSICELL_GPU_CELL_CAPACITY` sets the maximum live population. The default reserves at least 64 slots and adds 50% growth when the model permits division. `PHYSICELL_GPU_SPRING_DEGREE` can raise the adjacency budget for attack links. Capacity exhaustion terminates the run with a diagnostic. Run `make check-gpu` for snapshot and forced event checks. [CUDA parity instructions](docs/gpu-hillclimb.md) cover comparison with a pinned CUDA build that reads YAML and writes JSON manifests.

CUDA mechanics defaults to 10 µm bins. The spatial pass reads compact geometry in bin order, evaluates forces, and moves each cell in the same kernel. Models with enabled contact events or automated springs with a nonzero attachment budget use the ordered 30 µm path. For performance comparisons on compatible models, set `PHYSICELL_GPU_MECHANICS_BIN_WIDTH=15` for the lower-memory fine grid or `30` for the coarse baseline.

The saved 90M fixture selects adaptive slabs through `options.gpu_mechanics_work: slab`. Each window stages the pre-move positions and force inputs for its cells and their neighbors. Models without that setting use the full spatial view on compact mechanics runs. Set `PHYSICELL_GPU_MECHANICS_WORK=spatial` to override the fixture for a comparison. With contact capture enabled, compact mechanics uses the full spatial view. The slab planner checks each window before movement and switches to the full view if a single layer and its halo still exceed the budget.

Secretion applies each voxel's cells in the same order as the serial reference. The integration tests exercise multiple cells sharing a voxel. `make bench` runs the CPU version of the BioFVM component benchmark.

The mechanics timestep uses compact voxel ranges when contact events and automated springs are disabled. Within each range, cells are visited in dense slot order. This keeps the same force law and can change floating-point accumulation order. Contact events and automated springs use the ordered linked bins because the order can affect which interactions occur.

See the [TODO](TODO.md) for remaining model coverage, validation, and scaling work, and the [removal ledger](REMOVALS.md) for retired code and reference revisions. Original license and citation notices are in the source headers.
