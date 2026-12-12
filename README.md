# PhysiCell

Standalone fork of [PhysiCell 1.14.2](https://github.com/MathCancer/PhysiCell) and [Dante-Berth's accelerated BioFVM fork](https://github.com/Dante-Berth/PhysiCell_vroom_vroom). The simulator runs diffusion, cell secretion and uptake, phenotype and rules, and cell mechanics on a Cartesian grid.

```sh
make -j
./project_gpu
make check-gpu
```

The default run uses the small 3D fixture in `config/` with one OpenMP thread. Run from the repository root and pass an XML file to select a different configuration. Relative CSV paths are resolved from the working directory. Set `save/full_data/enable` to `true` to write MultiCellDS snapshots to `save/folder`.

Render a cross-section after the run with Python 3.

```sh
python3 scripts/render_svg.py output/final.xml --z 0 --substrate cytokine
```

The renderer writes `output/final.svg` using the XML and its companion MAT files. Omit `--substrate` for a cells-only view or `--z` to use the domain midpoint. Use `-o` to choose a new SVG path. The field overlay uses the nearest voxel layer and scales its colors to the range in that slice. The renderer uses only the Python standard library.

The simulator requires an NVIDIA GPU, the CUDA toolkit, and an OpenMP-capable C++20 host compiler. `make check` runs the host BioFVM component tests without building the simulator. On macOS those tests default to Apple Clang with Homebrew's `libomp`.

On an NVIDIA CUDA machine:

```sh
make -j gpu
./project_gpu config/PhysiCell_settings.xml
make check-gpu
make bench-gpu ARGS="80 80 40 5000 100"
```

Set `BIOFVM_REPORT_TRANSFERS=1` to print field transfer counts and bytes.

## 90M-cell benchmark

One A100 advanced 90 million cells through 7.2 simulated seconds in **2.04 s end to end**, about **1,511×** faster than the upstream CPU benchmark on ARC. Both runs used the same starting positions, model configuration, five substrates, and timestep schedule. Snapshots were disabled.

| Metric | Upstream PhysiCell 1.14.2 CPU | CUDA |
|---|---:|---:|
| Hardware | 12 Xeon Gold 6132 cores | 1 A100-SXM4-80GB |
| Simulation loop | 39.78 min | 1.046 s |
| Whole process | 51.48 min | 2.044 s |
| Peak host RAM | 453.99 GiB | 203 MiB |
| Peak device VRAM | 0 | 28.65 GiB |

The CPU adapter runs upstream mechanics and diffusion and serializes secretion to preserve updates within shared voxels. The engines use different random streams after initialization. The CPU column is one completed run on 12 cores. CUDA timings are medians of five runs from PR #1. The [benchmark table in TODO](TODO.md#90m-benchmark-baseline) also records the rolling-slab measurements in PR #2. [Effective XML, hardware, raw logs, and reproduction](docs/benchmarks/upstream-cpu/README.md) · [Scale test history](docs/scale-benchmark.md)

## Model support

CUDA owns cell slots, stable IDs, both voxel indexes, secretion, built-in motility and forces, standard rules and lifecycle, and built-in spring and cell interactions. Generated populations without CSV positions or initial parameter distributions are seeded in their final device slots. Positions and any needed orientations use the CUDA random stream keyed by seed and stable cell ID. CSV positions and initial parameter distributions use the host loader. MultiCellDS snapshots read those records or the downloaded device state directly. CUDA initializes uniform fields on-device. A snapshots-off run with generated cells and a uniform field reads back only the final population summary.

The resident mode supports regular 3D grids without fixed-concentration nodes or intracellular substrate tracking. It supports up to eight substrates, the standard live, apoptosis, and necrosis cycles, and extracellular rules targeting secretion, migration speed, or a death rate. Configuration errors identify unsupported models or state. `PHYSICELL_GPU_CELL_CAPACITY` sets the maximum live population. The default reserves at least 64 slots and adds 50% growth when the model permits division. `PHYSICELL_GPU_SPRING_DEGREE` can raise the adjacency budget for attack links. Capacity exhaustion terminates the run with a diagnostic. Run `make check-gpu` for snapshot and forced event checks. Set `PHYSICELL_CPU_REFERENCE` to a prior CPU executable to include historical trajectory parity.

CUDA mechanics defaults to 10 µm bins. The spatial pass reads compact geometry in bin order, evaluates forces, and moves each cell in the same kernel. Models with enabled contact events or automated springs with a nonzero attachment budget use the ordered 30 µm path. For performance comparisons on compatible models, set `PHYSICELL_GPU_MECHANICS_BIN_WIDTH=15` for the lower-memory fine grid or `30` for the coarse baseline.

Secretion applies each voxel's cells in the same order as the serial reference. The integration tests exercise multiple cells sharing a voxel. `make bench` runs the CPU version of the BioFVM component benchmark.

The mechanics timestep uses compact voxel ranges when contact events and automated springs are disabled. Within each range, cells are visited in dense slot order. This keeps the same force law and can change floating-point accumulation order. Contact events and automated springs use the ordered linked bins because the order can affect which interactions occur.

See the [TODO](TODO.md) for remaining model coverage, validation, and scaling work, and the [removal ledger](REMOVALS.md) for retired code and reference revisions. Original license and citation notices are in the source headers.
