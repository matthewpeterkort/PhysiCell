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

See the [90-million-cell scale benchmark](docs/scale-benchmark.md) for the exact workload configuration and ARC results.

CUDA owns cell slots, stable IDs, both voxel indexes, secretion, built-in motility and forces, standard rules and lifecycle, and built-in spring and cell interactions. Generated populations without CSV positions or initial parameter distributions are seeded in their final device slots. Their positions and orientations use the CUDA random stream keyed by seed and stable cell ID. CSV positions and initial parameter distributions use the host loader. MultiCellDS snapshots read those records or the downloaded device state directly. The snapshots-off path has one initial field upload and a final population-count read.

The resident mode supports regular 3D grids without fixed-concentration nodes or intracellular substrate tracking. It supports up to eight substrates, the standard live, apoptosis, and necrosis cycles, and extracellular rules targeting secretion, migration speed, or a death rate. Configuration errors identify unsupported models or state. `PHYSICELL_GPU_CELL_CAPACITY` sets the maximum live population. The default reserves 50% growth and at least 64 slots. `PHYSICELL_GPU_SPRING_DEGREE` can raise the adjacency budget for attack links. Capacity exhaustion terminates the run with a diagnostic. Run `make check-gpu` for snapshot and forced event checks. Set `PHYSICELL_CPU_REFERENCE` to a prior CPU executable to include historical trajectory parity.

CUDA mechanics defaults to 10 µm bins. The spatial pass reads compact geometry in bin order, evaluates forces, and moves each cell in the same kernel. Models with enabled cell interactions or automated springs that can attach use the ordered 30 µm path. For performance comparisons on compatible models, set `PHYSICELL_GPU_MECHANICS_BIN_WIDTH=15` for the lower-memory fine grid or `30` for the coarse baseline.

Secretion applies each voxel's cells in the same order as the serial reference. The integration tests exercise multiple cells sharing a voxel. `make bench` runs the CPU version of the BioFVM component benchmark.

The mechanics timestep uses compact voxel ranges when contact events and automated springs are disabled. Within each range, cells are visited in dense slot order. This keeps the same force law and can change floating-point accumulation order. Contact events and automated springs use the ordered linked bins because the order can affect which interactions occur.

See the [CUDA port plan](CUDA_PORT_PLAN.md), the [removal ledger](REMOVALS.md) for retired code and reference revisions, and the [TODO](TODO.md) for the deferred PhysiMeSS decision. Original license and citation notices are in the source headers.
