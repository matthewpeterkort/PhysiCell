# PhysiCell

Standalone fork of [PhysiCell 1.14.2](https://github.com/MathCancer/PhysiCell) and [Dante-Berth's accelerated BioFVM fork](https://github.com/Dante-Berth/PhysiCell_vroom_vroom). The simulator runs diffusion, cell secretion and uptake, phenotype and rules, and cell mechanics on a Cartesian grid.

```sh
make -j
./project
make check
```

The default run uses the small 3D fixture in `config/` with one OpenMP thread. Run from the repository root and pass an XML file to select a different configuration. Relative CSV paths are resolved from the working directory. Set `save/full_data/enable` to `true` to write MultiCellDS snapshots to `save/folder`.

Render a cross-section after the run with Python 3.

```sh
python3 scripts/render_svg.py output/final.xml --z 0 --substrate cytokine
```

The renderer writes `output/final.svg` using the XML and its companion MAT files. Omit `--substrate` for a cells-only view or `--z` to use the domain midpoint. Use `-o` to choose a new SVG path. The field overlay uses the nearest voxel layer and scales its colors to the range in that slice. The renderer uses only the Python standard library.

Linux builds use an OpenMP-capable C++ compiler. macOS builds default to Apple Clang with Homebrew's `libomp`. Override `CXX`, `OMP_FLAGS`, or `OMP_LIBS` for a different toolchain.

On an NVIDIA CUDA machine:

```sh
make -j gpu
./project_gpu config/PhysiCell_settings.xml
make check-gpu
make bench-gpu ARGS="80 80 40 5000 100"
```

The CUDA executable auto-selects GPU diffusion on 3D grids of at least one million voxels. Set `BIOFVM_GPU_MIN_VOXELS=1` to exercise CUDA with the small fixture. CUDA runs diffusion and secretion together for grids without fixed-value boundary nodes or intracellular substrate tracking. The field stays on the device until a CPU phase or snapshot needs it. CUDA also computes built-in motility. Set `BIOFVM_REPORT_TRANSFERS=1` to print transfer counts and bytes.

The resident 3D path also has experimental CUDA stages. These send results back to the CPU for the remaining timestep phases.

- `PHYSICELL_GPU_MOTION=1` runs position integration and looks up the new voxels in both grids.
- `PHYSICELL_GPU_PAIR_FORCES=1` runs built-in domain wall forces, pair forces, pressure, and ordered contact collection.
- With both motion and pair forces enabled, CUDA reuses the pair-force rows for motion. Cells whose motion inputs change during CPU interactions use the CPU position update.
- With pair forces enabled, `PHYSICELL_GPU_SPRINGS=1` proposes attachments and detachments using device draws. The host applies detachments before attachments and enforces both endpoint caps. With motion enabled, CUDA also computes elastic forces from the resulting ordered lists. The event order requires ensemble validation against the CPU model.
- With pair forces enabled, `PHYSICELL_GPU_INTERACTIONS=1` proposes phagocytosis, fusion, and attacks from the device contact graph. Competing destructive claims use the lowest stable cell ID and the host applies winners in stable-ID order. This event ordering and the seeded stream need ensemble validation against the CPU model before use in production runs.
- `PHYSICELL_GPU_MOTILITY_RANDOM=1` moves the persistence decision and random direction draw to CUDA. It uses a separate seeded stream, so a matched seed under the OpenMP reference produces a different trajectory.
- `PHYSICELL_GPU_DENSITY_RULES=1` evaluates extracellular concentration rules and computes standard volume, geometry, and damage updates. The CPU applies the results.
- `PHYSICELL_GPU_LIFECYCLE=1` selects cell transformations before rule evaluation. With density rules enabled, it also evaluates standard live, apoptosis, and necrosis transitions and computes standard daughter placement using device random draws. The CPU applies type and phase changes, allocates daughters, and removes cells.

Secretion applies each voxel's cells in the same order as the serial reference. The integration tests exercise multiple cells sharing a voxel. Use one OpenMP thread for trajectory comparisons because other stochastic cell phases still depend on thread scheduling. `make bench` runs the BioFVM benchmark with the CPU fallback.

See the [CUDA port plan](CUDA_PORT_PLAN.md), the [removal ledger](REMOVALS.md) for retired code and reference revisions, and the [TODO](TODO.md) for the deferred PhysiMeSS decision. Original license and citation notices are in the source headers.
