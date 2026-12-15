# User guide

## Build and choose a precision

On Linux, install Make, a C++20 compiler, the CUDA toolkit with CUB, an NVIDIA driver, libyaml development headers and pkg-config. Build and run the bundled model from the repository root.

```sh
make -j8
./project_gpu --validate config/settings.yaml
./project_gpu config/settings.yaml --run-dir output/demo --snapshots on
```

Open `output/demo/run.json` for the run summary. The [Python reader](#python-interface) and host tests also work on macOS.

| Build command | Intended use |
| --- | --- |
| `make -j8` | FP32 simulation and output, 32-bit slot indexes |
| `make -j8 PRECISION=fp64` | Same model with double precision for comparison |
| `make -j8 SLOT_BITS=64` | Larger resident index range, with extra index storage |
| `make -j8 PRECISION=fp64 SLOT_BITS=64` | Reference calculation with wide slots |

Each command installs the selected binary as `./project_gpu`. The variants remain in `build/fp32/`, `build/fp64/`, `build/fp32-wide/` and `build/fp64-wide/`. Pass a specific executable to Python when comparing variants. For an explicit CUDA target, set `NVCC_FLAGS="-O3 -std=c++20 -arch=sm_80"` for an A100 or use `sm_86` for an A40. Make rebuilds the selected variant when its compiler command or flags change.

[FP32 positions](engine-architecture.md#numerics-and-precision) are stored relative to the center of the domain in steps of 0.00001 µm. Check a reference run when very small steps, steep responses or long durations matter. FP32 output rounds absolute positions to floating point, so consecutive saved positions can look identical even when the internal coordinates moved.

## Choose GPUs and reserve space

Start with one GPU. If the model needs more memory, try `--gpus 2` on one host with peer access and native peer atomics between each pair. Use `--capacity N` for the total number of slots, including expected growth. Measure a representative interval with the intended snapshot cadence and include the final write. More GPUs can increase communication time. See [one simulation across GPUs](engine-architecture.md#one-simulation-across-gpus).

## Model support

This standalone simulator implements a subset of [PhysiCell 1.14.2](https://github.com/MathCancer/PhysiCell) and builds on [Dante-Berth's fork](https://github.com/Dante-Berth/PhysiCell_vroom_vroom). You can edit models, run `make check`, and analyze saved snapshots on macOS. The simulation runs on Linux with CUDA.

| Supported | Outside the current scope |
| --- | --- |
| Regular 2D and 3D Cartesian grids with up to eight substrates and fixed-concentration faces | Fixed interior field nodes, intracellular substrate tracking |
| Live cycle, apoptosis, necrosis, built-in motility, springs, and cell interactions | Ki-67 cycles, custom C++ callbacks, intracellular plug-ins |
| Scheduled cell insertion and the compiled glioblastoma model | Loading arbitrary device extensions at runtime |
| CBHG v3 rules with substrate, pressure, damage, dead-state, and contact-count signals. Targets include secretion, migration speed, apoptosis, necrosis, cycle entry, attack, and cell-type transitions. | Other CBHG signals and targets |
| YAML models, CSV cell positions, CSV or MAT initial fields, compact and legacy snapshot layouts | Native XML loading, MultiCellDS output, direct PhysiCell Studio integration |

Use the [XML converter](../scripts/convert_model_xml.py) to migrate settings, then validate the resulting YAML. Models that depend on host callbacks, unsupported cycle types, or plugins still need a model port.

## Configure a model

Edit [settings.yaml](../config/settings.yaml) and its referenced CSV files. Run from the repository root for these relative paths. Changing a YAML model requires no recompilation. See the [supported model features](#model-support) before converting a model.

```sh
./project_gpu --validate config/settings.yaml
./project_gpu config/settings.yaml --snapshots on --run-dir output/first
```

Validation parses the model, reads inputs and checks dimensions, feature support and numeric limits. It does not start a GPU. Available memory and peer capability are checked when execution begins. Use a different directory for each run. The CLI can reuse a path and overwrite files with the same names.

### YAML reference

The table groups related keys under their parent. Use matching physical units throughout. The unit labels do not convert input numbers.

| Section | Keys | Meaning |
| --- | --- | --- |
| `domain` | `x_min`, `x_max`, `y_min`, `y_max`, `z_min`, `z_max`, `dx`, `dy`, `dz`, `use_2D` | Use uniform spacing on the active axes. Set `use_2D: true` for planar geometry. |
| `overall` | `max_time`, `time_units`, `space_units` | The loop starts a step while time is at or below the limit. Read the actual stop time from the summary. |
| `overall` | `dt_diffusion`, `dt_mechanics`, `dt_phenotype` | Positive step lengths. Defaults are 0.01, 0.1 and 6. Mechanics and phenotype first run on the initial step. |
| `save` | `folder`, `full_data.enable`, `full_data.interval` | Full saves include initial, scheduled and final frames. Use a positive interval when enabled. |
| `options` | `random_seed` | Use an unsigned integer to repeat the draw stream. `random` and `system_clock` request a seed from the clock. |
| `options` | `virtual_wall_at_domain_edge`, `disable_automated_spring_adhesions` | Enable wall forces or disable dynamic springs. A wall is a force. It cannot guarantee that every cell stays inside. |
| `options` | `legacy_cell_defaults_copy`, `legacy_random_points_on_sphere_in_divide` | The first changes inheritance of cell defaults. Leave the second false. |
| `options` | `gpu_mechanics_bin_width`, `gpu_spring_degree` | Choose a supported width for spatial traversal or raise the positive spring budget. See launch settings below. |
| `microenvironment_setup.substrates[]` | `name`, `units`, `initial_condition`, `physical_parameter_set.diffusion_coefficient`, `physical_parameter_set.decay_rate` | Define up to eight extracellular fields. Match names used by cells and rules. The substrate order determines field storage. |
| Substrate boundaries | `Dirichlet_boundary_condition`, `Dirichlet_options` | Enable a substrate's default boundary to set all six faces, then override individual faces by `ID`. Unset faces use no flux. |
| `microenvironment_setup.options` | `initial_condition.enabled`, `type`, `filename` | Load an initial field from CSV or MATLAB v4. Supply voxel coordinates and a value per substrate. Leave `dirichlet_nodes.enabled` and `track_internalized_substrates_in_each_agent` off. |
| `cell_definitions[]` | `name`, `ID`, `parent_type`, `phenotype`, `custom_data` | Names and configured type IDs identify cell types. Put a parent before any derived type. |
| `phenotype` | `cycle`, `death`, `volume`, `geometry` | Configure the live cycle, phase rates or durations, division, apoptosis, necrosis, initial volumes and geometry. |
| `phenotype` | `mechanics`, `motility`, `secretion` | Set force strengths, adhesion range, motion, chemotaxis and per-substrate secretion, saturation, uptake and export. |
| `phenotype` | `cell_interactions`, `cell_transformations` | Define target-type rates for ingestion, attack, fusion and type changes. |
| `cell_definitions[].initial_parameter_distributions` | `enabled`, `distributions[]` | Each entry selects a behavior and a distribution. Supported names are `Uniform`, `LogUniform`, `Normal`, `LogNormal` and `Log10Normal`. Use `min` and `max` or `mu` and `sigma`, with optional bounds. |
| `cell_rules[]` | `enabled`, `protocol`, `version`, `format`, `folder`, `filename` | Load a CBHG v3 CSV. See the [rule rows](../config/cell_rules.csv) and [parser](../src/config/load_cell_rules.cpp). |
| `initial_conditions.cell_positions` | `enabled`, `type`, `folder`, `filename` | A [cell CSV](../config/cells.csv) supplies positions and types, optionally with supported behavior overrides. |
| `cell_insertions[]` | `time`, `positions` | Insert a CSV batch at the first diffusion boundary at or after the requested simulation time. |
| `extensions.glioblastoma` | `tumor`, `car_t_cells`, `break_distance` | Enable the [compiled glioblastoma module](#enable-the-glioblastoma-model-extension) and set its response and contact parameters. |
| `user_parameters` | `number_of_cells`, `random_seed` | Set `number_of_cells` as a typed integer parameter with a value **per type**. Set it to zero for CSV-only seeding. An integer seed here overrides the seed under `options`. |

### Configure a 2D domain

Set `domain.use_2D: true` and use equal `dx` and `dy`. The field uses a single XY layer of thickness `dz` centered at zero. Only X and Y faces can fix field concentrations. Generated, imported, and scheduled cells start at `z = 0`, and motion and division stay in that plane. Cell radii and volume parameters retain their usual units.

### Use cell behavior rules

The CUDA evaluator can read extracellular concentrations, `pressure`, `damage`, and `dead`. Contact counts include `contact with live cell`, `contact with dead cell`, and `contact with <cell type>`. Pressure and contacts come from the most recent mechanics pass. A type-specific count includes both live and dead neighbors of that type.

Rules run during the phenotype update. A cycle-entry rule applies to the current live-cycle update. Attack rates are available to subsequent mechanics passes. The next phenotype update uses the stored transformation rates before evaluating rules for the cell's current type. The [extended tumor–immune example](../examples/tumor_immune_extended/README.md) uses these rules together.

### Schedule cell insertion

```yaml
cell_insertions:
  - time: 60
    positions: config/first-dose.csv
  - time: 120
    positions: config/second-dose.csv
```

Each file has an `x,y,z,type` header. Supply positions inside the domain and names from `cell_definitions`. Inserted cells start with their type defaults. Entries due at the same boundary execute in YAML order, and IDs follow CSV row order within a batch.

The engine inserts a batch before transport, phenotype, and mechanics for that step. The initial snapshot precedes time-zero doses. A scheduled snapshot at the same boundary as a later dose also precedes insertion. For example, the day-7 frame in the sequential PBT025 run still contains only the first group. Checkpoints record which batches already ran and verify the CSV inputs on restart.

The default capacity includes every configured batch and the usual division headroom. When setting `--capacity` explicitly, leave room for the largest expected live population, including inserted cells and daughters. A batch that exceeds available capacity fails before any of its cells are inserted.

### Enable the glioblastoma model extension

The compiled CUDA extension adds oxygen-dependent tumor proliferation and necrosis, immunostimulant secretion, and antigen-specific CAR T-cell docking and killing. Define the named substrates, cell types, and custom scalars in the same model. The default build includes the extension.

The [21-day example](../examples/glioblastoma/README.md) uses the same [model settings](../examples/glioblastoma/model.yaml) for the synthetic benchmark and the reconstructed PBT025 tissue. Both disable tumor division and use antigen levels on a 0 to 100 scale. The following smaller example illustrates the YAML structure with a normalized antigen scale and one CAR T-cell type.

```yaml
extensions:
  glioblastoma:
    break_distance: 18
    tumor:
      type: tumor
      oxygen: oxygen
      stimulant: immunostimulatory factor
      oncoprotein: oncoprotein
      proliferation_threshold: 5
      proliferation_saturation: 38
      necrosis_threshold: 5
      necrosis_max: 2.5
      necrosis_rate: 0.0028
      deterministic_necrosis: false
      stimulant_secretion: 10
      exchange_after_kill: phenotype_refresh
    car_t_cells:
      - type: egfr_car
        antigen: EGFR_antigen_level
        antigen_threshold: 0.25
        antigen_saturation: 1
        min_attachment_distance: 8
        max_attachment_distance: 18
        attachment_rate: 0.1
        kill_rate: 0.025
        attachment_lifetime: 60
        max_motile_occupancy: 8
        direction_distribution: uniform_polar_angle
```

Distances use the model's spatial units. Rates and lifetimes use its simulation clock. Give each CAR T-cell type enabled single-substrate chemotaxis toward the stimulant. Configure elasticity under each cell type's mechanics and the stimulant's secretion target under the tumor's substrate settings. Supply antigen and oncoprotein as non-conserved tumor scalars. Type defaults work for uniform values. Initial cell CSV columns such as `custom:oncoprotein` and `custom:EGFR_antigen_level` allow heterogeneous tumors.

Disable automated springs, generic cell interactions, transformations and asymmetric division for this extension. Each CAR T cell can dock to one tumor cell. Set `options.gpu_spring_degree` to cover the largest number of simultaneous attachments to a tumor cell. It defaults to 16, and exceeding the reserved degree fails the run. With 32-bit slots that reserves 68 bytes of attachment storage per slot, including the link count. You can dose multiple CAR T-cell types using scheduled insertion.

The extension uses the first eligible tumor in the actor's mechanics voxel, including when the attachment draw fails. It resolves competing events in resident slot order. Set `break_distance` explicitly because the published code takes the cutoff from whichever cell first invokes its contact callback.

| Optional setting | Default | Effect in the example |
| --- | --- | --- |
| CAR T-cell `max_motile_occupancy` | No limit | A voxel with more than eight cells, counting the CAR T cell itself, suppresses active movement. The cell can still dock and mechanical forces can still move it. |
| CAR T-cell `direction_distribution` | `uniform_sphere` | `uniform_polar_angle` draws the polar angle uniformly. This gives the poles more weight than sampling uniformly over the sphere. |
| Tumor `exchange_after_kill` | `immediate` | `phenotype_refresh` retains the previous exchange coefficients for a kill between phenotype updates. Death and the rates reported in snapshots change immediately. A kill on a phenotype step uses the new rates right away. |

The `is_motile` column reflects suppression at the last mechanics update. Distinguish it from passive motion and the speed of an active cell. See [glioblastoma model validation](glioblastoma-validation.md) for the reference behavior, measured outcomes, and remaining uncertainties.

## Python interface

Use the `physicell` package to launch a YAML model and read its saved snapshots. Each call to `run()` launches its own `project_gpu` process, so a notebook can run several models without sharing engine state. The API runs each model to completion. For time-series analysis, use the snapshots the run produces at its configured cadence.

### Install

Use Python 3.10 or newer. From the repository root, create the environment once. Skip the first command if you already have `.venv`. Using the interpreter directly keeps installation and execution in the same environment even when your shell aliases `python` or `pip`.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python -c 'from physicell import Snapshot'
```

The install includes NumPy. Editable mode picks up Python changes from the checkout. Start Python with `.venv/bin/python` or select that interpreter in your editor.

To run simulations, [build `project_gpu`](#build-and-choose-a-precision) on a Linux CUDA machine. You can analyze existing snapshots without CUDA.

### Run a model

Run this example from the repository root. Use a new output directory for each run.

```python
from physicell import run

result = run(
    "config/settings.yaml",
    output_dir="output/python-demo",
    snapshots=True,
)
print(result.simulation_time, result.time_units, result.cell_count)
print(result.log_path)
```

By default, `run()` looks for `project_gpu` in the simulator's working directory and then on `PATH`. You can pass an explicit `executable` path. Set `cwd` to the directory from which the simulator should resolve model inputs such as CSV files. Paths passed as arguments to `run()` resolve from Python's working directory.

The output directory contains `run.json` with the final time, cell count, and simulation loop wall time. The timer starts after initialization and includes scheduled and final snapshots. Standard output and errors go to `run.log`.

## Launch settings

Choose the model in YAML and select resources at launch. CLI arguments and Python keywords override YAML only where both are available. An em dash means there is no separate control on that interface. Diagnostic variables affect the process environment. Python inherits it when launching the executable.

| Setting | YAML | CLI | Python `run()` | Default | Environment |
| --- | --- | --- | --- | --- | --- |
| Output directory | `save.folder` | `--run-dir PATH` | `output_dir` | Python requires a new directory | — |
| Write snapshots | `save.full_data.enable` | `--snapshots on\|off` | `snapshots` | Model setting | — |
| Save interval | `save.full_data.interval` | — | — | Model setting | — |
| Checkpoint file | — | `--checkpoint PATH` | `output_dir/latest.pc` when enabled | Off | — |
| Checkpoint interval | — | `--checkpoint-interval N` | `checkpoint_interval` | Off | — |
| Restart file | — | `--resume PATH` | `resume_from` | Fresh run | — |
| Cell file format | — | `--snapshot-format compact\|legacy` | `snapshot_format` | `compact` | — |
| Number of GPUs | — | `--gpus N` | `gpus` | 1 | — |
| Total cell slots | — | `--capacity N` | `cell_capacity` | At least 64, plus growth headroom when division is possible | — |
| Pin eligible columns | — | `--host-columns on\|off` | `host_columns` | Off | — |
| Volume slots in host memory | — | `--host-volume-slots N` | `host_volume_slots` | 0 | — |
| Mechanics bin width in µm | `options.gpu_mechanics_bin_width` | — | — | Spatial traversal defaults to 10 and accepts 15 or 30. Ordered contacts use 30. | — |
| Spring adjacency budget | `options.gpu_spring_degree` | — | — | Model requirement | — |
| Model | File contents | Positional path | `model` | CLI uses `config/settings.yaml` | — |
| Validate only | — | `--validate` | — | Off | — |
| Executable and working directory | — | Invocation path and directory | `executable`, `cwd` | See Python interface | — |
| Timeout in seconds | — | — | `timeout` | None | — |
| Phase timings | — | — | — | Off | `PHYSICELL_REPORT_PHASE_TIMES` |
| Final state scan | — | — | — | Off | `PHYSICELL_REPORT_STATE` |
| Field traffic | — | — | — | Off | `BIOFVM_REPORT_TRANSFERS` |

Every selected GPU pair must support peer memory access and native peer atomics. Allow room for daughters in the total slot limit. `run(model, output_dir=directory, gpus=2, cell_capacity=1024)` reserves 1,024 slots across both GPUs. Reserving addresses does not guarantee enough VRAM to fill every slot.

Single-GPU FP32 [spatial movement](engine-architecture.md#spatial-forces-and-movement) can use 12 extra bytes per reserved slot. A fused movement warning means the run will use less memory and may take longer. The selection is automatic.

The [storage policy](engine-architecture.md#how-storage-is-chosen) determines which columns can move into pinned RAM. The volume tail cannot exceed the slot limit. Unoccupied host slots still count towards the host memory budget. Set the [diagnostic variables](engine-architecture.md#diagnostics) to `1` when needed. Unset them to turn diagnostics off. A value of `0` still enables the check.

If the simulator exits with an error, `SimulationError` gives you its `returncode` and `log_path`. An optional `timeout` in seconds raises `subprocess.TimeoutExpired` and leaves the log and any output already written in place.

## Checkpoint and restart

Checkpoints let a new process continue a run. Use snapshots for analysis. The following commands save a checkpoint at 0.3 simulated minutes and replay the rest of the bundled model in a new directory.

```sh
./project_gpu config/settings.yaml --snapshots on --run-dir output/first \
    --checkpoint output/first/latest.pc --checkpoint-interval 0.3
./project_gpu config/settings.yaml --snapshots on --run-dir output/resumed \
    --resume output/first/latest.pc
```

In Python, pass `checkpoint_interval=0.3` to `run()`. The result's `checkpoint_path` is `None` until the first completed save. If the job stopped early, look for `latest.pc` in the first output directory.

```python
from physicell import run

resumed = run("config/settings.yaml", output_dir="output/python-resumed",
              snapshots=True, resume_from="output/first/latest.pc")
```

- Keep the same executable, model and input files, capacity, host volume placement and snapshot settings. Load only checkpoints you trust.
- The interval uses model time units, independent of snapshot cadence. Each checkpoint waits for any pending snapshot and synchronously replaces the previous checkpoint after writing the new file. Choose storage that survives the job.
- The resumed run writes only subsequent frames and the final snapshot when saves are enabled. Supply a checkpoint interval again to continue periodic saves. On the CLI, also supply the new checkpoint path.

## Read saved cells and fields

```python
snapshot = result.final_snapshot
if snapshot is not None:
    positions = snapshot.cell_column("position")
    cytokine = snapshot.substrate("cytokine")
    print(positions.shape, cytokine.shape)
```

`result.snapshots` lists the initial, numbered, and final manifest paths in run order. Use `Snapshot(path)` to open any saved JSON manifest, including one from a previous run.

```python
from physicell import Snapshot

snapshot = Snapshot("output/python-demo/final.json")
cells = snapshot.cells()
fields = snapshot.fields()
print(snapshot.metadata["cells"]["columns"])
```

`cells()` returns one row per cell. `cell_column(name)` uses the manifest's column offsets and returns a one-dimensional array for scalars or a two-dimensional array for vectors. `fields()` returns one row per voxel with XYZ, voxel volume, and substrate concentrations. `substrate(name)` selects a concentration in voxel order.

Use the individual column and substrate methods for large runs. Opening a manifest only reads metadata. Dense data is memory-mapped, and requesting a shared cell column allocates just the requested result plus decoding work space. Materializing the full cell matrix costs four or eight bytes per value, plus temporary storage. Keep the manifest and its companions in the same directory. Copy a slice to make it writable.

### Inspect a snapshot in 3D

After [creating the virtual environment](#install), install [PyVista](https://docs.pyvista.org/) and open a saved 3D frame without running a simulation.

```sh
.venv/bin/python -m pip install -e '.[viz]'
.venv/bin/python examples/glioblastoma/view.py
```

The [glioblastoma example](../examples/glioblastoma/README.md#inspect-the-tissue-in-3d) covers camera controls and Jupyter. For your own simulation, load a saved snapshot in the same environment.

```python
import pyvista as pv
from physicell import Snapshot
from physicell.visualization import cell_cloud, field_grid

frame = Snapshot("output/python-demo/final.json")
cells = cell_cloud(frame)
fields = field_grid(frame, "cytokine")
cells.save("cells.vtp")
fields.save("cytokine.vti")

view = pv.Plotter()
actor = view.add_mesh(cells, scalars="cell_type", style="points_gaussian",
                      render_points_as_spheres=True, emissive=False)
actor.mapper.scale_array = "radius"
view.show()
```

`cell_cloud` returns one point per cell with XYZ coordinates, exact IDs, radii, types and death flags. Pass extra column names to include per-cell values. `field_grid` stores concentrations at voxel centers and includes all substrates if you omit the names. Both datasets keep the simulation time and units. You can open the exported files together in ParaView. Each selected array takes host memory, so load one frame at a time for large runs.

### Draw a cross-section

The [SVG renderer](../scripts/render_svg.py) draws the cells that intersect a horizontal plane. The radius of each circle depends on the cell radius and its distance from the plane. Add `--substrate` to color the nearest voxel layer.

```sh
.venv/bin/python scripts/render_svg.py output/python-demo/final.json --z 0 --substrate cytokine -o output/python-demo/center.svg
```

### Contacts and stable IDs

Use `snapshot.cell_ids()` for exact, read-only `uint64` IDs. The optional `snapshot.cell_id_column("attack_target")` uses the largest `uint64` value for no target. Matrix entries above the consecutive integer range of FP32 (2²⁴) or FP64 (2⁵³) contain NaN. The `cells.exact_ids` files preserve those identifiers. Do not cast the matrix column back to integers.

A graph uses rows in this snapshot. Rows can change after cell removal. Track cells across snapshots by the `ID` column. For example, to recover the stable IDs of the neighbors for the first row in a nonempty snapshot, use

```python
ids = snapshot.cell_column("ID")
offsets, targets = snapshot.graph("neighbors")
if len(ids):
    print(ids[0], ids[targets[offsets[0]:offsets[1]]])
```

The same method accepts `"attached"` and `"springs"`. It returns read-only arrays in compressed sparse row (CSR) format. The slice between successive offsets preserves the recorded traversal order. An empty graph needs no edge file.

### File layouts

The JSON manifest describes how to reconstruct the logical matrices. The Python reader supports all three versions.

| Version | Cells | Fields | Graphs |
| --- | --- | --- | --- |
| 1, selected with `legacy` | Full MAT v4 | Full MAT v4 with XYZ and volume | Text adjacency by stable ID |
| 2, previous compact writer | MAT v4 and optional type defaults with overrides | Voxel-major FP64 | Text adjacency by stable ID |
| 3, default | MAT v4 and shared type values or profiles | Uniform values or substrate-major planes | CSR over snapshot rows |

The manifest records `cells.scalar_type` as `f32-le` or `f64-le`. Both writers use MATLAB v4 single (MOPT 10) or double (MOPT 0) according to the build. Older manifests without a scalar type use double. For a consumer that requires doubles, select `PRECISION=fp64` when building.

Version 3 uses little-endian binary payloads. The field file contains one floating-point value per substrate for a uniform initial field, or one contiguous plane per substrate with x varying fastest. The mesh axes and voxel volume are in the manifest. `fields()` reconstructs the full matrix, while `substrate(name)` returns a read-only view.

For shared cell values, the manifest lists the logical column indices stored outside the MAT matrix. The remaining columns stay in logical order. A `profiles` file holds a row-major table in the selected precision followed by one unsigned 32-bit table index per cell. For `type_defaults`, the table follows manifest type order. Each subsequent batch starts with a 32-bit override count, followed by that many 32-bit offsets and floating-point values. A count of `0xffffffff` marks a dense batch. The reader checks the table sizes, indices and offsets.

Each nonempty `csr-slots-u32-le` file contains `cell_count + 1` unsigned 32-bit offsets followed by unsigned 32-bit target rows. A null filename denotes an empty graph. `make check-analysis` exercises the three reader versions and malformed inputs without a GPU.

### Timing and memory

The engine captures a consistent state before the next update. Large compact cell matrices with shared profiles stream through two bounded host buffers. Fields, graph data, profile mappings and full-record fallbacks still use host memory proportional to the captured data. Initial per-cell overrides are written inline. The simulator waits for any pending background write before the next capture and before publishing `run.json`. A finished process has closed its files.

See [runtime diagnostics](engine-architecture.md#diagnostics) for phase timings and the cost of final state checks.
