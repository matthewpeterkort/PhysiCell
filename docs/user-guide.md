# User guide

After [installation](#install), [build a model in Python](#build-a-model-in-python) or [run a standalone YAML file](#run-a-two-cell-experiment). NVIDIA CUDA and experimental Intel XPU use the same Python interface. The [source build instructions](#build-and-choose-a-precision) cover the standalone CLI and custom precision.

## Install

For simulations, use CPython 3.10 or newer on Linux x86-64 with glibc 2.39 or newer. Sign in to GitHub, open a successful [Python wheels run on main](https://github.com/matthewpeterkort/PhysiCell/actions/workflows/wheels.yml?query=branch%3Amain) and download **physicell** plus one backend from the same run.

| GPU | Backend artifact | System requirements |
| --- | --- | --- |
| NVIDIA | `physicell-cuda-linux-x86_64` | Driver compatible with CUDA 13.0.2 |
| Intel (experimental) | `physicell-xpu-linux-x86_64` | Intel GPU driver and Level Zero |

The [workflow](../.github/workflows/wheels.yml) uploads GitHub Actions artifacts and does not publish to PyPI. Extract the `.whl` files into an empty `wheels/` directory in your working folder. For model editing, validation and analysis without a GPU, install only the base wheel.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install wheels/*.whl
```

Select the virtual environment in your editor or start Python with `.venv/bin/python`. The base package includes the generated configuration classes and depends on NumPy, FlatBuffers and PyYAML.

### Install from a checkout

The `cuda` and `xpu` extras in [the package metadata](../pyproject.toml) select `physicell-cuda` and `physicell-xpu`, respectively. The Intel package includes the SYCL runtime.

For an editable analysis install from a checkout, run the following from the repository root.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python -c 'import physicell as pc'
```

## Build a model in Python

The base wheel exports typed configuration records from `physicell`. Use them to describe a 200 × 200 µm plane with five cells and a uniform nutrient field. The grid spacing is 20 µm and all times are in minutes. This example needs no input files.

```python
import physicell as pc

model = pc.Model(
    domain=pc.Domain(x=[-100, 100], y=[-100, 100], spacing=20, thickness=20),
    overall=pc.Overall(max_time=0.1),
    options=pc.Options(seed=42),
    save=pc.Save(full_data=pc.FullData(enabled=True, interval=0.1)),
    substrates={"nutrient": pc.Substrate(initial_condition=1)},
    cells={"probe": pc.Cell(secretion={"nutrient": pc.Secretion(uptake=0.01)})},
    initial=pc.InitialPopulation(random_per_type=5),
)
```

`pc.Model(...)` builds an editable model from typed records. You can stop here with the base wheel. With a backend installed, call `model.validate_native()` to check the engine inputs even without a visible GPU.

On a GPU, run the model for 0.1 simulated minutes and inspect the final coordinates.

```python
result = model.simulate(output_dir="output/five-cells", snapshots=True)
print(result.final_snapshot.cell_column("position"))
```

### Change the starting population

The `initial.random_per_type` count applies separately to each cell type. To try ten cells with the same seed, edit the live configuration and run again in a fresh directory.

```python
model.settings["initial"]["random_per_type"] = 10
second = model.simulate(output_dir="output/ten-cells", snapshots=True)
print(second.cell_count, second.final_snapshot.cell_column("position").shape)
```

Each row gives one cell's x, y and z coordinates in µm. In this 2D domain, z stays zero. See [editing model inputs](#edit-model-inputs-in-python) for the equivalent mapping interface and [reading snapshots](#read-saved-cells-and-fields) for time series.

For a larger experiment, [compare a complete tumor–immune model in Python and YAML](python-and-yaml-example.md). It defines seven cell types, places 2,800 cells on a lattice and schedules two later insertions.

## Run a two-cell experiment

After [installing the wheels](#install), save the raw [cell collision YAML](../examples/cell_collision/model.yaml) as `collision.yaml` in your working folder. It contains both starting positions, the movement rules and the save interval. From a repository checkout, you can copy it with `cp examples/cell_collision/model.yaml collision.yaml`.

With just the base wheel, you can check the structure of the file before moving it to a GPU machine.

```sh
.venv/bin/python -c 'import physicell as pc; pc.Model.from_yaml("collision.yaml").validate()'
```

Save this as `run.py` next to the YAML file so you can choose a different output directory for each run.

```python
import sys
import physicell as pc

model = pc.Model.from_yaml("collision.yaml")
model.validate()
result = model.simulate(output_dir=sys.argv[1], snapshots=True)
print(result.simulation_time, result.time_units, result.cell_count, "cells")
```

Run the baseline on a GPU. If you already ran the YAML example in the [README quick start](../README.md#quick-start), keep that baseline and skip this command.

```sh
.venv/bin/python run.py output/baseline
```

The two cells start 16 µm apart. The model saves their positions every four simulated minutes.

### Change the duration and compare positions

In `collision.yaml`, change `max_time: 120` under `overall` to `max_time: 60`. Keep the seed and save interval unchanged. Give each run a fresh output directory.

```sh
.venv/bin/python run.py output/short
```

Read the final XYZ coordinates in micrometers from both runs. You can do this later on a computer without a GPU. Copy the whole run directory so the JSON manifest stays with its binary data.

```sh
.venv/bin/python - <<'PY'
import physicell as pc

for run in ("baseline", "short"):
    frame = pc.Snapshot(f"output/{run}/final.json")
    print(run, frame.simulation_time, frame.time_units)
    print(frame.cell_column("position"))
PY
```

Check the recorded time because the engine can start a step at the requested time limit. Each position row represents one cell. For models where cells divide or disappear, use `frame.cell_column("ID")` to follow cells across frames. See [reading cells and fields](#read-saved-cells-and-fields) for time series, substrate concentrations and large snapshots.

## Choose GPUs and reserve space

Start with one GPU. If the model needs more memory, try `model.simulate(output_dir="output/pair", gpus=2)` or the CLI option `--gpus 2` on one host with peer access and native peer atomics between each pair. Use `cell_capacity=N` in Python or `--capacity N` on the CLI for the total number of slots, including expected growth. Measure a representative interval with the intended snapshot cadence and include the final write. More GPUs can increase communication time. See [one simulation across GPUs](engine-architecture.md#one-simulation-across-gpus).

## Model support

This standalone simulator implements a subset of [PhysiCell 1.14.2](https://github.com/MathCancer/PhysiCell) and builds on [Dante-Berth's fork](https://github.com/Dante-Berth/PhysiCell_vroom_vroom). You can edit models, run `make check`, and analyze saved snapshots on macOS. The simulation runs on Linux with CUDA or SYCL.

| Supported | Outside the current scope |
| --- | --- |
| Regular 2D and 3D Cartesian grids with up to eight substrates, fixed-concentration faces, and optional per-cell substrate tracking | Fixed interior field nodes |
| Standard cell cycles, apoptosis, necrosis, built-in motility (including [temporal chemotaxis](settings-reference.md#temporal-chemotaxis)), springs, and cell interactions | Custom C++ callbacks and intracellular plug-ins |
| Scheduled cell insertion and built-in attacks | Loading arbitrary device extensions at runtime |
| [CBHG v3 cell behavior rules](settings-reference.md#cell-behavior-rules), including substrate exchange, cycle rates, custom data, mechanics, and cell interactions | Other rule protocols |
| YAML models, CSV cell positions, CSV or MAT initial fields, compact and legacy snapshot layouts | Native XML loading, MultiCellDS output, direct PhysiCell Studio integration |

Use the [XML converter](../tools/models/convert_model_xml.py) to migrate settings, then validate the resulting YAML. Models that depend on host callbacks or plugins still need a model port.

## Configure a model

For a single-file experiment, edit the [cell collision model](../examples/cell_collision/model.yaml). It stores the starting cells directly in [the YAML](settings-reference.md#initial-cells). For an example with external inputs, use [the bundled tumor–immune model](../examples/tumor_immune/model.yaml) and its referenced CSV files. Both readers resolve input paths from the folder containing the YAML file. Changing a YAML model requires no recompilation. See the [supported model features](#model-support) before converting a model.

```sh
./project_gpu --validate examples/tumor_immune/model.yaml
./project_gpu examples/tumor_immune/model.yaml --snapshots on --run-dir output/configured
```

Validation parses the model, reads inputs and checks dimensions, feature support and numeric limits. It does not start a GPU. Available memory and peer capability are checked when execution begins. Use a different directory for each run. The CLI rejects a directory that already contains a snapshot manifest or run summary.

### YAML reference

See the [configuration reference](settings-reference.md) for common settings, runtime behavior, and links to the schema for exact field types.

### Configure a 2D domain

Set `domain.x`, `domain.y`, `domain.spacing` and `domain.thickness`. Omit `domain.z` for a planar layer of the specified thickness centered at zero. Only X and Y faces can fix field concentrations. Generated, imported, and scheduled cells start at `z = 0`, and motion and division stay in that plane. Cell radii and volume parameters retain their usual units.

### Use cell behavior rules

The rule evaluator can read extracellular concentrations, `pressure`, `damage`, and `dead`. Use `contact_live`, `contact_dead` and `contact: tumor` (under `signal`) as contact selectors. Pressure and contacts come from the most recent mechanics pass. A type-specific count includes both live and dead neighbors of that type.

Rules run during the phenotype update. A cycle-entry rule applies to the current live-cycle update. Attack rates are available to subsequent mechanics passes. The next phenotype update uses the stored transformation rates before evaluating rules for the cell's current type. The extended tumor–immune example ([Python](../examples/tumor_immune_extended/model.py) · [YAML](../examples/tumor_immune_extended/model.yaml)) uses these rules together.

To give individual cells of one type different attack strengths, durations or recognition values, use [per-cell inputs](settings-reference.md#individual-attack-and-recognition-settings). The [immune heterogeneity example](../examples/immune_heterogeneity/README.md) uses two cell types and six pairs to show how much damage each target retains.

### Configure run-and-tumble chemotaxis

Add `motility.temporal_chemotaxis` to a cell type or profile to enable per-cell adaptation and tumble-biased reorientation to a sensed substrate. The block requires the substrate name, positive `half_saturation` in field concentration units, positive `adaptation_time` in minutes, and nonnegative `tumble_response`; optional `initial_adaptation` defaults to `0.0`.

```yaml
cells:
  swimmer:
    motility:
      enabled: true
      speed: 12
      persistence_time: 1
      temporal_chemotaxis:
        enabled: true
        substrate: nutrient
        half_saturation: 1
        adaptation_time: 2
        tumble_response: 2
        initial_adaptation: 0.25
```

The model must use `min` time and `micron` distance units, declare the substrate, and avoid enabled gradient `chemotaxis`, enabled `advanced_chemotaxis`, and nonzero `migration_bias`. Validate with `./project_gpu --validate model.yaml`. See [Temporal chemotaxis](settings-reference.md#temporal-chemotaxis) for equations, lifecycle behavior and the intentional difference from legacy motility event timing.

Omit the block or set `enabled: false` to keep legacy motility unchanged; disabled temporal mode adds no state, random draws or snapshot columns. Adaptation is saved in checkpoints but is not a snapshot column. The default mechanics step of `0.1` min is much longer than a bacterial run or tumble; reduce `overall.dt_mechanics` when resolving those dynamics.

### Place cells on a lattice

Set `initial.lattice` to generate regular positions. Each vector has three entries in x, y, z order. The origin is the first cell center in µm. Positive spacings give center-to-center distances in µm. The x index advances first, then y, then z. For a planar domain, use one layer at z = 0.

```yaml
initial:
  lattice:
    counts: [20, 10, 1]
    origin_um: [-95, -45, 0]
    spacing_um: [10, 10, 1]
    cell_type: cancer_cell
    seed: 17
    custom_data:
      oncoprotein:
        gaussian:
          mean: 1
          sigma: 0.25
          floor: 0
```

A single `cell_type` fills the grid. To specify a mixture or a subset, replace it with `groups`, a sequence of records with `cell_type` and `count` fields. For example, one record can specify `cell_type: cancer_cell` and `count: 50`. The sum of the positive counts selects sites in traversal order. Set `nearest_center: true` to select by increasing physical distance from the grid midpoint, breaking ties by x, y, z. Then `shuffle: true` permutes the selected sites before assignment in group order.

Use `initial.cells` for irregular geometry or per-cell measurements and `initial.filename` for an external position CSV.

For initial tissue, each `custom_data` entry names a declared scalar and uses its units. Choose a Gaussian with positive sigma and an optional clipping floor, or a `uniform_integer` block with inclusive bounds such as `min: 0` and `max: 100`. Each cell gets its own draw unless `share_z: true` assigns one draw per x,y column. Sampling and shuffling require a lattice seed. Each lattice uses a separate random stream independent of the simulation seed. Repeatability assumes the same C++ standard library.

### Schedule cell insertion

To add a cell to the [collision experiment](../examples/cell_collision/model.yaml) after 60 minutes, add this top-level block to the original 120-minute model.

```yaml
insertions:
  - time: 60
    cells:
      - cell_type: migrating_cell
        position_um: [100, 0, 0]
```

For an external batch, use `positions` instead of `cells`.

```yaml
insertions:
  - time: 60
    positions: inputs/first-dose.csv
  - time: 120
    positions: inputs/second-dose.csv
```

Each file has an `x,y,z,type` header. Supply positions inside the domain and identifiers declared in `cells`. Inline batches can include shared `defaults` and per-cell measurements. Entries due at the same boundary execute in YAML order, and IDs follow row order within a batch.

A scheduled event can supply a `lattice` in place of `positions`. Scheduled lattice cells use their type defaults. Omit `custom_data` for these events. See the [glioblastoma model](../examples/glioblastoma/model.yaml) for a shuffled dose at the center of a slab.

The engine inserts a batch before transport, phenotype, and mechanics for that step. The initial snapshot precedes time-zero doses. A scheduled snapshot at the same boundary as a later dose also precedes insertion. Checkpoints record which batches already ran and verify the CSV inputs on restart.

The default capacity includes every configured batch and the usual division headroom. When setting `cell_capacity` in Python or `--capacity` on the CLI, leave room for the largest expected live population, including inserted cells and daughters. A batch that exceeds available capacity fails before any of its cells are inserted.

## Python interface

Define a model in Python, load an existing settings file, or read snapshots from a saved run. `Model.simulate()` calls the C++ engine in the Python process and returns when the simulation finishes. For time-series analysis, use the snapshots saved at the model's configured interval.

### Select a GPU backend

`Model.simulate()` checks the installed backends before creating the output directory. It tries CUDA first, then Intel XPU if CUDA is missing, cannot load or has no visible device. To require a particular backend, set `PHYSICELL_BACKEND=cuda` or `PHYSICELL_BACKEND=xpu` in the environment that runs Python. An explicit selection disables fallback. Once a simulation starts, errors propagate to the caller without retrying on another GPU.

Use `gpus=2` to request two connected devices of the selected backend for one run. You cannot combine NVIDIA and Intel devices in the same simulation. To exercise an installed wheel on hardware, run `.venv/bin/python -I tools/packaging/check_gpu_wheel.py` from the repository root. The script runs a five-cell model twice and checks both snapshots.

### Simulate a model

Load an existing model and edit its duration before running it. Relative input paths default to the YAML file's directory. For upstream XML, [convert the file to YAML](settings-reference.md#convert-an-xml-model) first.

```python
import physicell as pc

model = pc.Model.from_yaml("examples/tumor_immune/model.yaml")
model.duration = 2
result = model.simulate(output_dir="output/python-demo", snapshots=True)
print(result.simulation_time, result.time_units, result.cell_count)
final = result.final_snapshot
```

### Edit model inputs in Python

Use the [settings reference](settings-reference.md) for YAML keys. The editable `model.settings` mapping and the generated object returned by `model.to_object()` share one model. Imported YAML scalar text stays available through the mapping. Generated attributes use native numbers and booleans. FlatBuffers decodes packed strings as bytes, which the mapping reads as text.

Edit a targeted rule selector through its existing key, for example `model.settings["rules"][0]["signal"]["contact"] = "immune"`. To change the selector kind, assign a new selector to the rule's `signal` or `behavior` field.

```python
import physicell as pc

model = pc.Model.from_yaml("examples/metabolism/model.yaml")
model.settings["cells"]["hct116"]["metabolism"]["uptake"]["glucose"]["max_rate"] = 6.0
assert model.to_object().cells[0].traits.metabolism.uptake[0].maxRate == 6.0
model.validate()
```

The example sets a maximum uptake of 6 fmol/cell/min with half-saturation at 0.092 mM. See the [metabolism example](../examples/metabolism/README.md) for the corresponding output columns.

YAML scalars in `model.settings` can retain their original spelling as strings, including `"false"` and `"0"`. For arithmetic and boolean tests, read the typed attributes on `model.to_object()`. Both views edit the same records.

Use `pc.Model(...)` to build a model and `model.settings` to edit it as a mapping. Constructor keywords and the mapping view use snake_case. Use generated classes for structured Python inputs and dictionaries for named collections. Direct attributes on the underlying generated storage, such as `maxRate`, use FlatBuffers spelling. Use `copy.deepcopy(model)` for independent variants. Assigning a nested object replaces its authored block. Omitting metabolism permits parent inheritance. Assigning `pc.Metabolism(uptake=[])` explicitly replaces it with no uptake.

For a positions file, set `model.settings["initial"] = pc.InitialPopulation(filename="cells.csv")`. For inline positions provide `cells` and optional `defaults`. A model constructed in Python uses the current directory for relative inputs unless you pass `input_root`.

`model.validate()` checks schema structure, scalar types, required fields and enumerated choices. It accepts partial models and works with the base package. With a matching backend installed, `model.validate_native()` runs the C++ preparation checks with default run options, including input files, inheritance and cross-references. No visible GPU is required for that check. Simulation performs native preparation with the requested options. You can also export YAML and run `./project_gpu --validate model.yaml`.

Use a new output directory for each simulation. The directory contains `model.bin` with the exact FlatBuffer returned by `model.to_bytes()` and passed to the engine and `run.json` with the run summary. The engine writes diagnostics to the Python process's console. The saved buffer records absolute paths for the engine's input CSV and field files. Keep those inputs available when resuming from a checkpoint. Binary runs fingerprint PCM2 bytes and external inputs. YAML runs fingerprint the YAML and its external inputs.

To inspect a saved run, use `pc.Model.from_bytes(path.read_bytes())` with `path` pointing to `model.bin`. Use `model.to_yaml()` to export YAML for the CLI.

For a native YAML model with cycle gates, hypoxia memory, lineage, fiber guidance and perfused vessels, see the [coupled tumor biology example](../examples/tumor_biology/README.md).

## Launch settings

Choose the model settings and select compute resources at launch. CLI arguments and Python keywords override YAML only where both are available. An em dash means there is no separate control on that interface. Diagnostic variables affect the process environment. The native engine reads the Python process environment.

| Setting | YAML | CLI | Python `Model.simulate()` | Default | Environment |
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
| Model | File contents | Positional path | `Model` instance | CLI uses `examples/tumor_immune/model.yaml` | — |
| Validate only | — | `--validate` | — | Off | — |
| Phase timings | — | — | — | Off | `PHYSICELL_REPORT_PHASE_TIMES` |
| Final state scan | — | — | — | Off | `PHYSICELL_REPORT_STATE` |
| Field traffic | — | — | — | Off | `BIOFVM_REPORT_TRANSFERS` |

Every selected GPU pair must support peer memory access and native peer atomics. Allow room for daughters in the total slot limit. `model.simulate(output_dir=directory, gpus=2, cell_capacity=1024)` reserves 1,024 slots across both GPUs. Reserving addresses does not guarantee enough VRAM to fill every slot.

Single-GPU FP32 [spatial movement](engine-architecture.md#spatial-forces-and-movement) can use 12 extra bytes per reserved slot. A fused movement warning means the run will use less memory and may take longer. The selection is automatic.

The [storage policy](engine-architecture.md#how-storage-is-chosen) determines which columns can move into pinned RAM. The volume tail cannot exceed the slot limit. Unoccupied host slots still count towards the host memory budget. Set the [diagnostic variables](engine-architecture.md#diagnostics) to `1` when needed. Unset them to turn diagnostics off. A value of `0` still enables the check.

If the native engine rejects the model or launch options, `model.simulate()` raises the corresponding Python error. Once a run directory has been created, it retains the serialized model and any snapshots already written.

## Checkpoint and restart

Checkpoints let a new process continue a run. Use snapshots for analysis. The following commands save a checkpoint at 0.3 simulated minutes and replay the rest of the bundled model in a new directory.

```sh
./project_gpu examples/tumor_immune/model.yaml --snapshots on --run-dir output/first \
    --checkpoint output/first/latest.pc --checkpoint-interval 0.3
./project_gpu examples/tumor_immune/model.yaml --snapshots on --run-dir output/resumed \
    --resume output/first/latest.pc
```

Use a separate checkpoint filename such as `latest.pc`. The CLI rejects a checkpoint path reserved for snapshots or the run summary.

In Python, pass `checkpoint_interval=0.3` to `model.simulate()`. The result's `checkpoint_path` is `None` until the first completed save. If the job stopped early, look for `latest.pc` in the first output directory.

```python
import physicell as pc

model = pc.Model.from_yaml("examples/tumor_immune/model.yaml")
first = model.simulate(output_dir="output/python-first", snapshots=True, checkpoint_interval=0.3)
resumed = model.simulate(output_dir="output/python-resumed", snapshots=True, resume_from=first.checkpoint_path)
```

- Keep the same executable, model and input files, capacity, host volume placement and snapshot settings. Load only checkpoints you trust.
- The interval uses model time units, independent of snapshot cadence. Each checkpoint waits for any pending snapshot and synchronously replaces the previous checkpoint after writing the new file. Choose storage that survives the job.
- The resumed run writes only subsequent frames and the final snapshot when saves are enabled. Supply a checkpoint interval again to continue periodic saves. On the CLI, also supply the new checkpoint path.
- When temporal chemotaxis is enabled, the checkpoint includes each cell's adaptation value and restore uses it without re-seeding or consuming random draws. A disabled run writes no adaptation segment.

## Read saved cells and fields

Continue with the tumor–immune `result` from [Simulate a model](#simulate-a-model).

```python
snapshot = result.final_snapshot
if snapshot is not None:
    positions = snapshot.cell_column("position")
    cytokine = snapshot.substrate("cytokine")
    print(positions.shape, cytokine.shape)
```

`result.snapshots` lists the initial, numbered, and final manifest paths in run order. Use `Snapshot(path)` to open any saved JSON manifest, including one from a previous run.

```python
import physicell as pc

snapshot = pc.Snapshot("output/python-demo/final.json")
cells = snapshot.cells()
fields = snapshot.fields()
print(snapshot.metadata["cells"]["columns"])
```

`cells()` returns one row per cell. `cell_column(name)` uses the manifest's column offsets and returns a one-dimensional array for scalars or a two-dimensional array for vectors. `fields()` returns one row per voxel with XYZ, voxel volume, and substrate concentrations. `substrate(name)` selects a concentration in voxel order.

Use `snapshot.iter_cell_blocks((("position", 3), ("radius", 1)), block_rows=8192)` to read selected columns in bounded row blocks. Each result contains a row slice and a read-only numeric array. Use `snapshot.mesh` and `snapshot.substrates` for mesh geometry and substrate descriptions. Use `cell_column("ID")` to read exact identifiers.

Use the individual column and substrate methods for large runs. Opening a manifest only reads metadata. Dense data is memory-mapped, and requesting a shared cell column allocates just the requested result plus decoding work space. Materializing the full cell matrix costs four or eight bytes per value, plus temporary storage. Keep the manifest and its companions in the same directory. Copy a slice to make it writable.

### Inspect a snapshot in 3D

Install [PyVista](https://docs.pyvista.org/) in the [same virtual environment](#install) as the snapshot reader.

```sh
.venv/bin/python -m pip install -e '.[viz]'
.venv/bin/python -c 'import pyvista as pv; pv.read("examples/glioblastoma/results/pbt025-day21.vtp").plot(scalars="cell_type")'
```

The [glioblastoma example](../examples/glioblastoma/README.md#inspect-the-tissue-in-3d) describes the bundled frame.

To inspect your own output, load the saved tumor–immune frame and export the cells and cytokine field for use in other viewers.

```python
import pyvista as pv
import physicell as pc
from physicell.visualization import cell_cloud, field_grid

frame = pc.Snapshot("output/python-demo/final.json")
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

The [SVG renderer](../tools/visualization/render_svg.py) draws the cells that intersect a horizontal plane. The radius of each circle depends on the cell radius and its distance from the plane. Add `--substrate` to color the nearest voxel layer.

```sh
.venv/bin/python tools/visualization/render_svg.py output/python-demo/final.json --z 0 --substrate cytokine -o output/python-demo/center.svg
```

### Contacts and stable IDs

Use `snapshot.cell_column("ID")` for exact, read-only `uint64` IDs. The optional `snapshot.cell_column("attack_target")` uses the largest `uint64` value for no target. Matrix entries above the consecutive integer range of FP32 (2²⁴) or FP64 (2⁵³) contain NaN. The `cells.exact_ids` files preserve those identifiers. Do not cast the matrix column back to integers.

A graph uses rows in this snapshot. Rows can change after cell removal. Track cells across snapshots by the `ID` column. For example, to recover the stable IDs of the neighbors for the first row in a nonempty snapshot, use

```python
ids = snapshot.cell_column("ID")
offsets, targets = snapshot.graph("neighbors")
if len(ids):
    print(ids[0], ids[targets[offsets[0]:offsets[1]]])
```

The same method accepts `"attached"` and `"springs"`. It returns read-only arrays in compressed sparse row (CSR) format. The slice between successive offsets preserves the recorded traversal order. An empty graph needs no edge file.

### Measure matched-ID drift speed

The [drift-speed tool](../tools/analysis/README.md#matched-id-drift-speed-drift_speedpy)
compares exact stable IDs across snapshot frames and reports the unweighted
cohort mean endpoint displacement divided by elapsed time. It uses direct 3D
Cartesian endpoints, ignores the saved `velocity` column, and reports speeds in
the snapshot's native `space_units/time_units` with an optional `um/min`
conversion for recognized unit aliases. Matching requires the same ID in both
frames, live cells, matching cell type when `--cell-type` is used, and finite
positions. No matched cells produce `null` drift with an `undefined` reason,
not zero; duplicate IDs and incompatible units or mesh metadata are rejected,
and duplicate-time frames are skipped after sorting.

```sh
.venv/bin/python tools/analysis/drift_speed.py output/python-demo/
.venv/bin/python tools/analysis/drift_speed.py output/python-demo/ --cell-type Tumor -o drift.json
```

From a source checkout without an installed package, set
`PYTHONPATH=src/python` as described in [Install from a checkout](#install-from-a-checkout).
The [tool README](../tools/analysis/README.md#output) lists every JSON field,
error and edge case, and limitation. [Validation](validation.md#drift-speed-analysis-tool)
describes the synthetic checks run by `make check-analysis`.

Compare `drift_speed` (magnitude of mean endpoint displacement per time) with
`mean_path_speed` (mean per-cell path length per time) and `coherence_ratio`
(their ratio). A high path speed with low coherence indicates varied or
returning motion, because endpoint-only measurement cannot distinguish
straight paths from out-and-back motion. This is a population statistic with no
uncertainty estimate.

### File layouts

The JSON manifest describes how to reconstruct the logical matrices. The Python reader supports versions 1 through 4. Compact snapshots use version 4 and write one elapsed phase time column. The legacy layout retains both columns for compatibility.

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

## Build and choose a precision

Install Make, CMake, Git, a C++20 compiler, libyaml development headers and pkg-config. The default Linux build also requires the CUDA toolkit and NVIDIA driver. For Intel hardware, follow [Intel GPUs with SYCL](#intel-gpus-with-sycl).

The first build fetches [Kokkos 5.3.1](https://github.com/kokkos/kokkos/releases/tag/5.3.1) into `build/kokkos-src` and builds it once per backend. CLI and native Python builds use the same dependency. To build offline, set `KOKKOS_SRC` to a local source checkout or `KOKKOS_PREFIX` to an existing installation with matching execution space, position-independent static libraries in `lib/` and headers in `include/`. The analysis-only Python package and `make check` need no Kokkos installation. On ARC, run `make build/kokkos-src/CMakeLists.txt` on a login node before submitting jobs. Both Slurm scripts use that source tree when present.

Build and run the bundled model from the repository root.

```sh
make -j8
./project_gpu --validate examples/tumor_immune/model.yaml
./project_gpu examples/tumor_immune/model.yaml --run-dir output/demo --snapshots on
```

Open `output/demo/run.json` for the run summary. Choose a different output directory for each run or checkpoint resume. The CLI rejects directories that already contain a snapshot manifest or run summary. A run reserves its directory while writing. If a process is killed and leaves a reservation behind, choose a fresh directory for the next run. The [Python reader](#python-interface) and host tests also work on macOS.

| Build command | Intended use |
| --- | --- |
| `make -j8` | FP32 simulation and output, 32-bit slot indexes |
| `make -j8 PRECISION=fp64` | Same model with double precision for comparison |
| `make -j8 SLOT_BITS=64` | Larger resident index range, with extra index storage |
| `make -j8 PRECISION=fp64 SLOT_BITS=64` | Reference calculation with wide slots |

Each command installs the selected binary as `./project_gpu`. The variants remain in `build/fp32/`, `build/fp64/`, `build/fp32-wide/` and `build/fp64-wide/`. For an explicit CUDA target, set `KOKKOS_ARCH=AMPERE80 NVCC_FLAGS="-O3 -std=c++20 -arch=sm_80"` for an A100 or use `AMPERE86` and `sm_86` for an A40. Make rebuilds the selected variant when its compiler command or flags change.

[FP32 positions](engine-architecture.md#numerics-and-precision) are stored relative to the center of the domain in steps of 0.00001 µm. Check a reference run when very small steps, steep responses or long durations matter. FP32 output rounds absolute positions to floating point, so consecutive saved positions can look identical even when the internal coordinates moved.

To build the CUDA backend for Python, install Python development headers and run this command in a virtual environment from the repository root.

```sh
PHYSICELL_BACKEND=cuda python -m pip install . ./src/python/native
```

## Intel GPUs with SYCL

The experimental Linux backend targets Intel GPUs through Level Zero. Install the Intel GPU driver and Level Zero runtime, Intel oneAPI DPC++/C++ compiler, oneDPL, Make, CMake, Git, a C++20 host compiler, Python 3, libyaml development headers and pkg-config. The compiler and library packages in Intel's APT repository are `intel-oneapi-compiler-dpcpp-cpp` and `intel-oneapi-libdpstd-devel`.

Run these commands from the repository root. Check that `sycl-ls` lists your Intel GPU under `level_zero:gpu`. On machines with multiple Intel GPUs, use `ONEAPI_DEVICE_SELECTOR` to select the desired device, for example `level_zero:0` for the first Level Zero device.

```sh
source /opt/intel/oneapi/setvars.sh
sycl-ls
make -j4 BACKEND=sycl
./project_gpu examples/tumor_immune/model.yaml --run-dir output/intel-demo --snapshots on
```

The simulator prints the selected SYCL device name at startup. The default requires a Level Zero GPU with FP64, 64-bit atomics, and device and host USM. The FP32 build also uses double precision for some calculations. The first run compiles device code for the selected GPU. Set `SYCL_CACHE_PERSISTENT=1` to reuse compiled kernels across runs.

To build the Python binding in a virtual environment, use the same oneAPI environment and install Python development headers. Keep the oneAPI runtime available when importing the extension.

```sh
PHYSICELL_BACKEND=xpu python -m pip install . ./src/python/native
```

Use `Model.simulate()` as in the [Python interface](#python-interface). The Python package calls this backend XPU. The Makefile calls its programming model SYCL. Rebuild with `BACKEND=sycl` when switching the CLI back from CUDA. The SYCL build uses its own directory under `build/sycl/`.

Use `make -j4 BACKEND=sycl check-gpu` for the [hardware tests](validation.md). On systems with multiple peer-connected GPUs, use `make BACKEND=sycl check-multi-gpu PEERS=2`. Multiple devices require peer access, peer atomics and virtual memory support. Set `PHYSICELL_SYCL_DEVICE=cpu` only for explicit CPU testing with the oneAPI CPU runtime.
