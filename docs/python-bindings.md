# Run and analyze PhysiCell from Python

Use the `physicell` package to launch a YAML model and read its saved snapshots. Each call to `run()` launches its own `project_gpu` process, so a notebook can run several models without sharing engine state. The API runs each model to completion. For time-series analysis, use the snapshots the run produces at its configured cadence.

## Install

Use Python 3.10 or newer. From the repository root, install the package into your notebook's Python environment.

```sh
pip install -e .
```

The install includes NumPy. Editable mode picks up Python changes from the checkout.

To run simulations, [build `project_gpu`](../README.md#build-and-run) on a Linux CUDA machine. Install the Python package on any machine where you want to analyze existing snapshots.

## Run a model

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

### Run settings

Choose the model in YAML and select resources at launch. CLI arguments and Python keywords override YAML only where both are available. An em dash means there is no separate control on that interface.

| Setting | YAML | CLI | Python `run()` | Default |
|---|---|---|---|---|
| Output directory | `save.folder` | `--run-dir PATH` | `output_dir` | Python requires a new directory |
| Write snapshots | `save.full_data.enable` | `--snapshots on\|off` | `snapshots` | Model setting |
| Save interval | `save.full_data.interval` | — | — | Model setting |
| Cell file format | — | `--snapshot-format compact\|legacy` | `snapshot_format` | `compact` |
| Number of GPUs | — | `--gpus N` | `gpus` | 1 |
| Total cell slots | — | `--capacity N` | `cell_capacity` | At least 64, plus growth headroom when division is possible |
| Pin eligible columns | — | `--host-columns on\|off` | `host_columns` | Off |
| Volume slots in host memory | — | `--host-volume-slots N` | `host_volume_slots` | 0 |
| Mechanics bin width in µm | `options.gpu_mechanics_bin_width` | — | — | 10, also accepts 15 or 30 |
| Spring adjacency budget | `options.gpu_spring_degree` | — | — | Model requirement |
| Mechanics layout | `options.gpu_mechanics_work` | — | — | `spatial` |

Every selected GPU pair must support peer memory access and native peer atomics. Allow room for daughters in the total slot limit. `run(model, output_dir=directory, gpus=2, cell_capacity=1024)` reserves 1,024 slots across both GPUs. Reserving addresses does not guarantee enough VRAM to fill every slot.

The [storage policy](engine-architecture.md#how-storage-is-chosen) determines which columns can move into pinned RAM. The volume tail cannot exceed the slot limit. Unoccupied host slots still count towards the host memory budget. Environment variables control [diagnostics](engine-architecture.md#diagnostics).

If the simulator exits with an error, `SimulationError` gives you its `returncode` and `log_path`. An optional `timeout` in seconds raises `subprocess.TimeoutExpired` and leaves the log and any output already written in place.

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

Use the individual column and substrate methods for large runs. Opening a manifest only reads metadata. Dense data is memory-mapped, and requesting a shared cell column allocates just the requested result plus decoding work space. Calling `cells()` on a million cells with 86 FP64 columns materializes 688 MB. Keep the manifest and its companions in the same directory. Copy a slice to make it writable.

### Contacts and stable IDs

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
|---|---|---|---|
| 1, selected with `legacy` | Full MAT v4 | Full MAT v4 with XYZ and volume | Text adjacency by stable ID |
| 2, previous compact writer | MAT v4 and optional type defaults with overrides | Voxel-major FP64 | Text adjacency by stable ID |
| 3, default | MAT v4 and shared type values or profiles | Uniform values or substrate-major FP64 | CSR over snapshot rows |

Version 3 uses little-endian binary payloads. The field file contains one FP64 value per substrate for a uniform initial field, or one contiguous plane per substrate with x varying fastest. The mesh axes and voxel volume are in the manifest. `fields()` reconstructs the full matrix, while `substrate(name)` returns a read-only view.

For shared cell values, the manifest lists the logical column indices stored outside the MAT matrix. The remaining columns stay in logical order. A `profiles` file holds a row-major FP64 table followed by one unsigned 32-bit table index per cell. For `type_defaults`, the table follows manifest type order. Each subsequent batch starts with a 32-bit override count, followed by that many 32-bit offsets and FP64 values. A count of `0xffffffff` marks a dense batch. The reader checks the table sizes, indices and offsets.

Each nonempty `csr-slots-u32-le` file contains `cell_count + 1` unsigned 32-bit offsets followed by unsigned 32-bit target rows. A null filename denotes an empty graph. `make check-analysis` exercises the three reader versions and malformed inputs without a GPU.

### Timing and memory

The engine captures a consistent state before the next update. Large compact cell matrices with shared profiles stream through two bounded host buffers. Fields, graph data, profile mappings and full-record fallbacks still use host memory proportional to the captured data. Initial per-cell overrides are written inline. The simulator waits for any pending background write before the next capture and before publishing `run.json`. A finished process has closed its files.

See [runtime diagnostics](engine-architecture.md#diagnostics) for phase timings and the cost of final state checks.
