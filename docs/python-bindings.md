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

The `snapshots` argument overrides the model's save switch when you pass `True` or `False`. Omit it to honor the YAML. Save cadence comes from `save.full_data.interval`. Use `snapshots=False` for runs where you only need the summary and log.

The native writer defaults to compact snapshots. Pass `snapshot_format="legacy"` if your analysis reads the original MAT matrices directly. The CLI equivalent is `--snapshot-format legacy`.

Use `run(model, output_dir=directory, gpus=2)` for one simulation on two peer-connected GPUs in the same host. The optional `gpus` argument selects the number of visible devices. The default is one unless `PHYSICELL_GPU_COUNT` is set. See [NVLink setup and benchmarks](benchmarks/nvlink/README.md).

`cell_capacity` sets the total number of CUDA slots across the selected GPUs. Include room for daughters when division is enabled. For example, `run(model, output_dir=directory, cell_capacity=256)` reserves 256 slots. Omit it to use the executable's usual capacity selection.

On supported single-GPU growth models, the simulator backs some of those slots with GPU memory as births occur. It retains those pages after removals. Leave both of the following options at their defaults for the first run. Check [memory and timing measurements](benchmarks/nvlink/README.md#system-ram-and-growth) before moving state.

- `host_columns=True` maps eligible orientation, pressure, contact ID and contact count arrays into pinned system RAM. A single mutable death-rate column is also eligible. For the growing spheroid with full snapshots this reserves 48 bytes per slot. The CLI equivalent is `--host-columns on`.
- `host_volume_slots=500_000` reserves 16 MB of pinned RAM for four FP64 volume components in the last half-million slots. With `cell_capacity=2_000_000`, the first 1.5 million slots use GPU storage. A positive count overrides sharing of immutable volumes and cannot exceed capacity. An active tail may require additional device staging. See [placement and transfer costs](engine-architecture.md#capacity-and-mechanics-settings).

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

The engine captures a consistent state before the next update. Large compact cell matrices with shared profiles stream through two bounded host buffers. Fields, graph data, profile mappings and full-record fallbacks still use host memory proportional to the captured data. Initial per-cell overrides are written inline. The simulator waits for any pending background write before the next capture and before publishing `run.json`. A finished process has closed its files. The [benchmark harness](../examples/spheroid/benchmark.py) also measures a separate filesystem sync.

`PHYSICELL_REPORT_PHASE_TIMES=1` reports startup, time to the last simulation step, capture, writer waits and final drain. Several phases overlap. The [timing report](benchmarks/spheroid/README.md) explains which intervals can be compared.
