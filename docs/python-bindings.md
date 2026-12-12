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
    "config/PhysiCell_settings.yaml",
    output_dir="output/python-demo",
    snapshots=True,
)
print(result.simulation_time, result.time_units, result.cell_count)
print(result.log_path)
```

By default, `run()` looks for `project_gpu` in the simulator's working directory and then on `PATH`. You can pass an explicit `executable` path. Set `cwd` to the directory from which the simulator should resolve model inputs such as CSV files. Paths passed as arguments to `run()` resolve from Python's working directory.

The output directory contains `run.json` with the final time, cell count, and simulation loop wall time. The timer starts after initialization and includes scheduled and final snapshots. Standard output and errors go to `run.log`.

The `snapshots` argument overrides the model's save switch when you pass `True` or `False`. Omit it to honor the YAML. Save cadence comes from `save.full_data.interval`. Use `snapshots=False` for runs where you only need the summary and log.

`cell_capacity` sets the number of CUDA slots for one run. Include room for daughters when division is enabled. For example, `run(model, output_dir=directory, cell_capacity=256)` reserves 256 slots. Omit it to use the executable's usual capacity selection.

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

The readers memory-map the schema-1 snapshot's MAT v4 files as read-only NumPy arrays. Opening a snapshot reads the JSON metadata. Mapping a matrix leaves its payload on disk and reads pages as you access them. Copy a slice if you need a writable array. Keep the JSON manifest and its companion files together when you move a run.
