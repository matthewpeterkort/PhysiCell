# PhysiCell GPU

[![CI](https://github.com/matthewpeterkort/PhysiCell/actions/workflows/ci.yml/badge.svg)](https://github.com/matthewpeterkort/PhysiCell/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-BSD--3--Clause-blue)](LICENSE)

PhysiCell GPU simulates how individual cells move, divide and interact with each other and their environment. Describe an experiment in YAML, run it from Python and read the results as NumPy arrays. The prebuilt backend wheels include the GPU-accelerated C++ engine, so you can run experiments without a compiler.

## Install the Python wheels

For simulations, use CPython 3.10 or newer on Linux x86-64 with glibc 2.39 or newer. Sign in to GitHub, open a successful [Python wheels run on main](https://github.com/matthewpeterkort/PhysiCell/actions/workflows/wheels.yml?query=branch%3Amain) and download **physicell** plus one backend from the same run.

| GPU | Backend artifact | System requirements |
| --- | --- | --- |
| NVIDIA | `physicell-cuda-linux-x86_64` | Driver compatible with CUDA 13.0.2 |
| Intel (experimental) | `physicell-xpu-linux-x86_64` | Intel GPU driver and Level Zero |

The [workflow](.github/workflows/wheels.yml) uploads GitHub Actions artifacts and does not publish to PyPI. Extract the `.whl` files into an empty `wheels/` directory in your working folder. For model editing and analysis without a GPU, use just the base wheel.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install wheels/*.whl
```

## Run a two-cell experiment

The [examples directory](examples) includes standalone, single-file experiments. Save the raw [cell collision YAML](examples/cell_collision/model.yaml) as `collision.yaml` in your working folder. It contains both starting positions, the movement rules and the save interval. From a repository checkout, you can copy it with `cp examples/cell_collision/model.yaml collision.yaml`.

Save this as `run.py` next to the YAML file.

```python
import sys
from physicell import Model

model = Model.from_yaml("collision.yaml")
model.validate()
result = model.simulate(output_dir=sys.argv[1], snapshots=True)
print(result.simulation_time, result.time_units, result.cell_count, "cells")
```

```sh
.venv/bin/python run.py output/baseline
```

The two cells start 16 µm apart. The model saves their positions every four simulated minutes. With just the base wheel, you can check the structure of the file before moving it to a GPU machine.

```sh
.venv/bin/python -c 'from physicell import Model; Model.from_yaml("collision.yaml").validate()'
```

## Change the duration and compare positions

In `collision.yaml`, change `max_time: 120` under `overall` to `max_time: 60`. Keep the seed and save interval unchanged. Give each run a fresh output directory.

```sh
.venv/bin/python run.py output/short
```

Read the final XYZ coordinates in micrometers from both runs. You can do this later on a computer without a GPU. Copy the whole run directory so the JSON manifest stays with its binary data.

```sh
.venv/bin/python - <<'PY'
from physicell import Snapshot

for run in ("baseline", "short"):
    frame = Snapshot(f"output/{run}/final.json")
    print(run, frame.simulation_time, frame.time_units)
    print(frame.cell_column("position"))
PY
```

Check the recorded time because the engine can start a step at the requested time limit. Each position row represents one cell. For models where cells divide or disappear, use `frame.cell_column("ID")` to follow cells across frames. See [reading cells and fields](docs/user-guide.md#read-saved-cells-and-fields) for time series, substrate concentrations and large snapshots.

## Further reading

- [User guide](docs/user-guide.md) · [YAML settings](docs/settings-reference.md) · [Run on OHSU ARC](docs/arc.md)
- [Supported subset of PhysiCell 1.14.2](docs/user-guide.md#model-support) · [Validation](docs/validation.md) · [Historical performance measurements](docs/performance-comparison.md)
- [Source builds](docs/user-guide.md#build-and-choose-a-precision) · [Engine architecture](docs/engine-architecture.md) · [Contributing](docs/CONTRIBUTING.md) · [Changelog](docs/CHANGELOG.md)

For research use, see the [software citation and original PhysiCell paper](CITATION.cff) and the [Kokkos citation guide](https://kokkos.org/citing-kokkos/).
