# PhysiCell GPU

[![CI](https://github.com/matthewpeterkort/PhysiCell/actions/workflows/ci.yml/badge.svg)](https://github.com/matthewpeterkort/PhysiCell/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-BSD--3--Clause-blue)](LICENSE)
[![Release](https://img.shields.io/github/v/release/matthewpeterkort/PhysiCell)](https://github.com/matthewpeterkort/PhysiCell/releases)

PhysiCell GPU is an agent-based tissue simulator built on [Kokkos](https://kokkos.org/projects/kokkos-core/). Use Python or YAML to specify how cells grow, divide, move and interact. The engine keeps cell state and chemical concentration fields on the GPU between timesteps and can distribute a single simulation across [multiple GPUs on one Linux host](docs/user-guide.md#choose-gpus-and-reserve-space).

This project implements a [subset of PhysiCell 1.14.2](docs/user-guide.md#model-support). The [settings reference](docs/settings-reference.md) covers supported behaviors, model inputs and legacy XML conversion.

## Run a simulation on Linux

The command-line simulator and `Model.simulate()` in Python use the same C++ engine. Kokkos lets both GPU backends share the [cell mechanics](src/core/simulation/mechanics/population/mechanics.h), [phenotype](src/core/simulation/population/phenotype/phenotype.h) and [diffusion](src/core/simulation/field/device/diffusion/advance.cpp) kernels. Choose a backend when building from source or [install the matching wheels](docs/user-guide.md#install) from CI.

Before building from source, [install the pinned Protobuf libraries](src/proto/README.md#build-the-native-dependencies) and export `PROTOBUF_PREFIX`.

| Linux target | Build the simulator | Build and install Python from source |
| --- | --- | --- |
| [NVIDIA CUDA](docs/user-guide.md#build-and-choose-a-precision) (default) | `make -j4` | `PHYSICELL_BACKEND=cuda python -m pip install . ./src/python/native` |
| [Intel SYCL](docs/user-guide.md#intel-gpus-with-sycl) (experimental) | `make -j4 BACKEND=sycl` | `PHYSICELL_BACKEND=xpu python -m pip install . ./src/python/native` |

The first native build fetches [Kokkos 5.3.1](https://github.com/kokkos/kokkos/releases/tag/5.3.1). After building the simulator, run the bundled model from the repository root.

```sh
./project_gpu --validate examples/tumor_immune/model.yaml
./project_gpu examples/tumor_immune/model.yaml --run-dir output/demo --snapshots on
```

The [Python tutorial](docs/user-guide.md#simulate-a-model) works with either backend. The Python extras are `physicell[cuda]` for NVIDIA and `physicell[xpu]` for Intel. If both are installed, `Model.simulate()` prefers a visible CUDA device and falls back to Intel XPU. Set `PHYSICELL_BACKEND=xpu` to select Intel explicitly.

## Explore a model without a GPU

To configure models and analyze snapshots, install the Python package from the repository root with Python 3.10 or newer.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e .
```

Try the [Python interface](docs/user-guide.md#python-interface) or open the bundled day-21 glioblastoma snapshot in the [local 3D viewer](examples/glioblastoma/README.md#inspect-the-tissue-in-3d).

## Validation and citation

The [engine architecture](docs/engine-architecture.md#how-physicell-uses-kokkos) shows how PhysiCell uses Kokkos for parallel execution and device memory. The [validation guide](docs/validation.md) describes the numerical checks and hardware tests. The recorded [performance measurements](docs/performance-comparison.md) predate the Kokkos migration.

For research use, see the [software citation and original PhysiCell paper](CITATION.cff) and the [Kokkos citation guide](https://kokkos.org/citing-kokkos/).

[Run on ARC](docs/arc.md) · [Contributing](docs/CONTRIBUTING.md) · [Changelog](docs/CHANGELOG.md)
