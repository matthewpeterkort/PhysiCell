# PhysiCell GPU

[![CI](https://github.com/matthewpeterkort/PhysiCell/actions/workflows/ci.yml/badge.svg)](https://github.com/matthewpeterkort/PhysiCell/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-BSD--3--Clause-blue)](LICENSE)
[![Release](https://img.shields.io/github/v/release/matthewpeterkort/PhysiCell)](https://github.com/matthewpeterkort/PhysiCell/releases)

PhysiCell runs tissue simulations on Linux with NVIDIA CUDA or the experimental [Intel SYCL backend](docs/user-guide.md#intel-gpus-with-sycl). Both builds use the same Kokkos kernels, model settings and Python interface.

## Install the Python interface

From the repository root, create a virtual environment with Python 3.10 or newer.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e .
```

Use the [Python interface](docs/user-guide.md#python-interface) to configure models and analyze saved snapshots. For simulation, install the Linux CUDA wheel or [build the Intel extension](docs/user-guide.md#intel-gpus-with-sycl). For a first look, open the bundled day-21 glioblastoma snapshot in the [local 3D viewer](examples/glioblastoma/README.md#inspect-the-tissue-in-3d). The viewer runs without CUDA. For the standalone simulator, follow the [Linux build guide](docs/user-guide.md#build-and-choose-a-precision). The [PhysiCell settings reference](docs/settings-reference.md) lists YAML mappings, supported settings and compatibility gaps.

[Run on ARC](docs/arc.md) · [Performance comparison](docs/performance-comparison.md) · [Architecture](docs/engine-architecture.md) · [Validation](docs/validation.md) · [Contributing](docs/CONTRIBUTING.md) · [Changelog](docs/CHANGELOG.md)
