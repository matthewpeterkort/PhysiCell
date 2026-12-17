# PhysiCell CUDA

[![CI](https://github.com/matthewpeterkort/PhysiCell/actions/workflows/ci.yml/badge.svg)](https://github.com/matthewpeterkort/PhysiCell/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-BSD--3--Clause-blue)](LICENSE)
[![Release](https://img.shields.io/github/v/release/matthewpeterkort/PhysiCell)](https://github.com/matthewpeterkort/PhysiCell/releases)

PhysiCell CUDA is a GPU-resident implementation of PhysiCell-style tissue modeling with configurable cell behavior and single-run multi-GPU support.

## Install the Python interface

From the repository root, create a virtual environment with Python 3.10 or newer.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e .
```

Use the [Python interface](docs/user-guide.md#python-interface) to configure models and analyze saved snapshots. Install the Linux CUDA wheel to simulate models directly from Python. For a first look, open the bundled day-21 glioblastoma snapshot in the [local 3D viewer](examples/glioblastoma/README.md#inspect-the-tissue-in-3d). The viewer runs without CUDA. For the standalone simulator, follow the [Linux build guide](docs/user-guide.md#build-and-choose-a-precision). The [PhysiCell settings reference](docs/settings-reference.md) lists YAML mappings, supported settings and compatibility gaps.

[Run on ARC](docs/arc.md) · [Performance comparison](docs/performance-comparison.md) · [Architecture](docs/engine-architecture.md) · [Validation](docs/validation.md) · [Contributing](docs/CONTRIBUTING.md) · [Changelog](docs/CHANGELOG.md)
