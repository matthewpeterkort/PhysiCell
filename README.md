# PhysiCell CUDA

[![CI](https://github.com/matthewpeterkort/PhysiCell/actions/workflows/ci.yml/badge.svg)](https://github.com/matthewpeterkort/PhysiCell/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-BSD--3--Clause-blue)](LICENSE)
[![Release](https://img.shields.io/github/v/release/matthewpeterkort/PhysiCell)](https://github.com/matthewpeterkort/PhysiCell/releases)

PhysiCell CUDA is a GPU-resident implementation of PhysiCell-style tissue modeling with configurable cell behavior and single-run multi-GPU support.

## Install Python bindings

From the repository root, create a virtual environment with Python 3.10 or newer.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e .
```

Use the [Python interface](docs/user-guide.md#python-interface) to analyze saved snapshots. See the [user guide](docs/user-guide.md#build-and-choose-a-precision) to run simulations on Linux.

[Run on ARC](docs/arc.md) · [Architecture](docs/engine-architecture.md) · [Validation](docs/validation.md) · [Contributing](docs/CONTRIBUTING.md) · [Changelog](docs/CHANGELOG.md)
