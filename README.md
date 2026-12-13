# PhysiCell CUDA

[![CI](https://github.com/matthewpeterkort/PhysiCell/actions/workflows/ci.yml/badge.svg)](https://github.com/matthewpeterkort/PhysiCell/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-BSD--3--Clause-blue)](LICENSE)
[![Release](https://img.shields.io/github/v/release/matthewpeterkort/PhysiCell)](https://github.com/matthewpeterkort/PhysiCell/releases)

PhysiCell CUDA simulates 3D cell populations in a changing chemical environment. Define a model in YAML, run it on NVIDIA GPUs, and analyze saved cells, fields and contact graphs in Python. This standalone simulator implements a subset of [PhysiCell 1.14.2](https://github.com/MathCancer/PhysiCell) and builds on [Dante-Berth’s fork](https://github.com/Dante-Berth/PhysiCell_vroom_vroom).

## Featured example · 21 days of glioblastoma on one A100

[Open the executed notebook](examples/glioblastoma/glioblastoma.ipynb) or [run the example](examples/glioblastoma/README.md). It follows **80,000 tissue cells and 300 CAR T cells** in synthetic 3D tissue. The orange dots show CAR T cells. The background counts viable tissue cells through the tissue depth.

[![Projections of the synthetic tissue on days 1, 7 and 21. CAR T cells spread outward from a central dose.](examples/glioblastoma/results/tissue.png)](examples/glioblastoma/glioblastoma.ipynb)

One A100 completed 21 simulated days with daily snapshots in **5 min 40 s**. For one simulated hour with snapshots off, median process time was **1.15 s on the A100** and **59.91 s on 12 CPU threads** running the published model code on OHSU ARC. See the [hardware, measurements and limits](examples/glioblastoma/README.md#performance).

The example uses the dosing schedule from [Li et al. (2026)](https://www.nature.com/articles/s41540-025-00642-7) and a generated antigen map. The simulator removed 22.8% of all synthetic tissue cells. The study measures reduction among antigen-positive cells in patient tissue. [The two percentages have different denominators.](examples/glioblastoma/README.md#what-this-reproduces)

## Build and run

Use Linux, a C++20 compiler, a CUDA toolkit with CUB, the NVIDIA driver, libyaml development headers and pkg-config. Run this short installation check from the repository root.

```sh
make -j8
./project_gpu --validate config/settings.yaml
./project_gpu config/settings.yaml --run-dir output/demo --snapshots on
```

Validation checks the model without starting CUDA or writing output. The run writes `output/demo/run.json` and snapshot manifests with binary companions. To inspect the final positions in Python, install the reader with `pip install -e .`.

```python
from physicell import Snapshot

frame = Snapshot("output/demo/final.json")
print(frame.simulation_time, frame.time_units, frame.cell_count)
print(frame.cell_ids()[:5], frame.cell_column("position")[:5])
```

On macOS you can edit the model, run `make check` and analyze saved data. Simulation requires a Linux CUDA host.

## Precision

The default build uses FP32 and fixed-point positions. Use `make -j8 PRECISION=fp64` to build the reference. Both executables run the same model. Snapshot precision follows the build and cell IDs remain exact integers. Review the [numerical checks](docs/validation.md) before comparing outputs or interpreting small differences.

## Choosing GPUs

Start with one GPU. If a run needs more memory, try `--gpus 2` on a single host with peer access and native peer atomics between every selected pair. Allow space for growth with `--capacity N`. Time a representative interval with your save cadence and include the final write. Extra GPUs can increase communication time.

## Model support

| Supported | Outside the current scope |
| --- | --- |
| Regular 3D Cartesian grids with up to eight substrates and fixed-concentration faces | 2D runs, fixed interior field nodes, intracellular substrate tracking |
| Live cycle, apoptosis, necrosis, built-in motility, springs, and cell interactions | Ki-67 cycles, custom C++ callbacks, intracellular plug-ins |
| Scheduled cell insertion and the compiled glioblastoma model | Loading arbitrary device extensions at runtime |
| Extracellular CBHG v3 rules targeting secretion, migration speed, or a death rate | Other CBHG signals and targets |
| YAML models, CSV cell positions, CSV or MAT initial fields, compact and legacy snapshot layouts | Native XML loading, MultiCellDS output, direct PhysiCell Studio integration |

The [XML converter](scripts/convert_model_xml.py) translates configuration for migration. Ported models must use the supported features above.

## How to cite

Use [CITATION.cff](CITATION.cff) and record the commit, build precision, model inputs and seed. Cite the [original PhysiCell paper](https://doi.org/10.1371/journal.pcbi.1005991) when describing the biological model.

## Documentation

- [User guide](docs/user-guide.md) covers YAML, run options, Python and file formats.
- [Engine architecture](docs/engine-architecture.md) explains GPU state, scheduling and memory.
- [Validation](docs/validation.md) describes what the checks establish.
- [Run on OHSU ARC](docs/arc.md) covers Slurm submission, output and recovery.
- [Contributing](CONTRIBUTING.md) covers local checks and the ARC GPU test suite.
- [Changelog](CHANGELOG.md) describes release contents.
