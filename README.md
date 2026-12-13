# PhysiCell CUDA

[![CI](https://github.com/matthewpeterkort/PhysiCell/actions/workflows/ci.yml/badge.svg)](https://github.com/matthewpeterkort/PhysiCell/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-BSD--3--Clause-blue)](LICENSE)
[![Release](https://img.shields.io/github/v/release/matthewpeterkort/PhysiCell)](https://github.com/matthewpeterkort/PhysiCell/releases)

PhysiCell CUDA simulates 3D cell populations in a changing chemical environment. Define a model in YAML, run it on NVIDIA GPUs, and analyze saved cells, fields and contact graphs in Python. This standalone simulator implements a subset of [PhysiCell 1.14.2](https://github.com/MathCancer/PhysiCell) and builds on [Dante-Berth’s fork](https://github.com/Dante-Berth/PhysiCell_vroom_vroom).

## Build and run

Use Linux, a C++20 compiler, a CUDA toolkit with CUB, the NVIDIA driver, libyaml development headers and pkg-config. Run these commands from the repository root.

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

## Performance compared with upstream

In a one-day synthetic spheroid benchmark starting with one million cells, **one A100-SXM4-80GB ran about 55× faster end to end** than PhysiCell 1.14.2 on 46 Xeon Gold 6542Y cores. Across three seeds, median times were **53.47 s on CUDA and 2,983.91 s upstream**, including 26 snapshots and a final filesystem sync. Both wrote about 29 GB per run in the full-matrix comparison.

With snapshots disabled, median simulation-loop times were **14.87 s on CUDA and 2,744.94 s upstream**, about **180×**. Both engines used the same initial positions, rates, rule and simulation schedule. The CPU harness uses the upstream engine with a benchmark-specific driver. The figures are from an earlier FP64 CUDA build on ARC. The engines use different random streams, so individual trajectories differ. [Archived benchmark method and inputs][benchmark-method] · [Individual runs][benchmark-runs] · [Full-matrix controls][benchmark-output]

[benchmark-method]: https://github.com/matthewpeterkort/PhysiCell/blob/406a507cdfea0b0969cb2c23f6ccae0c6fd7efa5/docs/benchmarks/spheroid/README.md
[benchmark-runs]: https://github.com/matthewpeterkort/PhysiCell/blob/406a507cdfea0b0969cb2c23f6ccae0c6fd7efa5/docs/benchmarks/spheroid/runs.csv
[benchmark-output]: https://github.com/matthewpeterkort/PhysiCell/blob/406a507cdfea0b0969cb2c23f6ccae0c6fd7efa5/docs/benchmarks/spheroid/gpu-control.csv

## Choosing GPUs

Start with one GPU. If a run needs more memory, try `--gpus 2` on a single host with peer access and native peer atomics between every selected pair. Allow space for growth with `--capacity N`. Time a representative interval with your save cadence and include the final write. Extra GPUs can increase communication time.

## Model support

| Supported | Outside the current scope |
| --- | --- |
| Regular 3D Cartesian grids with up to eight substrates | 2D runs, fixed-concentration boundaries, intracellular substrate tracking |
| Live cycle, apoptosis, necrosis, built-in motility, springs, and cell interactions | Ki-67 cycles, custom C++ callbacks, intracellular plug-ins |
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
