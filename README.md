# PhysiCell CUDA

PhysiCell CUDA is a GPU-resident implementation of PhysiCell-style tissue modeling with configurable cell behavior and single-run multi-GPU support.

## Build and run

On Linux, install a C++20 compiler, the CUDA toolkit, an NVIDIA driver, libyaml development headers, and pkg-config. Run these commands from the repository root.

```sh
make -j8
./project_gpu --validate config/settings.yaml
./project_gpu config/settings.yaml --run-dir output/demo --snapshots on
```

Open `output/demo/run.json` for the run summary. Follow the [user guide](docs/user-guide.md) to configure a model and analyze snapshots in Python.

[Run on ARC](docs/arc.md) · [Architecture](docs/engine-architecture.md) · [Validation](docs/validation.md) · [Contributing](docs/CONTRIBUTING.md) · [Changelog](docs/CHANGELOG.md)
