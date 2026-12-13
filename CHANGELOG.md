# Changelog

## Unreleased

- Run the [3D glioblastoma example](examples/glioblastoma/README.md) with a compiled model extension, fixed field boundaries and scheduled cell insertion.
- Load scalar CSV overrides directly into packed cell data. Cache medium-length FP32 diffusion lines in shared memory and skip distant pairs without changing contact order.
- [Save and resume a run](docs/user-guide.md#checkpoint-and-restart) from the command line or Python, or step a simulation directly in C++.
- Use FP32 for pair reach in FP32 builds and skip wall direction calculations outside interaction range.
- Update consecutive cell rows during single-GPU FP32 spatial movement when memory permits. Reuse the velocity buffer for secretion and uptake.

## 0.1.0

- Run supported 3D models on one NVIDIA GPU or a peer-connected group on the same host.
- Select FP32 with fixed-point positions by default, or build the FP64 reference. Choose wide resident slot indexes independently.
- Validate YAML inputs before allocating a GPU and migrate supported XML settings with the converter.
- Save precision-matched cell and field data with exact integer cell IDs. Read snapshots and launch runs from Python.
- Exercise numerical bounds, event behavior, memory safety and snapshot compatibility with [documented checks](docs/validation.md).

This project has its own version sequence. The simulation model derives from PhysiCell 1.14.2. See the [model support table](README.md#model-support) before migrating.
