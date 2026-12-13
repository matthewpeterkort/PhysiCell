# Changelog

## 0.1.0

- Run supported 3D models on one NVIDIA GPU or a peer-connected group on the same host.
- Select FP32 with fixed-point positions by default, or build the FP64 reference. Choose wide resident slot indexes independently.
- Validate YAML inputs before allocating a GPU and migrate supported XML settings with the converter.
- Save precision-matched cell and field data with exact integer cell IDs. Read snapshots and launch runs from Python.
- Exercise numerical bounds, event behavior, memory safety and snapshot compatibility with [documented checks](docs/validation.md).

This project has its own version sequence. The simulation model derives from PhysiCell 1.14.2. See the [model support table](README.md#model-support) before migrating.
