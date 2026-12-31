# Changelog

## Unreleased

- [Generate the C++ and Python configuration records](engine-architecture.md#why-flatbuffers) from the same FlatBuffers schemas. Python simulation runs save the packed input as `model.bin`.
- Check resident ownership, lifecycle calls and snapshot registration with [C++20 contracts and architecture rules](engine-architecture.md#extending-the-contracts). The legacy exception ledger has been removed.
- Build the simulator and Python extension from [shared Kokkos kernels](engine-architecture.md#how-physicell-uses-kokkos). NVIDIA CUDA remains the default. The experimental [Intel GPU backend](user-guide.md#intel-gpus-with-sycl) uses SYCL and Level Zero.
- Install the Python interface and [optional CUDA and XPU backends](user-guide.md#install) separately. When both are installed, `Model.simulate()` prefers CUDA. Set `PHYSICELL_BACKEND=xpu` to require Intel. Source installs now use `PHYSICELL_BACKEND=cuda python -m pip install . ./src/python/native` or the equivalent with `xpu`.
- [Inspect saved simulations in 3D](user-guide.md#inspect-a-snapshot-in-3d) with optional PyVista support for cells and concentration fields.
- Run the [3D glioblastoma example](../examples/glioblastoma/README.md) with fixed field boundaries and scheduled cell insertion.
- [Reconstruct the PBT025 marker layout](../examples/glioblastoma/README.md#reconstruct-the-mixed-tissue) from a local copy of Figure 2. The [archived PBT025 comparison](glioblastoma-validation.md) covers two schedules and a spatial control across ten seeds. The current demo uses built-in attacks and rules.
- Load scalar CSV overrides directly into packed cell data. Cache medium-length FP32 diffusion lines in shared memory and skip distant pairs without changing contact order.
- [Save and resume a run](user-guide.md#checkpoint-and-restart) from the command line or Python, or step a simulation directly in C++.
- Use FP32 for pair reach in FP32 builds and skip wall direction calculations outside interaction range.
- Update consecutive cell rows during single-GPU FP32 spatial movement when memory permits. Reuse the velocity buffer for secretion and uptake.
- Add the read-only [matched-ID drift-speed analysis tool](../tools/analysis/drift_speed.py) with JSON output, exact-ID matching, exclusion accounting, interval and net-drift windows, and native or `um/min` unit handling. [Usage](user-guide.md#measure-matched-id-drift-speed), [field and error documentation](../tools/analysis/README.md), and [synthetic checks](validation.md#drift-speed-analysis-tool) cover the CLI and metric.
- Add opt-in per-cell temporal chemotaxis under `motility.temporal_chemotaxis`: substrate adaptation, tumble-biased reorientation with exact exponential event probability, schema validation, lifecycle transitions and checkpoint state. [Configuration reference](settings-reference.md#temporal-chemotaxis), [usage](user-guide.md#configure-run-and-tumble-chemotaxis) and [architecture](engine-architecture.md#timestep-and-snapshots) describe the fields, units, validation and transition outcomes. Disabled temporal mode leaves legacy motility unchanged and emits no new snapshot columns.

### Migration and removals

- Temporal chemotaxis is opt-in. Omit `motility.temporal_chemotaxis` or set `enabled: false` to retain legacy motility and its first-order event hazard; enabled temporal mode intentionally uses the exact exponential event probability and requires `min`/`micron` units with no enabled gradient chemotaxis or nonzero `migration_bias`.
- YAML and Python share ordered mappings, canonical IDs, cell profiles, typed rules and native lattices. The runtime accepts PCM2 for binary models. See the [paired examples](python-and-yaml-example.md).

- Run from Python with `Model.simulate()`. The Python subprocess runner has been removed. The standalone CLI remains available.
- Compact snapshots use schema version 4 and omit the duplicate elapsed phase time column. The legacy writer and older readers remain supported.
- Use `Snapshot.cell_column("ID")` and `Snapshot.cell_column("attack_target")` for exact IDs. The separate ID accessors have been removed.
- [Migrate Python configuration](user-guide.md#edit-model-inputs-in-python) to typed records from `physicell` or `Model.settings`. The domain dataclasses, composition estimates, XML loader and detached cell editors have been removed. Set the starting count through `initial.random_per_type`. Use `Model.validate_native()` for engine preparation checks.
- Removed unused C++ phase lookup methods, the rate-taking `Cycle_Model::add_phase_link` overload, the unused `Phenotype::sync_to_microenvironment` wrapper, and the unimplemented declaration of `Phenotype::sync_to_default_functions`.
- Removed unused C++ phase constants `G0_phase`, `G1_phase`, `G1a_phase`, `G1b_phase`, `G1c_phase`, `G1pm_phase`, `G1ps_phase`, and `custom_phase`.
- Removed the unused host molecular vectors. Existing snapshot columns still carry their fixed placeholder values.

## 0.1.0

- Run supported 3D models on one NVIDIA GPU or a peer-connected group on the same host.
- Select FP32 with fixed-point positions by default, or build the FP64 reference. Choose wide resident slot indexes independently.
- Validate YAML inputs before allocating a GPU and migrate supported XML settings with the converter.
- Save precision-matched cell and field data with exact integer cell IDs. Read snapshots and launch runs from Python.
- Exercise numerical bounds, event behavior, memory safety and snapshot compatibility with [documented checks](validation.md).

This project has its own version sequence. The simulation model derives from PhysiCell 1.14.2. See the [model support table](user-guide.md#model-support) before migrating.
