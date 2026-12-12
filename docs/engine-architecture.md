# Engine architecture

The engine owns one simulation run, from model setup to the final snapshot. Each run owns its settings, cell definitions, microenvironment, signal lookup tables and host RNG. The engine supports sequential runs in one process.

## Caller's view

`./project_gpu model.yaml` runs the model and reports simulated time, final population, and wall time. The CLI handles arguments and exit status. It calls [`PhysiCell::run_simulation(path)`](../src/engine/run.h). The integration and parity tests use the same executable.

The runtime targets one NVIDIA GPU on Linux. On macOS, use `make check` for the host checks and the [Python package](python-bindings.md) for analysis. To run a local model on a cluster, copy the YAML and its input files to the CUDA host, keeping their paths relative to the job working directory. Submit the run through the cluster scheduler. Copy the snapshot directory back as a unit so the manifests can resolve their payload files.

## Ownership and execution

- [Configuration](../src/config/settings.cpp) validates the YAML parameters and logs their values. It retains the starting cell count per type and applies an integer `user_parameters.random_seed` override after `options.random_seed`. The YAML document is released before resident population preparation. The run also resolves CUDA environment overrides once. `Time_Steps` stores the diffusion, mechanics, and phenotype intervals.
- The [cell definition registry](../src/cell_model/cell.h) owns definitions in model order and indexes them by name and ID. Model setup and population preparation receive it explicitly. Each definition owns its rules and can override death transitions independently of the immutable standard models.
- The [microenvironment](../src/microenvironment) owns its options, mesh, substrate definitions, and device field. It releases the initial concentration buffer after upload and writes field snapshots in bounded batches. The device field owns the run's CUDA transfer counters.
- [The run loop](../src/engine/run.cpp) owns simulation time, the stop condition, the snapshot sequence, and final synchronization.
- [Signal lookup](../src/cell_model/signal_behavior.h) builds indexes for the configured substrates and cell types. Rule loading, initial tissue, and population preparation use the same indexes.
- [Rule loading](../src/config/cell_rules.cpp) groups rows by behavior in first-seen order. Each definition owns its [rules and ordered signals](../src/cell_model/rules.h). The [CUDA evaluator](../src/cuda/cell/rules.cuh) computes their responses at phenotype updates.
- [Model packing](../src/engine/resident_model_packing.cpp) validates cell definitions and packs types and rules for CUDA. [Population setup](../src/engine/resident_population_setup.cpp) loads initial tissue, resolves slot capacity, and writes the initial snapshot for imported cells when requested.
- [The resident population](../src/engine/resident_population.h) owns the CUDA cell handle and borrows the run's field and cell definitions. The run destroys the population before the field. The population tracks when phenotype and mechanics last ran.
- [The CUDA population](../src/cuda/population/state.cuh) owns live device state. [The timestep](../src/cuda/population/timestep.cuh) launches the work for each scheduled phase.
- [CUDA resource handling](../src/cuda/runtime.cu) releases field and population allocations when setup fails. CUDA errors carry the operation and runtime diagnostic through the CLI exception handler.
- [Output](../src/output) writes JSON manifests, cell records, field data and contact graphs. The [binary writer](../src/output/binary_file.h) checks matrix dimensions, headers, payload writes, flush and close. The mesh and field share one [legacy matrix writer](../src/output/snapshot_field.cpp). The [MAT reader](../src/microenvironment/matlab.cpp) handles initial field imports.

## CUDA source layout

The [field](../src/cuda/field.h) and [population](../src/cuda/population.h) interfaces expose owning handles with custom deleters. The host never needs CUDA headers. The [population translation unit](../src/cuda/runtime.cu) links with separate objects for [diffusion](../src/cuda/field/diffusion.cu) and [transfers](../src/cuda/field/transfer.cu). The component tests and simulator use the same compiled field kernels. The build tracks headers for each object, so editing the diffusion source recompiles that file and relinks its callers.

- [Field](../src/cuda/field) owns device field storage and the three diffusion sweeps. A warp stages adjacent X values in shared memory and each lane solves a line in the original FP64 order. The other axes run directly over the same field.
- [Cell](../src/cuda/cell) holds numerical functions for forces, motion, phenotype, rules and contact traversal.
- [Population setup](../src/cuda/population/setup.cuh) owns the configuration and allocation sequence. [Column planning](../src/cuda/population/columns.cuh) checks seed overrides, rules and optional behaviors. [Profile selection](../src/cuda/population/profiles.cuh) checks whether a phase uniquely determines its coefficients. Conflicting histories, transformations and asymmetric division keep per-slot references.
- [Resident state](../src/cuda/population/state.cuh) owns device buffers. Each kernel receives a non-owning view. A [move-only buffer](../src/cuda/device_buffer.cuh) releases its device allocation at destruction. Replacing scratch storage discards its previous contents.
- [Population kernels](../src/cuda/population) handle secretion, phenotype, mechanics, interactions, population changes and snapshot readback. Independent births reserve IDs in dense parent order. Removal fills holes from the old tail in parallel, following the same permutation as sequential swap removal. Shared links and ordered interaction commits still use a separate ordered path.
- [Test adapters](../tests/cuda) run isolated batches on CUDA or a host without a CUDA toolkit. Only the test targets link them.

## Timestep and snapshots

1. The engine initializes the field and resident cells. When full saves are enabled, it writes the `initial` snapshot at time zero.
2. The engine steps while the current time is at most `overall.max_time`. Each step runs diffusion, then secretion and uptake. When due, phenotype and its population changes run before mechanics.
3. Phenotype and mechanics both run on the first step with their configured intervals. On later steps, a phase runs when the elapsed time since its last update exceeds its configured interval minus half a diffusion step. The phase receives the elapsed time.
4. The engine advances the clock by one diffusion step. With full saves enabled, it subtracts that step from the time until the next snapshot. When the remainder is less than half a diffusion step, it writes a numbered snapshot such as `output00000001` and adds one save interval to the remainder.
5. When the loop ends, the engine waits for pending CUDA work and writes the `final` snapshot if full saves are enabled. It then reports final time and cell count. The reported time is the clock after the last step. The 90M fixture configures `max_time: 0.11` min and reports `0.12` min.

For large populations with independent births or removals, the host reads the device control record after phenotype commits. It rounds the live prefix up to a block of 128 threads for subsequent launches and index sorts. Storage strides and the allocation limit stay fixed. Ordered interactions, small models and fixed populations retain capacity-sized dispatch. The standalone executable requests blocking CUDA waits. Embedded runs keep their caller's scheduling flags.

The engine captures one snapshot at a time in host memory and writes it in the background. Before the next capture or successful exit, it waits for the pending write. Initial snapshots with per-cell import overrides are written inline during setup.

The [snapshot capture code](../src/cuda/population/snapshot.cuh) projects dense values and identifies shared profiles. Matching a hash is insufficient. Each candidate must have the same underlying values, including the sign bit of zeros. Variable volume histories can use a separate dense projection. The host writer preserves the existing FP64 math for derived quantities. The [format guide](python-bindings.md#file-layouts) covers fields, cell profiles, contact graphs and the legacy option.

`PHYSICELL_REPORT_PHASE_TIMES=1` prints startup phase times and adaptive slab plan diagnostics. `BIOFVM_REPORT_TRANSFERS=1` reports field uploads and downloads. Adaptive slabs also read back layer offsets, and the final count reads back a population summary. The field counters cover concentration transfers.

## Capacity and mechanics settings

`PHYSICELL_GPU_CELL_CAPACITY` controls resident cell slots. The default reserves at least 64 slots and adds 50% headroom when division is possible. The [million-cell run](benchmarks/spheroid/README.md) needs a larger explicit limit because the population exceeds 1.5 million. `PHYSICELL_GPU_SPRING_DEGREE` can raise the adjacency budget for attacks and springs. Capacity exhaustion produces a diagnostic.

Compact mechanics uses 10 µm bins by default. `PHYSICELL_GPU_MECHANICS_BIN_WIDTH` can select 15 or 30 µm for comparisons. Contact events and automated springs with a nonzero attachment budget use ordered 30 µm bins because traversal can affect which events fire. `options.gpu_mechanics_work` selects the compact work layout. The 90M fixture uses adaptive slabs, which stage one window of geometry at a time. A window that exceeds the budget falls back to a full position view. [Mechanics layout measurements](gpu-space-decisions.md)

## Design choice

The single run function gives the CLI one operation and keeps lifecycle state private. A public stepping API would expose setup and finalization to callers and would require explicit rules for mid-run observation and repeated runs.

## Validation

The [diffusion check](../tests/test_diffusion_cuda.cpp) compares its output with a small independent Thomas solver. The [resident checks](../tests/test_resident_model.py) exercise the actual CUDA runner and verify diffusion-before-secretion and secretion order in a shared voxel.

Run `make check` for host component tests and `make check-analysis` for snapshot format checks. On a CUDA node, `make check-gpu` runs the device checks and repeated model loads. Run `PYTHONPATH=python python3 tests/test_python_bindings.py` to compare compact snapshots with legacy output, including active growth and cell removal. See the [benchmark evidence](benchmarks/spheroid/README.md) for the large-run comparisons.
