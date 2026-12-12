# Engine architecture

The engine owns one simulation run, from model setup to the final snapshot. Each run owns its settings, user parameters, cell definitions, microenvironment, signal lookup tables, and host RNG. The engine supports sequential runs in one process.

## Caller's view

`./project_gpu model.yaml` runs the model and reports simulated time, final population, and wall time. The CLI handles arguments and exit status. It calls [`PhysiCell::run_simulation(path)`](../src/engine/run.h). The integration and parity tests use the same executable.

The runtime targets one NVIDIA GPU on Linux. On macOS, use `make check` for the host checks and the [Python package](python-bindings.md) for analysis. To run a local model on a cluster, copy the YAML and its input files to the CUDA host, keeping their paths relative to the job working directory. Submit the run through the cluster scheduler. Copy the snapshot directory back as a unit so the manifest can still resolve its MAT files and graphs.

## Ownership and execution

- [Configuration](../src/config) reads YAML once and prepares the model settings, cell definitions, rules, and initial tissue. The YAML document is released before resident population preparation. The run also resolves CUDA environment overrides once. `Time_Steps` stores the diffusion, mechanics, and phenotype intervals.
- The [cell definition registry](../src/cell_model/cell.h) owns definitions in model order and indexes them by name and ID. Model setup and population preparation receive it explicitly. Each definition owns its rules and can override death transitions independently of the immutable standard models.
- The [microenvironment](../src/microenvironment) owns its options, mesh, substrate definitions, and device field. It releases the initial concentration buffer after upload and writes field snapshots in bounded batches. The device field owns the run's CUDA transfer counters.
- [The run loop](../src/engine/run.cpp) owns simulation time, the stop condition, the snapshot sequence, and final synchronization.
- [Signal lookup](../src/cell_model/signal_behavior.h) builds indexes for the configured substrates and cell types. Rule loading, initial tissue, and population preparation use the same indexes.
- [Rule loading](../src/config/cell_rules.cpp) reads and validates the configured rulesets. The [cell model](../src/cell_model/rules.cpp) owns the rules and evaluates their responses.
- [Model packing](../src/engine/resident_model_packing.cpp) validates cell definitions and packs types and rules for CUDA. [Population setup](../src/engine/resident_population_setup.cpp) loads initial tissue, resolves slot capacity, and writes the initial snapshot for imported cells when requested.
- [The resident population](../src/engine/resident_population.h) owns the CUDA cell handle and borrows the run's field and cell definitions. The run destroys the population before the field. The population tracks when phenotype and mechanics last ran.
- [The CUDA timestep](../src/cuda/resident_cells.cuh) owns device state and launches the work for each scheduled phase.
- [CUDA resource handling](../src/cuda/runtime.cu) releases field and population allocations when setup fails. CUDA errors carry the operation and runtime diagnostic through the CLI exception handler.
- [Output](../src/output) writes JSON manifests, MAT payloads, and contact graphs.

## CUDA source layout

[`runtime.cu`](../src/cuda/runtime.cu) compiles the [field API](../src/cuda/runtime_field.h) and [cell API](../src/cuda/runtime_cell.h) in one translation unit. [Shared kernel math](../src/cuda/detail/runtime_common.cuh) serves the [CUDA backend](../src/cuda/detail/runtime_cuda_backend.cuh) and the serial [host component-test backend](../src/cuda/detail/runtime_host_backend.cuh).

The resident implementation separates [device state](../src/cuda/detail/resident_types.cuh), [population setup](../src/cuda/detail/resident_population.cuh), and [phase scheduling and readback](../src/cuda/detail/resident_timestep.cuh). [Resident operations](../src/cuda/detail/resident_operations.cuh) groups the implementations for field exchange and phenotype, population changes, contact events, and mechanics. They compile together so device helpers and their callers keep the same linkage.

## Timestep and snapshots

1. The engine initializes the field and resident cells. When full saves are enabled, it writes the `initial` snapshot at time zero.
2. The engine steps while the current time is at most `overall.max_time`. Each step runs diffusion, then secretion and uptake. When due, phenotype and its population changes run before mechanics.
3. Phenotype and mechanics both run on the first step with their configured intervals. On later steps, a phase runs when the elapsed time since its last update exceeds its configured interval minus half a diffusion step. The phase receives the elapsed time.
4. The engine advances the clock by one diffusion step. With full saves enabled, it subtracts that step from the time until the next snapshot. When the remainder is less than half a diffusion step, it writes a numbered snapshot such as `output00000001` and adds one save interval to the remainder.
5. When the loop ends, the engine waits for pending CUDA work and writes the `final` snapshot if full saves are enabled. It then reports final time and cell count. The reported time is the clock after the last step. The 90M fixture configures `max_time: 0.11` min and reports `0.12` min.

`PHYSICELL_REPORT_PHASE_TIMES=1` prints startup phase times and adaptive slab plan diagnostics. `BIOFVM_REPORT_TRANSFERS=1` reports field uploads and downloads. Adaptive slabs also read back layer offsets, and the final count reads back a population summary. The field counters cover concentration transfers.

## Capacity and mechanics settings

`PHYSICELL_GPU_CELL_CAPACITY` controls resident cell slots. The default reserves at least 64 slots and adds 50% headroom when division is possible. `PHYSICELL_GPU_SPRING_DEGREE` can raise the adjacency budget for attacks and springs. Capacity exhaustion produces a diagnostic.

Compact mechanics uses 10 µm bins by default. `PHYSICELL_GPU_MECHANICS_BIN_WIDTH` can select 15 or 30 µm for comparisons. Contact events and automated springs with a nonzero attachment budget use ordered 30 µm bins because traversal can affect which events fire. `options.gpu_mechanics_work` selects the compact work layout. The 90M fixture uses adaptive slabs, which stage one window of geometry at a time. A window that exceeds the budget falls back to a full position view. [Mechanics layout measurements](gpu-space-decisions.md)

## Design choice

The single run function gives the CLI one operation and keeps lifecycle state private. A public stepping API would expose setup and finalization to callers and would require explicit rules for mid-run observation and repeated runs.

## Validation

The [diffusion check](../tests/test_diffusion_cuda.cpp) compares its output with a small independent Thomas solver. The [resident checks](../tests/test_resident_model.py) exercise the actual CUDA runner and verify diffusion-before-secretion and secretion order in a shared voxel.

The file split, renames, and OpenMP removal passed `make check`, `make check-gpu`, and `make check-gpu-parity` against the pre-split CUDA executable. ARC job `11670014` also advanced the [90M fixture](scale-benchmark.md#active-benchmark-results) through 7.2 simulated seconds and verified that the production executable links no OpenMP runtime.
