# Engine architecture

The engine owns one simulation run, from model setup to the final snapshot. The simulator runs one model per process because the field and cell model still use process-wide state.

## Caller's view

`./project_gpu model.yaml` runs the model and reports simulated time, final population, and wall time. The CLI handles arguments and exit status. It calls [`PhysiCell::run_simulation(path)`](../src/engine/run.h). The integration and parity tests use the same executable.

## Ownership and execution

- [Configuration](../src/config) reads and validates YAML, then builds the cell definitions and initial tissue. `Time_Steps` stores `overall.dt_diffusion`, `overall.dt_mechanics`, and `overall.dt_phenotype`. The engine and field initialization use the same diffusion step.
- [Cell model](../src/cell_model) owns phenotype, signaling, and behavior rules. [Microenvironment](../src/microenvironment) owns the mesh, substrate definitions, and field handle.
- [The run loop](../src/engine/run.cpp) owns simulation time, the stop condition, the snapshot sequence, and final synchronization.
- [The resident population](../src/engine/resident_population.h) owns the CUDA cell handle and releases it when the run ends. It tracks when phenotype and mechanics last ran.
- [The CUDA timestep](../src/cuda/resident_cells.cuh) owns device state and launches the work for each scheduled phase.
- [Output](../src/output) writes JSON manifests, MAT payloads, and contact graphs.

## Timestep and snapshots

1. The engine initializes the field and resident cells. When full saves are enabled, it writes the `initial` snapshot at time zero.
2. The engine steps while the current time is at most `overall.max_time`. Each step runs diffusion, then secretion and uptake. When due, phenotype and its population changes run before mechanics.
3. Phenotype and mechanics both run on the first step with their configured intervals. On later steps, a phase runs when the elapsed time since its last update exceeds its configured interval minus half a diffusion step. The phase receives the elapsed time.
4. The engine advances the clock by one diffusion step. With full saves enabled, it subtracts that step from the time until the next snapshot. When the remainder is less than half a diffusion step, it writes a numbered snapshot such as `output00000001` and adds one save interval to the remainder.
5. When the loop ends, the engine waits for pending CUDA work and writes the `final` snapshot if full saves are enabled. It then reports final time and cell count. The reported time is the clock after the last step. The 90M fixture configures `max_time: 0.11` min and reports `0.12` min.

`PHYSICELL_REPORT_PHASE_TIMES=1` prints startup phase times and adaptive slab plan diagnostics. `BIOFVM_REPORT_TRANSFERS=1` reports field uploads and downloads. Adaptive slabs also read back layer offsets, and the final count reads back a population summary. The field counters cover concentration transfers.

## Design choice

The single run function gives the CLI one operation and keeps lifecycle state private. A public stepping API would expose setup and finalization to callers and would require explicit rules for mid-run observation and repeated runs.

## Validation

The engine refactor passed `make check`, `make check-gpu`, and `make check-gpu-parity` against the pre-refactor CUDA executable. ARC job `11669757` also advanced the [90M fixture](scale-benchmark.md#active-benchmark-results) through 7.2 simulated seconds.
