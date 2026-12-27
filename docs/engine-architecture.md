# Engine architecture

The engine owns one simulation run, from model setup to the final snapshot. Each run owns its settings, cell definitions, microenvironment, signal lookup tables and host RNG. The engine supports sequential runs in one process.

## Caller's view

`./project_gpu model.yaml` runs the model and reports simulated time, final population, and wall time. The CLI handles arguments and exit status. It calls [`PhysiCell::run_simulation(path)`](../src/core/simulation/run/run.h). The integration and parity tests use the same executable.

The `physicell` Python package loads a native backend only for `Model.simulate()` or `Model.validate_native()`. The latter calls `_native.validate_flatbuffer()` without a device probe. Each [backend wheel](../src/python/native/setup.py) builds the same [C++ binding](../src/core/python_module.cpp) under a distinct module name, `physicell_cuda._native` or `physicell_xpu._native`. The [Python runner](../src/python/physicell/runner.py) probes the installed backends in [selection order](user-guide.md#select-a-gpu-backend) before creating the run directory. The runner passes packed model bytes directly to `_native.simulate_flatbuffer()` in the Python process. The same buffer carries plate and well settings.

The Linux runtime uses one GPU by default and can use a connected group of GPUs on one host. On macOS, use `make check` for the host checks and the [Python package](user-guide.md) for analysis. To run a local model on a cluster, copy the YAML and its input files to the GPU host, keeping their paths relative to the job working directory. Submit the run through the cluster scheduler. Copy the snapshot directory back as a unit so the manifests can resolve their payload files.

## Ownership and execution

The engine has three lifetimes. Model preparation reads configuration and builds host objects. Resident setup packs those objects into records for allocation and upload. The live simulation advances device state and captures host copies for output.

### C++ class diagram

The diagram shows selected C++ declarations. Filled diamonds mark ownership through a value member or an owning handle. Open arrows mark borrowed references. A dashed arrow marks a dependency during preparation or allocation.

```mermaid
classDiagram
    class Simulation {
        -std::unique_ptr~State~ state
        +advance(double until)
        +checkpoint(path)
        +restore(path)
        +finish()
    }
    class State["Simulation::State"] {
        +Run_Output output
        +Insertion_Schedule insertions
        +std::unique_ptr~Resident_Population~ cells
        +Lifecycle lifecycle
    }
    class Run_Model {
        +PhysiCell_Settings settings
        +Host_Random random
        +prepare_model(source) Prepared_Model
    }
    class Prepared_Model {
        +Signal_Behavior signals
        +Initial_Tissue tissue
        +Insertion_Schedule insertions
    }
    class Cell_Definitions {
        +declare_type(name, type, index)
        +register_loaded(definition)
        +declared_index(name) int
        +find_loaded(name) Cell_Definition*
    }
    class Microenvironment {
        +Cartesian_Mesh mesh
        +Microenvironment_Options options
    }
    class Population_Setup {
        +resident_rule_program rule_program
        +std::vector~resident_type~ types
        +std::vector~resident_cell~ cells
    }
    class Resident_Population {
        -Device_Field resident_field
        -resident_cells_handle resident_cells
        -Microenvironment& microenvironment
        -const Cell_Definitions& definitions
    }
    class gpu_resident_cells {
        +gpu_field& field
        +resident_view view
        +column_storage columns
    }
    class gpu_field {
        +device_group devices
    }
    class Run_Output {
        +Async_Snapshot_Writer writer
        +transfer_schedule(Archive& archive, checkpoint_interval)
    }
    class Insertion_Schedule {
        +apply_due(cells, time, dt)
        +transfer_cursor(Archive& archive, time, dt)
    }

    Simulation *-- State : unique_ptr
    Run_Model <|-- State
    Run_Model *-- Microenvironment : field
    Run_Model *-- Cell_Definitions : definitions
    Run_Model ..> Prepared_Model : returns by value
    Prepared_Model *-- Insertion_Schedule : during preparation
    State *-- Insertion_Schedule : moved from Prepared_Model
    State *-- Run_Output : value member
    State *-- Resident_Population : unique_ptr
    Resident_Population ..> Population_Setup : packs during construction
    Resident_Population --> Microenvironment : borrows host metadata
    Resident_Population --> Cell_Definitions : borrows definitions
    Resident_Population *-- gpu_field : owning handle
    Resident_Population *-- gpu_resident_cells : owning handle
    gpu_resident_cells --> gpu_field : borrows
```

`Simulation` owns its private `State` through a Pimpl, a pointer to an implementation type defined in the source file. `State` inherits the host objects from `Run_Model`. Validation uses `Run_Model` directly and stops after host preparation. Execution moves the insertion schedule into `State` and initializes the resident population. See [the public API](../src/core/simulation/run/run.h) and [run preparation](../src/core/simulation/run/run.cpp).

### Implementation patterns

| Pattern | How it works in PhysiCell |
| --- | --- |
| Parse at the boundary | The [YAML loader](../src/core/io/input/yaml_config.cpp) checks keys and scalar types while source locations are available. The [binary loader](../src/core/io/input/model_config.cpp) verifies and unpacks Python buffers. Both pass a single generated `physicell_api::ModelT` to [model preparation](../src/core/simulation/run/run.cpp) for validation and defaults. The [cell registry](../src/core/simulation/cell/model/cell_definitions.h) distinguishes a declared type index from a definition already loaded for inheritance. |
| Resolve names before packing | The rule loader resolves typed selectors and CSV signal names to descriptors. Each cell definition owns its rules in input order. Model packing turns descriptors into the indexes and rate columns used by the phenotype kernel. The engine keeps original names for diagnostics. [Rule loader](../src/core/simulation/cell/input/rules/load.cpp) · [Rule packing](../src/core/simulation/cell/rules/setup/pack.cpp) |
| Pack setup data, then own live state | `Population_Setup` carries seeds, type tables, and rule programs into allocation. Field setup packs the solver coefficients and uploads the initial concentrations. `Resident_Population` owns both live handles. The field handle is declared first, so C++ destroys the cells before the field reference they borrow. Feature owners such as hypoxia memory and temporal adaptation keep their packed setup and live rows in separate owners. [Population setup](../src/core/simulation/population/setup_data.h) · [Field setup](../src/core/simulation/field/setup/pack.cpp) · [Handle declarations](../src/core/simulation/population/setup/resident_population.h) |
| Isolate backend operations | Both backends use the same simulation kernels. The build selects the Kokkos execution space. GPU adapters handle operations such as stable sorting, events, peer access, and virtual memory. [Execution space](../src/core/gpu/execution.h) · [Device group](../src/core/gpu/multi_gpu/device_group.h) |
| Give kernels views of owned buffers | `gpu_resident_cells` owns resident storage. Kernels receive `resident_view` and other views of the columns they use. Phase-specific scratch accessors expose the storage layout used by mechanics and transport. The timestep determines when each view is valid. [Resident state](../src/core/simulation/population/state.h) · [Scratch accessors](../src/core/simulation/population/phase_scratch.h) · [Timestep](../src/core/simulation/population/timestep.cpp) |
| Separate scheduling from kernel work | `State` advances simulation time and tracks the run lifecycle. `Insertion_Schedule` owns the ordered insertion batches and validates its cursor on restore. `Run_Output` owns the snapshot and checkpoint deadlines. The resident population tracks the last phenotype and mechanics update times. [Run loop](../src/core/simulation/run/run.cpp) · [Insertion schedule](../src/core/simulation/run/insertion_schedule.cpp) · [Output schedule](../src/core/simulation/run/run_output.cpp) |
| Publish output after capture | A run reserves its output directory before writing. The writer captures host data, finishes the snapshot payloads, and publishes the manifest by atomic rename. The writer and checkpoint path guard share the snapshot naming API. Restore reads an explicit archive order, including the run clocks and insertion cursor. [Output reservation](../src/core/simulation/run/run_output.cpp) · [Snapshot writer](../src/core/io/snapshot/snapshot.cpp) · [Snapshot filenames](../src/core/io/snapshot/snapshot_paths.h) · [Checkpoint transfer](../src/core/simulation/population/output/restart/checkpoint.cpp) |

### Initial cell storage

[Custom data](../src/core/simulation/population/phenotype/interactions/custom_data.h) uses the model's scalar and vector order, units and per-component conservation mask. The importer expands sparse overrides into complete rows. A successful bulk upload returns `custom_seed::uploaded` for those load batches only. Generated cells, rows without an upload and later insertions take type defaults, including reused slots. Division halves conserved amounts before copying the row. A daughter type change replaces only nonconserved values. Ingestion adds conserved components to the survivor once, while fusion leaves custom values alone.

[Rule instructions](../src/core/simulation/population/storage/rules.h) include the immutable lookup index, even when imported rates are the only source of bindings. [Rule state](../src/core/simulation/population/phenotype/interactions/rule_state.h) owns the rate and contact rows. Seed clears both before the rate overlay. Division copies rates and clears daughter contacts. Type changes reset rates. Relocation preserves both. The snapshot retains the rate layout with the captured values.

The [CSV importer](../src/core/simulation/population/setup/population.cpp) records each position, both voxel indexes and a 16-bit type index. A negative diffusion voxel marks a cell outside the domain. The [orientation column](../src/core/simulation/population/api.h) holds three values in the selected precision when snapshots or polarized division need them. Generated positions and parameter distributions share the host random stream, so the loader preserves their draw sequence even if it discards orientation.

The [detailed CSV reader](../src/core/io/input/initial_cell_csv.cpp) resolves behavior names once per header. Custom scalars go directly into packed rows, with gaps filled from the cell type. Later assignments replace earlier ones. A cell with only scalar overrides can still use its type's phenotype. The importer materializes individual phenotypes for overrides such as volume or migration speed.

[Initial interaction rates](../src/core/simulation/population/setup/initial_rates.cpp) share the [rate layout](../src/core/simulation/rule_program.h) used by behavior rules. A type reuses an existing column when a rule targets the same behavior. Different types can share a column number because each row has one type. The widest type sets the row width. Each additional column costs four bytes per reserved cell slot in FP32 or eight in FP64. The [seeding step](../src/core/simulation/population/lifecycle/seeding/initialize.cpp) uploads these values once. The existing mechanics kernels, division, type changes and checkpoint code use the same rows.

## How PhysiCell uses Kokkos

[Kokkos Core](https://kokkos.org/projects/kokkos-core/) provides the C++ abstractions for parallel execution and memory access. PhysiCell defines the biological rules, numerical solvers and order of updates. The [build](../Makefile) selects a Kokkos [execution space](../src/core/gpu/execution.h) for NVIDIA CUDA or [Intel SYCL](user-guide.md#intel-gpus-with-sycl). At runtime the engine selects the devices that participate in the simulation.

| Simulation task | Kokkos operation | What PhysiCell specifies |
| --- | --- | --- |
| [Cell phenotype](../src/core/simulation/population/phenotype/phenotype.h) | `parallel_for` | How each cell responds to local conditions |
| [Cell division](../src/core/simulation/population/timestep.cpp) | `parallel_scan` in [row selection](../src/core/gpu/algorithms.h) | Which parents divide and the order in which daughters receive IDs |
| [Neighbor search](../src/core/simulation/mechanics/population/mechanics.h) | `parallel_reduce` | The maximum interaction distance to search |
| [Diffusion](../src/core/simulation/field/device/diffusion/advance.cpp) | `TeamPolicy` | Which grid lines a team solves and which coefficients it shares |
| [Device storage](../src/core/gpu/device_buffer.h) | `View` | Which cell columns and scratch buffers the model needs |

Order matters when cells share a voxel. In [field exchange](../src/core/simulation/population/transport/supply/secretion.h), one iteration updates the concentration of one substrate in one voxel. Each cell acts on the value left by the preceding cell. To preserve that order, PhysiCell groups cells by voxel with a [stable sort](../src/core/gpu/sort.h) using [CUB on one CUDA GPU and Thrust on multiple CUDA GPUs](../src/core/gpu/cuda/sort.h) or [oneDPL on SYCL GPUs](../src/core/gpu/sycl/sort.h).

The [runtime](../src/core/gpu/context.cpp) initializes Kokkos on the first simulation. Sequential Python calls share that runtime. An embedding application that initialized Kokkos retains responsibility for finalizing it. Loading a model for validation leaves the device untouched. The existing CUDA-prefixed diagnostic records keep their format for analysis scripts.

## Where to change the code

The unified [source root](../src) puts the [configuration schemas](../src/schema), [C++ engine](../src/core), [generated C++ headers](../src/generated/cpp/physicell_api) and [Python packages](../src/python) side by side. Start with the [configuration path](#why-flatbuffers) for a new input or the [C++20 contracts and lint rules](#extending-the-contracts) for a new mechanism.

The source tree groups simulated systems under [simulation](../src/core/simulation).
[I/O](../src/core/io) owns shared readers and file formats.
[GPU](../src/core/gpu) owns backend operations.

Start in [intracellular](../src/core/simulation/intracellular) for reaction inputs, model
records, packing, device calculations, pool state and population dispatch.
Start in [mechanics](../src/core/simulation/mechanics) for contact forces, motion, plate
behavior and the population passes that assemble pair views.
Shared timestep ordering, slot lifecycle and volume storage live in
[simulation/population](../src/core/simulation/population). Include checks
enforce the dependency direction within each mechanism.

The [field module](../src/core/simulation/field) keeps host data, input, packing,
and device solvers together. The [run controller](../src/core/simulation/run/run.cpp) coordinates execution,
scheduled insertions and output. [Population assembly](../src/core/simulation/population/setup)
owns host-side cell generation and preparation for device allocation.
Packers live with their owners. Intracellular setup builds the composed
molecular program, and field setup builds the resident field inputs.

The table below connects each configuration reader and packing step to its cell-level behavior, shared operations and population pass.

| Task | Start here |
| --- | --- |
| Add a run or domain option | [Run settings parser](../src/core/simulation/run/input/settings.cpp). |
| Change cell type settings or inheritance | [Cell definition parser](../src/core/simulation/cell/input/parse_cell_definitions.cpp) and the cycle, mechanics, and process parsers it calls. The [cell definition types and lookups](../src/core/simulation/cell/model/cell_definitions.h) live with the model. |
| Change starting cells, positions, or distributions | [Initial tissue configuration](../src/core/simulation/population/input/initial_tissue.cpp) and the [cell CSV reader](../src/core/io/input/initial_cell_csv.cpp) read the inputs. [Population initialization](../src/core/simulation/population/setup/initial_tissue.cpp) generates cells and applies the distributions. |
| Change a cell behavior rule | [Rule loader](../src/core/simulation/cell/input/rules/load.cpp) for inputs, [rule types](../src/core/simulation/cell/model/rules.h) for the model, [rule evaluation](../src/core/simulation/cell/rules/evaluate.h) for the Hill response, and [phenotype signal reads](../src/core/simulation/population/phenotype/interactions/rules.h) and [mechanics contact observations](../src/core/simulation/mechanics/population/contacts/rule_contacts.h). |
| Change initial field values, substrates, or the voxel mesh | [Host field](../src/core/simulation/field/host/microenvironment.cpp) and [mesh](../src/core/simulation/field/host/mesh.cpp). [Resident field setup](../src/core/simulation/field/setup/pack.cpp) packs coefficients and uploads the initial concentrations. |
| Change field updates | [Diffusion](../src/core/simulation/field/device/diffusion/advance.cpp) for diffusion and decay. [Population transport](../src/core/simulation/population/transport/advance.cpp) orders [secretion and linear uptake](../src/core/simulation/population/transport/supply/secretion.h), [metabolic exchange](../src/core/simulation/population/transport/membrane/exchange.cpp), and the resulting readout updates. [Vascular supply preparation](../src/core/simulation/field/host/vascular_supply.cpp) converts vessel geometry and permeability to per-voxel exchange. |
| Change saturable nutrient uptake | [Cell configuration](../src/core/simulation/cell/input/metabolism/read.cpp) reads kinetics. [Model preparation](../src/core/simulation/cell/metabolism/setup/pack.cpp) resolves units and active substrates. [Cell demand and voxel balance](../src/core/simulation/cell/metabolism/oxidation.h) define the equations. |
| Change live cell state or the order of updates | [Device state](../src/core/simulation/population/state.h) for resident buffers and kernel views. Feature views own their transitions in focused headers: [ATP production rate](../src/core/simulation/population/phenotype/metabolism/atp.h), [buffer readout](../src/core/simulation/population/phenotype/metabolism/buffer.h), [biosynthesis allocation](../src/core/simulation/population/phenotype/metabolism/biosynthesis.h), [oxygen-coupled oxidation](../src/core/simulation/population/phenotype/metabolism/oxidation.h), [conserved carbon-entry network](../src/core/simulation/population/phenotype/metabolism/carbon_entry.h), and [temporal adaptation](../src/core/simulation/mechanics/state/temporal.h). [Timestep](../src/core/simulation/population/timestep.cpp) schedules field, phenotype, and mechanics work. |
| Change what a cell inherits or retains when it moves | [Lifecycle](../src/core/simulation/population/lifecycle/commit.cpp) orders the transitions. [Hypoxia memory](../src/core/simulation/population/phenotype/metabolism/hypoxia.h) follows the cell. [Temporal adaptation](../src/core/simulation/mechanics/state/temporal.h) seeds from the destination type, copies to both daughters before division type changes, preserves on relocation, resets on type change, freezes on death and restores from checkpoints. [Intracellular pools](../src/core/simulation/intracellular/state/membrane.h) split on division and move intact on relocation. [Lineage](../src/core/simulation/population/lifecycle/lineage/events.h) records births and losses by stable ID. |
| Change how cells join or leave the population | [Seeding](../src/core/simulation/population/lifecycle/seeding/initialize.cpp) for initial cells and insertion kernels. [Insertion schedule](../src/core/simulation/run/insertion_schedule.cpp) for loading batches and choosing when they run. [Lifecycle](../src/core/simulation/population/lifecycle/commit.h) for division, removal and compaction. |
| Change how cells move between voxels | [Bin membership](../src/core/simulation/spatial/bin_membership.h) updates voxel IDs and maintains the ordered lists of cells in each mechanics voxel. |
| Change cell attachments or attack links | [Springs](../src/core/simulation/mechanics/population/springs/links.h) for attachment, detachment and forces. [Attack graph](../src/core/simulation/mechanics/population/attacks/graph.h) for incoming and outgoing links. |
| Change peer memory or how work is split across GPUs | [Device group](../src/core/gpu/multi_gpu/device_group.h) for dispatch and synchronization. |
| Change how cells are grouped and moved between devices | [Voxel sort](../src/core/simulation/spatial/voxel_sort.h) and [row exchange](../src/core/simulation/spatial/row_exchange.h) partition population work. |
| Change saved results or restart state | [Snapshot output](../src/core/io/snapshot/snapshot.h) for results. [Run checkpoint code](../src/core/simulation/run/run.cpp) and [device checkpoint transfer](../src/core/simulation/population/output/restart/checkpoint.cpp) for restart. |

## Why FlatBuffers

The configuration API has one source of truth in [`src/schema/*.fbs`](../src/schema/README.md), rooted at [`model.fbs`](../src/schema/model.fbs). We chose FlatBuffers over Protobuf to avoid linking the C++ engine against libprotobuf and Abseil. FlatBuffers uses a [vendored header-only runtime](../third_party/flatbuffers/include). Generating the C++ configuration structs alongside the Python classes lets contributors add a field once and maintain the same spelling, type and presence rules across both readers.

1. **Python input.** The [adapter](../src/python/physicell/messages.py) exposes editable YAML keys on the model’s live configuration record. For example, `overall.max_time` and `model.to_object().overall.maxTime` refer to the same value. Python supplies a convenient interface for analysts. The [native binding](../src/core/python_module.cpp) receives packed bytes.
2. **Host input.** The [binary reader](../src/core/io/input/model_config.cpp) verifies and unpacks those bytes. The CLI [YAML reader](../src/core/io/input/yaml_config.cpp) uses generated visitors and works independently of Python. Both paths produce the generated C++ object `physicell_api::ModelT`.
3. **Model preparation.** C++ resolves inheritance, checks cross-references and packs typed parameters for the device. Preserve the difference between a missing value and an explicit zero, false or empty list. For example, a child inherits omitted metabolism and clears inherited uptake with an explicit empty `uptake: []` entry under `metabolism`. Kernels consume resolved records. Checkpoints have a separate format.

Append optional fields in wire order, run `make flatbuffers` and review both generated trees together. Follow the [schema checks](../src/schema/README.md#schema-checks) for fixtures and compatibility. A schema round trip checks that values survive conversion. Test the resulting behavior separately.

## Kokkos source layout

[Simulation code](../src/core/simulation) owns cell behavior, field calculations and the order of a timestep. Device passes call Kokkos directly. Make assigns host model preparation and device passes to separate source lists. [GPU infrastructure](../src/core/gpu) owns execution spaces, transfers and peer coordination. Code in `src/core/gpu` must compile without simulation headers. The [native boundary checks](../tools/architecture/boundaries.h) check includes and vendor-specific operations in CI.

- [Spatial algorithms](../src/core/simulation/spatial) choose the voxel partitions and which cell properties to send to each GPU. [Row exchange](../src/core/simulation/spatial/row_exchange.h) packs those properties. [Device dispatch](../src/core/gpu/multi_gpu/device_group.h) only needs the work range and participating devices.
- The [build](../Makefile) selects one native backend, [CUDA](../src/core/gpu/cuda) or [SYCL](../src/core/gpu/sycl). Both compile the same simulation sources. Each implements its own queue events, stable sorting, system-scope atomics and virtual memory operations.
- The host compiler builds model setup and reference tests without Kokkos. [`PC_HOST_DEVICE`](../src/core/gpu/host_device.h) marks numerical helpers shared between those builds and the device kernels. The Makefile selects the device compiler by target, so both sets of sources use `.cpp` and `.h`.

When a phase runs across GPUs, `device_group::dispatch` calls the launcher once per participating device with its execution space, first block and block count. Pass that space to the Kokkos policy or sorting operation. Constructing a default execution space inside the callback would send work back to the primary device. [Voxel sorting](../src/core/simulation/spatial/voxel_sort.h) shows both steps. Each device sorts its own partition, then the primary waits for all partitions before the next phase.

The [field](../src/core/simulation/field/device.h) and [population](../src/core/simulation/population/api.h) interfaces expose owning handles with custom deleters. The [population setup](../src/core/simulation/population/setup_data.h) and [snapshot payload](../src/core/simulation/population/snapshot.h) have separate headers. The host uses those interfaces and [context operations](../src/core/gpu/context.h) without including GPU toolkit headers. Make compiles [population setup](../src/core/simulation/population/setup.cpp), the [timestep phases](../src/core/simulation/population/timestep.cpp), spatial indexing and output as separate objects. Independent files can compile in parallel. The component tests and simulator use the same compiled field kernels. The build tracks headers for each object, so editing the diffusion source recompiles that file and relinks its callers.

- [Field](../src/core/simulation/field/device) owns device field storage and the diffusion sweeps. Each lane solves one line in increasing, then decreasing coordinate order. For FP32 lines of 16 through 128 voxels, a Kokkos team keeps up to 32 lines and both coefficient arrays in shared memory across the two passes. Other lengths and FP64 use streaming sweeps. The solver reapplies fixed faces between axes.
- [Cell](../src/core/simulation/cell) holds numerical functions for phenotype and
  rules. [Intracellular device code](../src/core/simulation/intracellular/device) handles
  reactions and allocation. [Mechanics](../src/core/simulation/mechanics) holds contact
  traversal, forces, plate behavior and motion.
- [Population setup](../src/core/simulation/population/setup.cpp) owns the configuration and allocation sequence. [Column planning](../src/core/simulation/population/storage/column_setup.h) checks seed overrides, rules and optional behaviors. [Profile selection](../src/core/simulation/population/storage/profiles/setup.h) checks whether a phase uniquely determines its coefficients. Conflicting histories, transformations and asymmetric division keep per-slot references.
- [Resident state](../src/core/simulation/population/state.h) owns device buffers. Each kernel receives a non-owning view. A [move-only buffer](../src/core/gpu/device_buffer.h) owns a Kokkos View or a striped peer allocation. Replacing scratch storage discards its previous contents.
- [Population](../src/core/simulation/population) coordinates a timestep. [Storage](../src/core/simulation/population/storage) manages cell columns, [phenotype](../src/core/simulation/population/phenotype) evaluates cell behavior and rules, and [mechanics](../src/core/simulation/mechanics/population) computes forces and interactions. [Output](../src/core/simulation/population/output) captures device state for snapshots, diagnostics and checkpoints.
- [Lifecycle](../src/core/simulation/population/lifecycle/commit.h) reserves IDs for independent births in dense parent order. Removal fills holes from the old tail in parallel, following the same permutation as sequential swap removal. When a cell changes slots, [bin membership](../src/core/simulation/spatial/bin_membership.h) and [spring links](../src/core/simulation/mechanics/population/springs/links.h) preserve its relationships.
- [Test adapters](../tests/cpp/components) run isolated batches on any Kokkos backend or the independent host reference. Only the test targets link them.

## Numerics and precision

Both builds share the [scalar type](../src/core/simulation/precision.h), launch sequence and model parser. The host parses coefficients in double precision. Concentrations adopt the build precision when the host packs them. The global schedule and the domain origin remain double. Reference comparisons accumulate mass in double precision.

| Device state | FP32 bytes | FP64 bytes |
| --- | ---: | ---: |
| Core cell, including the lifetime ID | 40 | 64 |
| Position and two voxel indexes | 20 | 32 |
| Volume components | 16 | 32 |
| One optional direction | 12 | 24 |
| One optional mutable rate | 4 | 8 |
| One optional temporal adaptation value | 4 | 8 |
| Spatial position or intermediate velocity | 12 | 24 |
| Pair geometry input | 8 | 16 |
| One field value | 4 | 8 |

These sizes describe individual records. Capacity planning also needs bin indexes, fields, optional features, sort scratch, pending readers and memory used by the GPU runtime.

### Position and grid arithmetic

In FP32, [coordinates](../src/core/simulation/coordinates.h) are signed 32-bit tick counts relative to a per-axis center. One tick is 0.00001 µm. The most negative value is reserved for overflow. The maximum usable extent per axis is about 42.95 mm. An import outside the physical domain remains outside if representable. Larger domains or unrepresentable coordinates require FP64.

Relative displacements round to ticks before addition. Differences widen to signed 64 bits before conversion to a force input. Very small displacements can round to zero. [Grid lookup](../src/core/simulation/motion_grid.h) uses integer division for tick-aligned spacing and accounts for both closed endpoints. FP64 retains floating-point coordinates. Saved FP32 positions are absolute values and can lose small movements at large offsets.

### Field, rules and randomness

- Diffusion sweeps X, Y, and, in 3D, Z. The solver divides decay across the active axes. The primary GPU applies fixed concentrations before each sweep and after cell exchange. At an edge or corner, the last enabled face in `xmin`, `xmax`, `ymin`, `ymax`, `zmin`, `zmax` order wins for that substrate. Models without fixed faces use the zero-flux sweeps. The [FP32 Thomas solve](../src/core/simulation/field/device/diffusion/thomas.h) normalizes eliminated rows so equal neighbors stay equal without decay. The FP64 reference uses the direct recurrence.
- [Linear uptake](../src/core/simulation/field/device/boundary/exchange.h) applies small implicit changes as increments in FP32. Cells sharing a voxel update it in row order.
- [Metabolic exchange](../src/core/simulation/population/transport/membrane/exchange.cpp) uses the same voxel membership after linear exchange. One work item sums living cells' demands for a nutrient in a voxel and scales them together when supply runs out. All uptake kernels precede release so that a producer uses its allocated glucose and field order cannot affect consumption of new lactate. The next phenotype pass can read those rates through [cell rules](../src/core/simulation/population/phenotype/interactions/rules.h). Each active uptake or release stores one real per cell slot. Kinetics and yields are shared by cell type. With no metabolic inputs the engine skips the kernels, rate storage and output columns.
- The [Hill evaluator](../src/core/simulation/cell/rules/evaluate.h) bounds large exponents. The [random stream](../src/core/simulation/mechanics/motion/directions.h) is keyed by seed, event epoch, cell ID, purpose and draw. FP32 uses 24 random bits for continuous draws and 32-bit thresholds for events. The same seed does not guarantee the same trajectory across precisions. Temporal chemotaxis reuses the motility purpose and draw-0 event test with draws 1 and 2 for direction; it evaluates `1 - exp(-r * dt)` with `r = exp(-clamp(α * s, -30, 30)) / τ_run`, while legacy motility keeps its first-order `dt / τ_run` hazard. Disabled temporal mode performs no temporal draws and leaves the legacy path bit-compatible.
- [Validation](validation.md) distinguishes exact invariants, bounded numerical differences and population statistics.

## One simulation across GPUs

`--gpus N` selects the first N devices visible to the executable. The default is one. An embedded run can set `Run_Options::devices`. It keeps the caller's current GPU as primary and adds other visible devices in ordinal order.

The [device group](../src/core/gpu/multi_gpu/device_group.cpp) verifies virtual memory support, all-pairs peer access and native peer atomics. It maps large columns to contiguous addresses backed by equal, page-aligned pieces of GPU memory. Small tables and control data live on the primary. See NVIDIA’s [virtual memory management API](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html).

Each dispatch callback receives the selected Kokkos execution space, the first block and the block count. It passes that space to the kernel or sort. [Phenotype staging](../src/core/simulation/population/phenotype/phenotype_dispatch.h) partitions the same space into queues for overlapping transfers.

The [launcher](../src/core/gpu/multi_gpu/device_group.h) divides independent blocks and joins the participating execution spaces with [CUDA events](../src/core/gpu/cuda/events.h) or [SYCL events](../src/core/gpu/sycl/events.h). A diffusion thread still owns a complete line through the field, even when it crosses a memory boundary. A secretion update owns a voxel and substrate pair. The primary commits births, removals, general cell interactions and automated springs. Concurrent proposals use system-scope atomics.

The [attack graph](../src/core/simulation/mechanics/population/attacks/graph.h) indexes attackers by target. Removal and slot relocation visit the attacks on that cell. Ending an attack updates its spring during the serial commit. Only attack-enabled models allocate the index.

An edge can persist for several reasons. Ending an attack releases its ownership while automatic adhesion can keep the same spring. Only models with multiple spring owners allocate ownership flags. Attack-only interactions batch damage by target and preserve actor ID order within each target. Models with ingestion or fusion use the ordered interaction commit because an earlier actor can remove a later one.

Fixed faces use the launcher’s primary scope between joined sweeps. Scheduled insertion also uses primary scope. The population backs the new rows, initializes them, appends any linked-bin entries in row order, and then publishes the new cell count. Both phases can write mapped pages on peers. The next transport step rebuilds its index using the new count.

### Scheduling small phases

The [field allocator](../src/core/simulation/field/device/boundary/transfer.cpp) keeps fields with fewer than 1,048,576 values per selected GPU on the primary device. It also runs the diffusion sweeps there. The [sort](../src/core/simulation/spatial/voxel_sort.h) uses a single stable sort below 1,048,576 scheduled rows per GPU. Secretion can run on the primary when both the field and sort are local.

After compaction, [cell updates](../src/core/simulation/population/state.h) run on the primary when the scheduled prefix fits its share of the reserved rows and contains fewer than 1,048,576 rows. Larger updates use the group. These choices preserve timesteps, voxel sizes, force laws and event ordering.

For large populations the [voxel sort](../src/core/simulation/spatial/voxel_sort.h) groups rows by contiguous voxel ranges. Prefix sums over source warps and lane ranks preserve row order within each voxel. During that scan the source slot is the thread index. Its distributed row buffer holds the counts until the scatter completes. The host reads one range start per GPU. Each GPU then runs a stable local sort. Uneven occupancy can leave a GPU with an empty range or more work than its peers.

The [row exchange](../src/core/simulation/spatial/row_exchange.h) sends the inputs needed for that local permutation. Force evaluation follows spatial rank and [movement](../src/core/simulation/spatial/spatial_forces.h) updates dense rows. A cell moving across a partition changes its work assignment at the next rebuild. Its slot stays in place until compaction. IDs, random streams, and both ends of an attachment remain in a shared index space.

### Spatial forces and movement

Spatial mechanics evaluates neighbors in bin order. A separate [movement kernel](../src/core/simulation/spatial/spatial_forces.h) writes consecutive cell rows so that nearby GPU threads update nearby addresses. The intermediate velocity buffer costs 12 bytes per FP32 slot or 24 bytes per FP64 slot.

Multiple GPUs use that buffer for every spatial pass. On one GPU, [FP32 setup](../src/core/simulation/mechanics/population/mechanics_setup.h) subtracts unbacked cell pages from available VRAM and spends at most half the remainder on the buffer. If the budget is too small or allocation fails, the engine warns and fuses movement with forces. Single-GPU FP64 uses fused movement.

Between mechanics passes the same buffer can hold [secretion inputs](../src/core/simulation/population/transport/supply/secretion.h) in diffusion voxel order. A phenotype or mechanics update invalidates the cached volume, type and live status. A single GPU skips filling the cache when the current step would immediately invalidate it. Mutable rates still come from the owning cell. Contact capture retains its own pre-move geometry.

The engine precomputes finite force strengths for each pair of cell types. In FP32, the [neighbor loop](../src/core/simulation/mechanics/contact/forces.h) can reject a pair if the largest separation along any axis exceeds the cell's extent plus the other voxel's maximum extent. Each extent includes both the cell radius and the adhesion reach. The remaining neighbors keep their original traversal order and full 3D distance test.

## Timestep and snapshots

1. The engine initializes the field and resident cells. When full saves are enabled, it writes the `initial` snapshot at time zero.
2. The engine advances through `overall.max_time`. Due cell batches are inserted at the start of a step. Diffusion runs next. Two half steps of extracellular chemistry bracket secretion and metabolic exchange. Fixed field faces are restored before ATP, biosynthesis, buffer and hypoxia updates. Intracellular chemistry then takes `substeps` equal intervals per diffusion step (default 1, range 1–1024). These intervals do not repeat transport. When due, phenotype and its population changes run before mechanics.
3. Phenotype and mechanics both run on the first step with their configured intervals. On later steps, a phase runs when the elapsed time since its last update exceeds its configured interval minus half a diffusion step. The phase receives the elapsed time. Movement uses the current and previous mechanics intervals to integrate velocity.
4. The engine advances the clock by one diffusion step. With full saves enabled, it subtracts that step from the time until the next snapshot. When the remainder is less than half a diffusion step, it writes a numbered snapshot such as `output00000001` and adds one save interval to the remainder.
5. When the loop ends, the engine waits for pending GPU work and writes the `final` snapshot if full saves are enabled. It then reports final time and cell count. The reported time is the clock after the last step.

For large populations with independent births or removals, the host reads the device control record after phenotype commits. It rounds the live prefix up to a block of 128 threads for subsequent launches and index sorts. Storage strides and the allocation limit stay fixed. Ordered interactions, small models and fixed populations retain capacity-sized dispatch.

Temporal chemotaxis advances adaptation only in `resident_update_motility` during mechanics, for living, movable, in-domain motile cells, even when no redraw occurs. `resident_update_motility` writes the next adaptation after `compute_motility` whether or not the velocity was redrawn. Dead cells freeze adaptation, and non-mechanics phases consume no temporal draws. The same pass samples the current concentration and uses the pre-update adaptation for the tumble signal. Temporal mode emits no snapshot observation columns; `capture_resident_cells` retains an internal `temporal_adaptation` readout only, and disabled runs allocate no adaptation column.

The engine captures one snapshot at a time. For compact snapshots with shared profiles, up to 2,097,152 rows can drain in the background. Above that count the [cell writer](../src/core/io/snapshot/snapshot_projection.cpp) alternates two batches of 131,072 rows. The simulation waits for those rows to leave the GPU and for the cell file to close. A background worker handles the remaining payloads and publishes the manifest last. The next capture and successful exit both wait for that worker. Initial snapshots with per-cell import overrides are written inline during setup.

The [snapshot capture code](../src/core/simulation/population/output/capture/snapshot.cpp) projects dense values and identifies shared profiles. Matching a hash is insufficient. Each candidate must have the same underlying values, including the sign bit of zeros. Variable volume histories can use a separate dense projection. The writer stores cell and field matrices directly in the selected precision. Some derived quantities such as volume-based radii are evaluated in double precision before packing. The [format guide](user-guide.md#file-layouts) covers fields, cell profiles, contact graphs and the legacy option.

### Resources and sampling times

| Phase | Supply and consumers | Result available |
| --- | --- | --- |
| Metabolic exchange | Direct uptake shares voxel supply. Membrane exchange solves transport and intracellular consumption together. Glycolysis and conversions use realized uptake or membrane consumption in fmol/min and the opening hypoxia memory. | Released products enter the field after ordinary uptake. A subsequent uptake pass can use them. |
| Carbon entry and oxidation | Carbon entry withdraws in order and can reuse earlier products. Oxidation then couples intracellular substrate to remaining extracellular oxygen. | Oxidation publishes its own consumption and release. Preparation rejects conversions and glycolysis that require that consumption earlier in the same step. Rules can observe oxidation release. Only glycolytic lactate and conversion products qualify for lactate accounting. ATP coupling with a positive glycolytic yield requires glycolysis. |
| Intracellular substep | Rates read opening pools and occupancy. Coupled ATP reserves maintenance and translation reserves capacity by priority. Reactions compete for opening reactants. | Commit closes the carrier budget and adds products once. Ordinary reactions can use those products on the next substep. Replication can withdraw them immediately after commit. Chromatin advances after replication. Repair funds shared enzyme demand before carriers. |
| Phenotype and mechanics | Due phenotype rules can read this step's metabolic rates. Chemistry reads the latest stored pressure, which may come from an earlier mechanics update. | Pressure consumers require storage even with snapshots off. Extrusion, replication forks and intrinsic apoptosis can emit events on diffusion-only steps, so the host checks for events on those steps too. |

Native validation reports the [allocation policy](../src/core/simulation/intracellular/setup/allocation.h) by type in `Chemistry layout`. Consumer order follows packed reaction order and reactant numbers are local species indices. Ordinary reactions use one proportional pass. Translation, counted reactions and consumers of the configured energy or amino acid pools use iterative redistribution, including competitors linked transitively by shared reactants. In a mixed profile the proportional requests settle once before redistribution. A product, driver or regulator alone does not link two budgets.

This changes earlier mixed runs where enabling synthesis or counting redistributed unrelated resources. With two unit requests for A, one also requiring B, opening supplies of 1 and 0.1 fmol give the joint reaction 0.1 fmol and the A-only reaction 0.5 fmol. If the reactions participate in redistribution, the A-only reaction gets 0.9 fmol.

[Resident chromatin](../src/core/simulation/intracellular/state/chromatin.h) preserves dimensionless reversible and persistent occupancy through division and resets first-pass coverage for the new round. Relocation and restart preserve all three values. Type changes retain common locus names, clear retired names and seed new names from the destination. [Snapshot declarations](../src/core/io/snapshot/observations.h) pair labels with accessors for metabolic fluxes, hypoxia memory and occupancy. Accessible occupancy is derived. Coverage stays in the checkpoint.

### Extending the contracts

As mechanisms accumulate, each one should own its state transitions. Shared phases specify when to run them. For example, division and relocation both move cell data, but only division partitions an intracellular amount. Keeping that distinction in the owner lets a new mechanism use the existing schedule without adding its equations to every shared caller.

The compiler and repository checks enforce complementary parts of this design.

- [C++20 concepts](../src/core/simulation/contracts/binding.h) and `static_assert` check the types a binder accepts and returns. [Compile-time tests](../tests/cpp/test_contracts.cpp) cover the contracts.
- [Architecture checks](../tools/architecture) inspect includes, registrations and call sites across files. The [Python API checker](../tools/validation/check_python_api.py) and [pytest collection checks](../tests/python/conftest.py) cover authoring and validation tests.
- The legacy exception ledger reached zero entries and was deleted. PC601 runs before each native checker mode. Fix violations in the owning code and add a [checker regression](../tests/cpp/test_architecture.cpp) when extending a rule.

The [native checker](../tools/architecture/check.cpp) reads source tokens and include paths without expanding macros or loading a GPU SDK. It checks local alias chains and named call sites. It cannot infer arbitrary pointer provenance across functions. Keep write access private and use the [C++20 contracts](../src/core/simulation/contracts) for type, layout and ownership guarantees. Only `prepared_columns` can assign the complete resident view after binding and importing locations. The compiler rejects duplicate chemistry members and duplicate observation families.

Run `make check-boundaries` when adding a system. It checks the package structure, runs both schema readers and verifies that pytest collects both paths for model validation. Run `make check-native-contracts` with the native toolchain to execute those validation cases. CI also checks source registration with `make check-includes BACKEND=sycl`.

| Rule | What to do |
| --- | --- |
| PC001 | Mark model validation tests `@pytest.mark.native` and call `validate_input(model)` for both YAML and FlatBuffers. |
| PC002 | Append optional [schema fields](../src/schema/README.md#schema-checks), regenerate both bindings and supply a model that exercises each new field. |
| PC003 | Supply nonzero kinetic defaults in experiment inputs. |
| PC203 | Keep the existing timestep and transport phases in order, with one call per phase. |
| PC301 | Use typed `physicell` records and test public composition functions. |
| PC302 | Read, write and run models through `Model`. |
| PC401 | Give new persistent cell data a separate `resident_*` owner. |
| PC402 | Delegate each change, checkpoint and snapshot to that owner. |
| PC403 | Register snapshot column names, units and values together in [observations.h](../src/core/io/snapshot/observations.h). |
| PC501 | Respect include boundaries. Keep vendor GPU APIs behind `gpu/` throughout `src/core` and configuration on the host. |
| PC502 | Keep file and console I/O out of device code. |
| PC503 | Use portable device math and `cell_slot` for cell indices. |
| PC601 | Keep the retired `scripts/architecture_legacy.json` and any `architecture_legacy.json` under `tools/` absent, even when empty. |
| PC701 | Put each schema directly in `src/schema/` and include it from `model.fbs` or a schema it includes. |
| PC702 | List each core C++ source once in the right host or device list in [the root Makefile](../Makefile). |
| PC703 | Allow only `examples/<example>/model.py` beside `model.yaml`. Reject all other Python scripts and all notebooks under `examples/`. The Python API checker also uses PC703 for YAML source models and binary `model.bin` artifacts. |
| PC704 | Register C++ tests under `tests/cpp/` in [the root Makefile](../Makefile). |
| PC705–PC708 | Check schema spelling, typed numerics, wrapper removal and collection contracts. |
| PC709–PC710 | Check canonical identifiers, resolved references and current configuration vocabulary. |
| PC711 | Require typed Python records, ordered mappings and independent builders. |
| PC712 | Author sparse relationship updates relative to inherited values, including affinity overrides. |
| PC713 | Use native number and boolean literals. In example YAML, write mappings and lists in block form. Keep numeric coordinate and range vectors on one line. Use `{}` or `[]` when the input requires an explicitly empty collection. Omit proven redundant defaults, secretion targets, inactive blocks, face settings and sequential IDs. |
| PC714 | Use a declarative lattice when it exactly reproduces the authored rows and their order. |
| PC715 | Put typed entries directly in `rules` and external CBHG v3 CSV entries in `rule_files`. |
| PC716 | Share repeated complete cell trait blocks through a profile or parent. |

`make check-config-examples` applies the C++ checks to YAML and uses Python's standard library AST to check Python source conventions. `make check-example-pairs` builds each Python model, runs the shared identifier, vocabulary and compactness checks on its configuration, and compares its bytes with YAML.

For example, an immune system can prepare inputs in `simulation/immune/input/` and `setup/`, run local equations in `device/` and schedule kernels in `population/`. These directory names apply across systems. Keep Python composition functions on generated records. [Model](../src/python/physicell/model.py) handles YAML and binary output, [messages.py](../src/python/physicell/messages.py) translates field names and [runner.py](../src/python/physicell/runner.py) selects the backend.

Follow [carbon entry](../src/core/simulation/population/storage/carbon_entry.h) for parameters or [chromatin](../src/core/simulation/intracellular/storage/chromatin.h) for persistent rows. Use the same member name across the four parts.

1. Pack resolved records and column names in `foo_program`. Keep host pointers and owning containers out of uploaded records.
2. Put `foo_storage<> foo;` in `gpu_resident_cells`. It owns device buffers and any names needed after setup.
3. Check [`ParameterBinding` or `PersistentBinding`](../src/core/simulation/contracts/binding.h) with `static_assert` in `storage/column_setup.h`. Assign `view.foo = foo_binding<>::bind(...)`. Reject partial programs before upload, return an empty view when disabled and allocate mutable rows through the population columns.
4. Pass `resident_foo` by value. It borrows the buffers and owns any row transitions. Parameter-only views need no row callbacks.

[Temporal adaptation](../src/core/simulation/mechanics/state/temporal.h) follows the same pattern with a dedicated single-writer owner: [storage and binding](../src/core/simulation/mechanics/storage/temporal.h) allocate one precision-sized value per slot only when a type enables temporal chemotaxis, and [shared math](../src/core/simulation/mechanics/motion/temporal.h) is `PC_HOST_DEVICE`. Seeding and scheduled insertion use the destination type's `initial_adaptation`; division inherits to parent and daughter before any daughter type change; relocation preserves; type change resets to destination defaults; death freezes and removal drops the value; checkpoint saves and restores the column when enabled. The owner declares a checkpoint method and a snapshot capture method, but temporal adaptation is not registered in [snapshot observations](../src/core/io/snapshot/observations.h), so it adds no snapshot columns. It is separate from `kinematics.orientation`: orientation is a saved orientation/division-polarity vector, while adaptation is a scalar temporal state that never reuses that column.

Use `tables_enabled` when every table is required together. For optional tables, validate the dimensions and referenced ranges in the resolved program before allocating or uploading. For example, [membrane parameters](../src/core/simulation/population/storage/exchange.h) can describe passive transport with no carriers. Every nonempty carrier range must fit the carrier table. Check regulator ranges independently of carrier and metabolic tables.

[Substrate profiles](../src/core/simulation/population/storage/profiles/rate_writer.h) index type defaults and imported exchange overrides. Secretion owns only writable columns. It falls back to the live type default or zero after death. Preserve at least eight secretion positions before death rates in an archive. Keep internalized substrate totals in field units separate from membrane amounts in fmol and chemical species pools. The [observation plan](../src/core/io/snapshot/observations/exchange.h) converts membrane amounts to mM using cell volume.

The ATP owner stores validity and projects six rates from realized fluxes. [ATP staging](../src/core/simulation/population/output/capture/atp_projection.h) processes bounded batches for snapshots and restart. Feature owners choose eligibility, source and shape. Output adapters may launch the projection and [transfer equal-length typed spans](../src/core/simulation/population/output/transfer.h). Keep archive column transfers inside owner checkpoint methods. Indexed domain reads such as `secretion.column(s)` borrow a column without serializing it.

PC401 checks column allocations across the simulation, including [population setup](../src/core/simulation/population/setup.cpp). Allocate feature rows in the verified binder. Core layout builders can assemble one element per slot for matching typed fields. Keep writable pointers private. A caller can request a transition or a read-only observation. PC402 checks shared callers and the defining method for archive and queue operations. Use compile-time access tests alongside the source checks.

Host ownership describes who manages the lifetime. A queue or workspace can own device memory. Define a separate `*_storage` type by value in `gpu_resident_cells`, declare `using host_lifetime = population_queue;` or `population_workspace`, and assert `HostQueue` or `HostWorkspace` in `prepare_columns`. Both reserve backing storage. Drain the queue after producers complete or reset workspace contents before reuse. The population releases the backing buffers. These types require no resident member.

[Lineage](../src/core/simulation/population/lifecycle/lineage/events.h) seeds the stable ID as founder. Division increments the generation of both rows and records one parent and daughter pair. Relocation copies ancestry without recording an event. Type changes preserve ancestry, declared with `changes_type = false`. Only ancestry enters the checkpoint. The [event queue](../src/core/simulation/population/storage/lineage.h) supplies a bounded writer, checks overflow at drain and returns events in deterministic order. Drain before checkpoint so a restart starts with an empty queue.

When the parameters already live in a profile, use [column binding](../src/core/simulation/intracellular/storage/protein_synthesis.h). Resolve allocation requirements in a role-neutral domain header shared by initial capture and live setup. Assert `ColumnBinding<B, column_storage, cell_slot>` at setup. The binder borrows only the requested columns. The existing profile supplies the coefficients for each cell.

For intracellular state, choose by row shape and lifecycle. Keep the owner name, flags and snapshot type in the feature header so the setup and lifecycle checks can follow each member.

| Shape | Shared implementation | What the owner still decides |
| --- | --- | --- |
| One optional record per slot | [`optional_column`](../src/core/simulation/intracellular/state/column.h) and [`column_binding<View>`](../src/core/simulation/contracts/slot_column.h) | Mitosis, DNA damage, checkpoints, apoptosis, membrane contacts and the fork owners define renewal, splitting and retention. Replication forks also validate and retain profiles. |
| Runtime number of elements per slot | `column_matrix` and [`named_columns_binding`](../src/core/simulation/intracellular/storage/chemistry.h) for named pools and fluxes | Pools partition amounts in fmol. Fluxes split extent in fmol and clear daughter rates in fmol/min. Production variation uses the matrix with its own target metadata and archive width. |
| Multiple buffers, parameters or separate address spaces | A dedicated view and binder | Examples include replication roundoff, protein growth and maintenance, lesion routes, chromatin loci, packed cycle profiles and staged volumes. |
| Relationships, events and scratch memory | Relationship, history, queue and workspace contracts | Graphs repair neighbors, contact history rotates, lineage emits events and Voronoi geometry expires after measurement. |

A single column contributes a format tag only when its snapshot declares `format` and `label`. Relocation copies the full row. Always define division on the named owner, including when it clears a transient value. For example, rule inheritance clears daughter contacts while relocation preserves them.

Use [`member_scalars`](../src/core/io/snapshot/observations/scalars.h) for projected scalar fields with literal labels and units. Keep computed values, dynamic names, imported defaults, dense vectors and plate or sheet measurements in their observation families. The observation plan fixes their order.

[Volume](../src/core/simulation/population/storage/volume.h) uses `PlacementBinding` to split components at the first pinned host slot. A staged batch changes the borrowed component view while preserving global slots. Division partitions volume and targets before the daughter changes type. The nucleus count follows mitosis after genome partitioning. [Kinematics](../src/core/simulation/population/storage/kinematics.h) keeps previous velocity in the packed cell and binds optional columns separately. Imported orientations, generated orientations and daughter draws have distinct sources.

Both owners declare their seed, packed and captured record types. Their captures run in `resident_read_cells` so representative records use the selected population slot. Their checkpoint segments interleave with profile and damage columns. Keep the segment order in `checkpoint_columns` synchronized with `CHECKPOINT_SEGMENTS` in the state checker.

[Protein synthesis](../src/core/simulation/intracellular/state/protein_synthesis.h) accumulates pending solid in µm³ during chemical commit. Division halves that amount and copies the dimensionless maintenance history. Relocation preserves both. Seed and insertion clear both. Type changes and failed divisions preserve them. Living cells apply pending solid once during volume update, including the update immediately before death onset. The checkpoint keeps the optional protein header between molecular lifetime and mitosis, with growth then maintenance payloads before chromatin.

Within the simulation, each role can include itself. Across roles, `input/` and `setup/` can use `model/`, and `storage/` can use `state/` and `device/`. These limits apply transitively. Only the subtree containing a `detail/` directory can include its headers directly.

For independent per-cell history, define a type such as `resident_immune` in a separate header under `simulation/immune/state/`. Add `resident_immune immune;` by value to `resident_view` in [state.h](../src/core/simulation/population/state.h). The checker finds new owners from these declarations. Keep the following calls in the shared files under `simulation/population/`.

| Call on the owner | Shared file |
| --- | --- |
| `foo_binding<>::bind` or `allocate` | `storage/column_setup.h` |
| `seed` | Once in `resident_seed_columns` in `storage/columns.h` for both initial cells and later insertions |
| `divide` or `inherit` | `lifecycle/division/daughter.h` |
| `relocate` | `lifecycle/removal/relocate.h` |
| `change_type` | `phenotype/cycle/type_change.h` unless the owner declares `changes_type = false` |
| `ingest` when provided | `resident_absorb` in `../mechanics/population/contacts/interactions.h` |
| `checkpoint` | `output/restart/checkpoint.cpp` |
| `capture` | `output/capture/snapshot.cpp` |

[Spring and attack graphs](../src/core/simulation/mechanics/population/relationships.h) use `RelationshipBinding`. Each graph seeds empty endpoints and owns disconnection and reference repair. [Linked removal](../src/core/simulation/population/lifecycle/removal/relocate.h) disconnects the deleted slot, removes its bin entry, repairs both graphs for the surviving tail, moves ordinary rows once and replaces the tail in its bin. Independent vacancies follow the removal index and move ordinary rows only. The spring checkpoint packs active targets followed by ownership masks when both mechanisms can share an edge. Attacks declare `rebuild_index = true` and reconstruct incoming lists from the restored outgoing targets.

[Contact history](../src/core/simulation/mechanics/population/contacts/history.h) uses `HistoryBinding`. Mechanics records the scheduled prefix for page retention and the actual population for graph traversal. History keeps IDs, contact counts and geometry until the next mechanics pass. It borrows pair data and the spatial index over that interval. Restart restores the scheduled prefix before mapping pages, then restores the previous population and geometry after the current cell columns. Capture reuses the radix buffers after profile selection. The [graph writer](../src/core/io/snapshot/snapshot_graphs.cpp) remaps historical neighbors to the current rows by stable ID.

[Adhesion, attachment limits and damage](../src/core/simulation/mechanics/population/contacts/parameters.h) own independent optional columns. A typed `seed_type` can carry the corresponding input in the packed seed or cell record. The [mechanics observations](../src/core/io/snapshot/observations/mechanics.h) use the resolved phenotype, captured overrides and rule rates. Attack time is accumulated in minutes on the target. Delivered damage belongs to the attacker. The arbitration workspace resets claims before mechanics proposals and retains no checkpoint state.

[Plate owners](../src/core/simulation/mechanics/state/plate.h) declare their initialization stage. The shared row initializer seeds attachment and clears extrusion. Loaded, generated and scheduled cells each place their footprint once after position is known. Sparse measurements update gap and attachment before the footprint uses measured area and local coating. Explicit traction wins over equilibrium traction. The initial host projection follows the same measurement order. Division applies the release policy before splitting the footprint and copies any remaining extrusion stroke. Relocation preserves all three rows. Checkpoints retain attachment, extrusion and footprint in that order.

The [sheet workspace](../src/core/simulation/mechanics/voronoi/workspace.h) reserves geometry and drag storage and applies the Voronoi law on the mechanics clock. A workspace with derived output declares its own `snapshot_type` and implements `reserve` and `apply`. The snapshot reconstructs geometry at save time because compaction can invalidate the previous step's slots. [Plate and sheet observations](../src/core/io/snapshot/observations/plate.h) use the captured rows. Position Z and half-height share the axial extent computed for each vertical row.

For typed capture, declare `using snapshot_type = immune_record;` on the owner and add `immune_record immune;` to `resident_snapshot`. PC401 discovers owner relationships and checks the record definition and member name.

The [observation plan](../src/core/io/snapshot/observations.h) defines the single ordered traversal shared by the bulk and logical row writers. Each descriptor supplies a lazy name, units, width, sharing policy and component accessor. Use `Snapshot_Schema` for frame metadata and `Snapshot_Row` for captured records, type defaults, phenotype and rule resolution. Projected rows index representatives when writing shared values. Dense positions and orientations follow physical slots. Supply independent [sentinels](../tests/cpp/test_snapshot_ids.cpp) for every component in two rows, including mandatory and disabled cases.

Compact output keeps dense components per cell. Shareable components can always use defaults. Projected components share for profiles and imported defaults, imported components share only for imported defaults, and shared volume additionally requires dense volume to be off. Legacy output materializes all columns. The checked bulk sink accepts only a complete remaining legacy label.

Register each chemistry owner in [chemistry_owners](../src/core/simulation/intracellular/state/owners.h) and supply a verified [binding](../src/core/simulation/intracellular/storage/chemistry.h) and a [Lifecycle fixture](../tests/cpp/test_checkpoint_archive.cpp). Per-cell owners declare `changes_type` and `retains_genome`. When a transition needs more than the slots, declare its `seed_input` or `division_input`. PC402 checks each delegation in its named function. Owners whose existing archive segments lack a separate format header declare `tagged_format = false`. Their checkpoint payload remains required.

The reaction tables use `ParameterBinding`. The removal ledger uses `AccountingBinding` for double-precision well totals. Neither has a row to split or relocate. Wash observations pass a separate accounting destination to the same inventory calculation. The host [chemistry workspace](../src/core/simulation/intracellular/storage/workspace.h) reuses a bounded allocation across batches.

At division, partition pools before computing the lesion carrier shares. Pass the mitotic partition to replication and use the same orientation draw for DNA damage, forks and lesions. Genome retention after failed division resets replication progress and roundoff while preserving the current lifetime. Replication roundoff precedes pool amounts in the archive.

Run `make check-resident` to exercise the shared lifecycle on the host with the backend compiler. Keep reaction creation in [Reaction_Builder](../src/core/simulation/intracellular/setup/reaction_builder.h) and release timing in the [producer table](../src/core/simulation/cell/metabolism/model/producers.h). Transport returns a move-only result carrying the population and timestep into chemistry. PC203 also checks the number, location and order of calls in each shared scheduler. Exercise allocation and release amounts in mechanism tests.

[Snapshot records](../src/core/simulation/population/snapshot_records.h) separate cell records, imported defaults, projections and field values. A physical slot selects an exact ID and a location. A profile index selects a representative record for shared observations. The projection range expires on advance, wash, scheduled insertion, restore and recapture. It has no checkpoint payload. Device transport records have checked dimensions, alignment and value semantics. Compact writers verify the ordered names and widths of dense observations against the imported, projected or dense-volume layout.

### Diagnostics

- `PHYSICELL_REPORT_PHASE_TIMES=1` reports startup, capture, writer waits and drain times. It also records per-device work, selected scratch allocations, the budget for growth and page usage. Device mapping totals exclude small tables, local scratch and the GPU context. Concurrent intervals can overlap.
- `BIOFVM_REPORT_TRANSFERS=1` counts field uploads and downloads. Cell transfers use separate paths.
- `PHYSICELL_REPORT_STATE=1` runs an extra [final check](../src/core/simulation/population/output/capture/observation.cpp) inside the simulation timer. It returns counts and state fingerprints. For timings, repeat with this flag unset.

## How storage is chosen

The engine stores common values by cell type and allocates mutable columns when cells can differ. It keeps frequently read state on the GPU. The model determines which optional columns exist, and capture settings determine which observations must survive the next update.

| Data | Storage rule |
| --- | --- |
| Identity, phase, movement, size, positions and voxel membership | Keep active state in device memory. |
| Rates, targets and feature-specific state | Use shared defaults until a rule or an event can change the value for an individual cell. |
| Spare cell slots | Reserve addresses and back rows as needed for eligible populations. |
| Observation columns and volume components | Use device memory by default. Explicit options allow pinned host memory. |
| Snapshots | Retain captured geometry until its last reader finishes. Stage large cell matrices in batches. |

On large growing runs, [GPU stripes](../src/core/gpu/multi_gpu/stripes.h) divide the initial population and spare rows separately across the devices. The matching mechanics and index buffers follow the same split. This keeps the occupied rows distributed when the reservation is much larger than the initial population. Physical ownership remains stable until a mapping is freed.

### Capacity and mechanics settings

Positions, velocities, total volumes, spatial indexes and concentrations stay on the selected GPUs. The [core cell record](../src/core/simulation/population/storage/cycle.h) contains the identity, phase, flags, radius, total volume, movement history and elapsed phase time. Other arrays hold positions and model-dependent values.

[Population execution](../src/core/simulation/population/storage/execution.h) keeps the device counters and launch scope separate from the phase clocks. The [schedule](../src/core/simulation/population/storage/schedule.h) rounds work to whole blocks within the backed prefix. [Spatial storage](../src/core/simulation/population/storage/spatial.h) owns bin links across steps. Removal reuses the radix keys as a reverse index after sorting finishes.

The [column allocator](../src/core/simulation/population/storage/column_storage.h) reserves a stable virtual address for each eligible column. On devices with virtual memory support, independent populations that can divide or die use this policy from 131,072 **total** slots up. The engine divides each address range into fixed GPU-owned regions. Only the occupied prefix and a margin need physical pages. Models with linked interactions, springs or attacks keep their full allocations. Sort buffers and grid storage keep their full allocations. Each writable rate has an independent column, so adding a second rate does not force allocation for every spare slot.

The GPU reserves IDs and counts daughters before their first write. At that synchronization point the host uses the count to back new rows. For populations that can only shrink, it reads the count after [vacancy filling](../src/core/simulation/population/lifecycle/commit.h). Pending removals and the last captured contact graph protect the old rows until their readers finish. [Snapshot projections](../src/core/simulation/population/output/capture/snapshot.cpp) are bounded by the captured count and expire on the next advance.

The allocator rounds up to a batch boundary and holds one extra batch, capped at capacity. A batch starts at 65,536 rows and grows with the reservation to limit the number of driver calls. Once two excess batches are free, the allocator returns complete unused mappings to their original GPUs. This leaves room for small population fluctuations and keeps live rows in place. The [CUDA virtual memory API](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html) requires each unmap to cover a complete mapping.

Reserving addresses does not guarantee that later growth will fit. After allocating scratch, startup warns if any GPU has less memory free than its share of the still unbacked columns.

`--host-columns on` places eligible observation columns in pinned host RAM. These include pressure, contact IDs and contact counts when captured, and orientation if the model has no polarized cell type. Mutable death-rate columns can also use host RAM. Mutable secretion columns stay on the GPU even when a death rate is stored on the host. The selected GPU still updates the cells. Mapped storage reserves the complete requested columns at startup. The phase log reports these bytes separately from mapped volume storage.

The [volume column](../src/core/simulation/population/storage/volume.h) holds the nuclear volume, fluid volume, nuclear solids and cytoplasmic solids for each cell.

By default mutable components stay in VRAM. An explicit `--host-volume-slots N` reserves the last N slots of that column in page-locked host memory. The host allocation is 16 × N bytes in FP32 or 32 × N bytes in FP64 for the whole process. Unoccupied slots need no per-step transfer. [Phenotype updates](../src/core/simulation/population/phenotype/phenotype_dispatch.h) use mapped memory for small tails and up to three copy buffers of 4 MiB (FP32) or 8 MiB (FP64) per participating GPU for large ones. The device joins those streams before applying population changes. Division, compaction, interactions and readback address the same column by global slot. The GPU still performs all model calculations.

### Cell identity and limits

A [cell ID](../src/core/simulation/cell/types.h) is a 64-bit lifetime identifier. Compaction can move a cell to a new slot without changing that ID. Claims compare complete IDs. The all-ones value is reserved for an absent ID or slot. Births check both limits before updating the counters.

Slots use 32 bits by default. `SLOT_BITS=64` widens row indexes, slot counts, interaction targets, offsets and sorting buffers. A wide FP32 build may gather from peer memory when an extra index would exceed the available row stride. The engine warns about that cost. Launch dimensions, available memory and signed 32-bit voxel indexes impose independent limits.

The internal type index holds 65,536 possible definitions. The captured contact ID column costs eight bytes per reserved slot. Graphs use 32-bit snapshot rows and offsets. MAT v4 limits runs with saves to 2,147,483,647 reserved slots. [Integer ID files](../src/core/io/snapshot/snapshot_ids.cpp) preserve identities above the exact integer range of the matrix.

`--capacity N` controls the total number of resident slots across all GPUs. The default reserves at least 64 slots and adds 50% headroom when division is possible. `options.gpu_spring_degree` can raise the adjacency budget for attacks and springs. Capacity exhaustion produces a diagnostic.

Compact mechanics uses 10 µm bins by default. `options.gpu_mechanics_bin_width` can select 15 or 30 µm for comparisons. Contact events and automated springs with a nonzero attachment budget use ordered 30 µm bins because traversal can affect which events fire. The engine selects the traversal from the model features and bin geometry.

## Stepping and recovery

[`Simulation`](../src/core/simulation/run/run.h) owns one run. `advance(until)` stops at a diffusion boundary or the model horizon. `checkpoint(path)` saves a consistent state after pending writes finish. To resume, call `restore(path)` on a fresh simulation before advancing it. `finish()` completes the remaining steps and publishes output. The [CLI and Python guide](user-guide.md#checkpoint-and-restart) covers periodic saves.

The [checkpoint writer](../src/core/simulation/population/output/restart/checkpoint.cpp) streams active columns and the field through a [4 MiB staging buffer](../src/core/io/checkpoint/columns.h). It preserves previous contact geometry, spring endpoints, phase clocks, random epochs and the next cell ID. Enabled temporal chemotaxis contributes its adaptation column in the feature segment order; a disabled owner writes no segment, and restore reads the stored values without re-seeding or consuming random draws. Restore rebuilds the attack index from the saved targets. It rebuilds the diffusion index before its next use. The [archive](../src/core/io/checkpoint/archive.cpp) checks the payload and [model inputs](../src/core/io/checkpoint/input_fingerprint.h). Its binary layout depends on the build and active features.

## Validation

- `make check` exercises host component math, an independent [diffusion reference](../tests/cpp/test_diffusion.cpp), MAT input and [capacity, ID and layout limits](../tests/cpp/test_population_limits.cpp).
- `make check-analysis` tests the lattice generator, model converter and snapshot reader.
- `make check-gpu` runs the Kokkos components, repeated model loads, [cell storage checks](../tests/python/integration/test_column_storage.py), [restart cases](../tests/python/integration/test_checkpoint.py), and [Python integration](../tests/python/api/test_python_bindings.py).
- `make check-models` builds the executable and runs integration cases marked `native_yaml` with no visible GPU. The [validation guide](validation.md#what-runs-where) also lists the memory and peer checks.

Code from the original import that was removed before `c0697b5` can be recovered with `git show 3e222d2:<path>`.
