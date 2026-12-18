# Engine architecture

The engine owns one simulation run, from model setup to the final snapshot. Each run owns its settings, cell definitions, microenvironment, signal lookup tables and host RNG. The engine supports sequential runs in one process.

## Caller's view

`./project_gpu model.yaml` runs the model and reports simulated time, final population, and wall time. The CLI handles arguments and exit status. It calls [`PhysiCell::run_simulation(path)`](../src/engine/run.h). The integration and parity tests use the same executable.

The `physicell` Python package loads a native backend only when `Model.simulate()` runs. Each [backend wheel](../python/native/setup.py) builds the same [C++ binding](../src/python_module.cpp) under a distinct module name, `physicell_cuda._native` or `physicell_xpu._native`. The [Python runner](../python/physicell/runner.py) probes the installed backends in [selection order](user-guide.md#select-a-gpu-backend) before creating the run directory. The selected module calls the engine in the Python process.

The Linux runtime uses one GPU by default and can use a connected group of GPUs on one host. On macOS, use `make check` for the host checks and the [Python package](user-guide.md) for analysis. To run a local model on a cluster, copy the YAML and its input files to the GPU host, keeping their paths relative to the job working directory. Submit the run through the cluster scheduler. Copy the snapshot directory back as a unit so the manifests can resolve their payload files.

## How PhysiCell uses Kokkos

[Kokkos Core](https://kokkos.org/projects/kokkos-core/) provides the C++ abstractions for parallel execution and memory access. PhysiCell defines the biological rules, numerical solvers and order of updates. The [build](../Makefile) selects a Kokkos [execution space](../src/gpu/execution.h) for NVIDIA CUDA or [Intel SYCL](user-guide.md#intel-gpus-with-sycl). At runtime the engine selects the devices that participate in the simulation.

| Simulation task | Kokkos operation | What PhysiCell specifies |
| --- | --- | --- |
| [Cell phenotype](../src/simulation/population/phenotype/phenotype.h) | `parallel_for` | How each cell responds to local conditions |
| [Cell division](../src/simulation/population/timestep.cpp) | `parallel_scan` in [row selection](../src/gpu/algorithms.h) | Which parents divide and the order in which daughters receive IDs |
| [Neighbor search](../src/simulation/population/mechanics/mechanics.h) | `parallel_reduce` | The maximum interaction distance to search |
| [Diffusion](../src/simulation/field/diffusion.cpp) | `TeamPolicy` | Which grid lines a team solves and which coefficients it shares |
| [Device storage](../src/gpu/device_buffer.h) | `View` | Which cell columns and scratch buffers the model needs |

Order matters when cells share a voxel. In [field exchange](../src/simulation/population/field_exchange.h), one iteration updates the concentration of one substrate in one voxel. Each cell acts on the value left by the preceding cell. To preserve that order, PhysiCell groups cells by voxel with a [stable sort](../src/gpu/algorithms.h) implemented by [Thrust on CUDA](../src/gpu/cuda/sort.h) and [oneDPL on SYCL](../src/gpu/sycl/sort.h).

The [runtime](../src/gpu/context.cpp) initializes Kokkos on the first simulation. Sequential Python calls share that runtime. An embedding application that initialized Kokkos retains responsibility for finalizing it. Loading a model for validation leaves the device untouched. The existing CUDA-prefixed diagnostic records keep their format for analysis scripts.

## Where to change the code

| Task | Start here |
| --- | --- |
| Add a run or domain option | [Run settings parser](../src/config/settings.cpp). |
| Change cell type settings or inheritance | [Cell definition parser](../src/config/cell/parse_cell_definitions.cpp) and the cycle, mechanics, and process parsers it calls. The [cell definition types and lookups](../src/cell_model/cell_definitions.h) live with the model. |
| Change starting cells, positions, or distributions | [Initial tissue configuration](../src/config/initial/initial_tissue.cpp) and the [cell CSV loader](../src/config/initial/initial_cell_csv.cpp). |
| Change a cell behavior rule | [CSV loader](../src/config/cell/load_cell_rules.cpp) for inputs, [rule types](../src/cell_model/rules.h) for the model, [rule evaluation](../src/simulation/cell/rules.h) for the Hill response, and [resident rules](../src/simulation/population/phenotype/rules.h) for cell state and contacts. |
| Change initial field values, substrates, or the voxel mesh | [Host field](../src/field/microenvironment.cpp) and [mesh](../src/field/mesh.cpp). |
| Change field updates | [Diffusion](../src/simulation/field/diffusion.cpp) for diffusion and decay. [Field exchange](../src/simulation/population/field_exchange.h) applies cell secretion and uptake. |
| Change live cell state or the order of updates | [Device state](../src/simulation/population/state.h) for resident buffers and kernel views. [Timestep](../src/simulation/population/timestep.cpp) schedules field, phenotype, and mechanics work. |
| Change how cells join or leave the population | [Seeding](../src/simulation/population/seeding.cpp) for initial cells and later insertions. [Lifecycle](../src/simulation/population/lifecycle.h) for division, removal and compaction. |
| Change how cells move between voxels | [Bin membership](../src/simulation/spatial/bin_membership.h) updates voxel IDs and maintains the ordered lists of cells in each mechanics voxel. |
| Change cell attachments or attack links | [Springs](../src/simulation/population/mechanics/springs.h) for attachment, detachment and forces. [Attack graph](../src/simulation/population/mechanics/attack_graph.h) for incoming and outgoing links. |
| Change peer memory or how work is split across GPUs | [Device group](../src/gpu/multi_gpu/device_group.h) for dispatch and synchronization. |
| Change how cells are grouped and moved between devices | [Voxel sort](../src/simulation/spatial/voxel_sort.h) and [row exchange](../src/simulation/spatial/row_exchange.h) partition population work. |
| Change saved results or restart state | [Snapshot output](../src/output/snapshot.h) for results. [Run checkpoint code](../src/engine/run.cpp) and [device checkpoint transfer](../src/simulation/population/output/checkpoint.cpp) for restart. |
| Add one-off model behavior | [Extension authoring guide](../extensions/glioblastoma/README.md#add-a-one-off-model). |

The [cell definitions](../src/cell_model/cell_definitions.h) are host-side model types and defaults. [Population setup](../src/engine/resident_population_setup.cpp) and [model packing](../src/engine/resident_model_packing.cpp) translate them into the input records declared alongside the backend API in [simulation/population.h](../src/simulation/population.h). The [device state](../src/simulation/population/state.h) owns the mutable buffers for the running simulation.

## Ownership and execution

- [Configuration](../src/config/settings.cpp) validates the YAML parameters and logs their values. It retains the starting cell count per type and applies an integer `user_parameters.random_seed` override after `options.random_seed`. The YAML document is released before resident population preparation. The run resolves placement options and diagnostic flags once. `Time_Steps` stores the diffusion, mechanics, and phenotype intervals.
- The [cell definition registry](../src/cell_model/cell_definitions.h) owns definitions in model order and indexes them by name and ID. Model setup and population preparation receive it explicitly. Each definition owns its rules and can override death transitions independently of the immutable standard models.
- The [host field](../src/field) owns its options, mesh, substrate definitions, and device field. It releases the initial concentration buffer after upload and captures concentrations for the snapshot writer. The device field owns the run's GPU transfer counters.
- [The run loop](../src/engine/run.cpp) owns simulation time, the stop condition, the snapshot sequence, and final synchronization.
- [Signal lookup](../src/cell_model/signal_behavior.h) builds indexes for the configured substrates and cell types. Rule loading, initial tissue, and population preparation use the same indexes.
- [Rule loading](../src/config/cell/load_cell_rules.cpp) groups rows by behavior in first-seen order. Each definition owns its [rules and ordered signals](../src/cell_model/rules.h). The [phenotype kernel](../src/simulation/population/phenotype/phenotype.h) evaluates rules after testing cell-type transitions. Model packing binds rule targets to resident rate columns for the simulation and snapshot writer. Mechanics selects an observing kernel only for models that read contact counts. [Resident rule state](../src/simulation/population/phenotype/rule_state.h) maintains the counts and rates through division, compaction, and checkpoints.
- [Model packing](../src/engine/resident_model_packing.cpp) validates cell definitions and packs types and rules for the GPU. [Population setup](../src/engine/resident_population_setup.cpp) loads initial tissue, resolves slot capacity, and writes the initial snapshot for imported cells when requested.
- [The resident population](../src/engine/resident_population.h) owns the device cell handle and borrows the run's field and cell definitions. The run destroys the population before the field. The population tracks when phenotype and mechanics last ran.
- [The GPU population](../src/simulation/population/state.h) owns live device state. [The timestep](../src/simulation/population/timestep.cpp) launches the work for each scheduled phase.
- [GPU field allocation](../src/simulation/field/transfer.cpp) and [population setup](../src/simulation/population/setup.cpp) use owning handles to release allocations on failure. [CUDA error handling](../src/gpu/cuda/error.h) carries the operation and runtime diagnostic through the CLI exception handler.
- [Output](../src/output) writes JSON manifests, cell records, field data and contact graphs. The [binary writer](../src/output/binary_file.h) checks matrix dimensions, headers, payload writes, flush and close. The mesh and field share one [legacy matrix writer](../src/output/snapshot_field.cpp). The [MAT reader](../src/field/matlab.cpp) handles initial field imports.

### Initial cell storage

The [CSV importer](../src/engine/resident_population_setup.cpp) records each position, both voxel indexes and a 16-bit type index. A negative diffusion voxel marks a cell outside the domain. The [orientation column](../src/simulation/population.h) holds three values in the selected precision when snapshots or polarized division need them. Generated positions and parameter distributions share the host random stream, so the loader preserves their draw sequence even if it discards orientation.

The [detailed CSV reader](../src/config/initial/initial_cell_csv.cpp) resolves behavior names once per header. Custom scalars go directly into packed rows, with gaps filled from the cell type. Later assignments replace earlier ones. A cell with only scalar overrides can still use its type's phenotype. The importer materializes individual phenotypes for overrides such as volume or migration speed.

## Kokkos source layout

[Simulation code](../src/simulation) owns cell behavior, field calculations and the order of a timestep. It calls Kokkos directly. [GPU infrastructure](../src/gpu) owns execution spaces, transfers and peer coordination. Code in `src/gpu` must compile without simulation headers. The [boundary tests](../tests/test_gpu_boundaries.py) check includes and vendor-specific operations in CI.

- [Spatial algorithms](../src/simulation/spatial) choose the voxel partitions and which cell properties to send to each GPU. [Row exchange](../src/simulation/spatial/row_exchange.h) packs those properties. [Device dispatch](../src/gpu/multi_gpu/device_group.h) only needs the work range and participating devices.
- The [build](../Makefile) selects one native backend, [CUDA](../src/gpu/cuda) or [SYCL](../src/gpu/sycl). Both compile the same simulation sources. Each implements its own queue events, stable sorting, system-scope atomics and virtual memory operations.
- The host compiler builds model setup and reference tests without Kokkos. [`PC_HOST_DEVICE`](../src/gpu/host_device.h) marks numerical helpers shared between those builds and the device kernels. The Makefile selects the device compiler by target, so both sets of sources use `.cpp` and `.h`.

When a phase runs across GPUs, `device_group::dispatch` calls the launcher once per participating device with its execution space, first block and block count. Pass that space to the Kokkos policy or sorting operation. Constructing a default execution space inside the callback would send work back to the primary device. [Voxel sorting](../src/simulation/spatial/voxel_sort.h) shows both steps. Each device sorts its own partition, then the primary waits for all partitions before the next phase.

The [field](../src/simulation/field.h) and [population](../src/simulation/population.h) interfaces expose owning handles with custom deleters. The host uses those interfaces and [context operations](../src/gpu/context.h) without including GPU toolkit headers. Make compiles [population setup](../src/simulation/population/setup.cpp), the [timestep phases](../src/simulation/population/timestep.cpp), spatial indexing and output as separate objects. Independent files can compile in parallel. The component tests and simulator use the same compiled field kernels. The build tracks headers for each object, so editing the diffusion source recompiles that file and relinks its callers.

- [Field](../src/simulation/field) owns device field storage and the diffusion sweeps. Each lane solves one line in increasing, then decreasing coordinate order. For FP32 lines of 16 through 128 voxels, a Kokkos team keeps up to 32 lines and both coefficient arrays in shared memory across the two passes. Other lengths and FP64 use streaming sweeps. The solver reapplies fixed faces between axes.
- [Cell](../src/simulation/cell) holds numerical functions for forces, motion, phenotype, rules and contact traversal.
- [Population setup](../src/simulation/population/setup.cpp) owns the configuration and allocation sequence. [Column planning](../src/simulation/population/storage/columns.h) checks seed overrides, rules and optional behaviors. [Profile selection](../src/simulation/population/phenotype/profiles.h) checks whether a phase uniquely determines its coefficients. Conflicting histories, transformations and asymmetric division keep per-slot references.
- [Resident state](../src/simulation/population/state.h) owns device buffers. Each kernel receives a non-owning view. A [move-only buffer](../src/gpu/device_buffer.h) owns a Kokkos View or a striped peer allocation. Replacing scratch storage discards its previous contents.
- [Population](../src/simulation/population) coordinates a timestep. [Storage](../src/simulation/population/storage) manages cell columns, [phenotype](../src/simulation/population/phenotype) evaluates cell behavior and rules, and [mechanics](../src/simulation/population/mechanics) computes forces and interactions. [Output](../src/simulation/population/output) captures device state for snapshots, diagnostics and checkpoints.
- [Lifecycle](../src/simulation/population/lifecycle.h) reserves IDs for independent births in dense parent order. Removal fills holes from the old tail in parallel, following the same permutation as sequential swap removal. When a cell changes slots, [bin membership](../src/simulation/spatial/bin_membership.h) and [spring links](../src/simulation/population/mechanics/springs.h) preserve its relationships.
- The [glioblastoma extension](../extensions/glioblastoma) adds a specialized oxygen response and three contact passes. Model setup resolves the substrate, cell type and custom scalar names once. The extension uses existing spring links and borrows the moved-slot and bin-key buffers until movement starts. Two bits in the existing cell record track suppressed motility and pending exchange updates. The [model settings](user-guide.md#enable-the-glioblastoma-model-extension) control both behaviors.
- [Test adapters](../tests/components) run isolated batches on any Kokkos backend or the independent host reference. Only the test targets link them.

## Compiled model extensions

The [build](../Makefile) discovers directories under `extensions/` that contain `model.h`. Use `make EXTENSIONS=` for a core-only executable or `make EXTENSIONS="extensions/glioblastoma"` to select modules explicitly. The [registry](../src/extensions/registry.cpp) enables the modules requested under `extensions` in YAML. Unknown names and competing writers for a single rate are configuration errors.

Each directory defines `BioFVM::extensions::<directory>::Model` in `model.h` and `Model::Device` in `device.h`. The [host contract](../src/extensions/model.h) lets a module resolve names and request rate columns and contacts before allocation. The device object owns its per-run device buffers. Its trivially copyable `phenotype` rule receives a [cell view](../src/simulation/extensions/phenotype.h) inside the existing phenotype kernel. Active rules multiply their live-cycle factors in sorted module directory order.

One module can own ordered contacts. Its [contact phase](../src/simulation/extensions/contacts.h) dispatches work after pair forces and before movement. It may borrow the two scratch arrays only for that phase. The engine owns the buffers, peer coordination, and the time step. The [glioblastoma device binding](../extensions/glioblastoma/device.h) implements this contract. The synthetic and reconstructed tissues use the same extension. Their [inputs and validation endpoints](glioblastoma-validation.md) differ.

## Numerics and precision

Both builds share the [scalar type](../src/simulation/precision.h), launch sequence and model parser. The host parses coefficients in double precision. Concentrations adopt the build precision when the host packs them. The global schedule and the domain origin remain double. Reference comparisons accumulate mass in double precision.

| Device state | FP32 bytes | FP64 bytes |
| --- | ---: | ---: |
| Core cell, including the lifetime ID | 40 | 64 |
| Position and two voxel indexes | 20 | 32 |
| Volume components | 16 | 32 |
| One optional direction | 12 | 24 |
| One optional mutable rate | 4 | 8 |
| Spatial position or intermediate velocity | 12 | 24 |
| Pair geometry input | 8 | 16 |
| One field value | 4 | 8 |

These sizes describe individual records. Capacity planning also needs bin indexes, fields, optional features, sort scratch, pending readers and memory used by the GPU runtime.

### Position and grid arithmetic

In FP32, [coordinates](../src/simulation/coordinates.h) are signed 32-bit tick counts relative to a per-axis center. One tick is 0.00001 µm. The most negative value is reserved for overflow. The maximum usable extent per axis is about 42.95 mm. An import outside the physical domain remains outside if representable. Larger domains or unrepresentable coordinates require FP64.

Relative displacements round to ticks before addition. Differences widen to signed 64 bits before conversion to a force input. Very small displacements can round to zero. [Grid lookup](../src/simulation/motion_grid.h) uses integer division for tick-aligned spacing and accounts for both closed endpoints. FP64 retains floating-point coordinates. Saved FP32 positions are absolute values and can lose small movements at large offsets.

### Field, rules and randomness

- Diffusion sweeps X, Y, and, in 3D, Z. The solver divides decay across the active axes. The primary GPU applies fixed concentrations before each sweep and after cell exchange. At an edge or corner, the last enabled face in `xmin`, `xmax`, `ymin`, `ymax`, `zmin`, `zmax` order wins for that substrate. Models without fixed faces use the zero-flux sweeps. The [FP32 Thomas solve](../src/simulation/field/thomas.h) normalizes eliminated rows so equal neighbors stay equal without decay. The FP64 reference uses the direct recurrence.
- [Uptake](../src/simulation/field/exchange.h) applies small implicit changes as increments in FP32. Cells sharing a voxel still update it in row order.
- The [Hill evaluator](../src/simulation/cell/rules.h) bounds large exponents. The [random stream](../src/simulation/cell/random.h) is keyed by seed, event epoch, cell ID, purpose and draw. FP32 uses 24 random bits for continuous draws and 32-bit thresholds for events. The same seed does not guarantee the same trajectory across precisions.
- [Validation](validation.md) distinguishes exact invariants, bounded numerical differences and population statistics.

## One simulation across GPUs

`--gpus N` selects the first N devices visible to the executable. The default is one. An embedded run can set `Run_Options::devices`. It keeps the caller's current GPU as primary and adds other visible devices in ordinal order.

The [device group](../src/gpu/multi_gpu/device_group.cpp) verifies virtual memory support, all-pairs peer access and native peer atomics. It maps large columns to contiguous addresses backed by equal, page-aligned pieces of GPU memory. Small tables and control data live on the primary. See NVIDIA’s [virtual memory management API](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html).

Each dispatch callback receives the selected Kokkos execution space, the first block and the block count. It passes that space to the kernel or sort. [Phenotype staging](../src/simulation/population/phenotype/phenotype_dispatch.h) partitions the same space into queues for overlapping transfers.

The [launcher](../src/gpu/multi_gpu/device_group.h) divides independent blocks and joins the participating execution spaces with [CUDA events](../src/gpu/cuda/events.h) or [SYCL events](../src/gpu/sycl/events.h). A diffusion thread still owns a complete line through the field, even when it crosses a memory boundary. A secretion update owns a voxel and substrate pair. The primary commits births, removals, general cell interactions and automated springs. Concurrent proposals use system-scope atomics.

The [attack graph](../src/simulation/population/mechanics/attack_graph.h) indexes attackers by target. Removal and slot relocation visit the attacks on that cell. Ending an attack updates its spring during the serial commit. Only attack-enabled models allocate the index.

An edge can persist for several reasons. Ending an attack releases its ownership while automatic adhesion or extension docking can keep the same spring. Only models with multiple spring owners allocate ownership flags. Attack-only interactions batch damage by target and preserve actor ID order within each target. Models with ingestion or fusion use the ordered interaction commit because an earlier actor can remove a later one.

For [CAR T-cell contacts](../extensions/glioblastoma/contacts.h), each tumor owns the changes to its links on whichever GPU processes its row. This relies on each CAR T cell binding at most one tumor. Each parallel pass finishes on all participating GPUs before the next begins.

1. Process current springs in their stored order. Remove overstretched links in actor slot order. Record the earliest lethal actor and queue releases from killing or expiry.
2. Free actors search their voxel. A tumor killed by an earlier actor is already ineligible. A failed draw on the first eligible tumor ends the search. Successful actors add their proposals to the target's list.
3. Each tumor applies its own changes in actor slot order and enters apoptosis at most once. Ordering the changes preserves the link order used for subsequent forces, including when a release swaps in the last link.

Fixed faces use the launcher’s primary scope between joined sweeps. Scheduled insertion also uses primary scope. The population backs the new rows, initializes them, appends any linked-bin entries in row order, and then publishes the new cell count. Both phases can write mapped pages on peers. The next transport step rebuilds its index using the new count.

### Scheduling small phases

The [field allocator](../src/simulation/field/transfer.cpp) keeps fields with fewer than 1,048,576 values per selected GPU on the primary device. It also runs the diffusion sweeps there. The [sort](../src/simulation/spatial/voxel_sort.h) uses a single stable sort below 1,048,576 scheduled rows per GPU. Secretion can run on the primary when both the field and sort are local.

After compaction, [cell updates](../src/simulation/population/state.h) run on the primary when the scheduled prefix fits its share of the reserved rows and contains fewer than 1,048,576 rows. Larger updates use the group. These choices preserve timesteps, voxel sizes, force laws and event ordering.

For large populations the [voxel sort](../src/simulation/spatial/voxel_sort.h) groups rows by contiguous voxel ranges. Prefix sums over source warps and lane ranks preserve row order within each voxel. During that scan the source slot is the thread index. Its distributed row buffer holds the counts until the scatter completes. The host reads one range start per GPU. Each GPU then runs a stable local sort. Uneven occupancy can leave a GPU with an empty range or more work than its peers.

The [row exchange](../src/simulation/spatial/row_exchange.h) sends the inputs needed for that local permutation. Force evaluation follows spatial rank and [movement](../src/simulation/spatial/spatial_forces.h) updates dense rows. A cell moving across a partition changes its work assignment at the next rebuild. Its slot stays in place until compaction. IDs, random streams, and both ends of an attachment remain in a shared index space.

### Spatial forces and movement

Spatial mechanics evaluates neighbors in bin order. A separate [movement kernel](../src/simulation/spatial/spatial_forces.h) writes consecutive cell rows so that nearby GPU threads update nearby addresses. The intermediate velocity buffer costs 12 bytes per FP32 slot or 24 bytes per FP64 slot.

Multiple GPUs use that buffer for every spatial pass. On one GPU, [FP32 setup](../src/simulation/population/mechanics/mechanics_setup.h) subtracts unbacked cell pages from available VRAM and spends at most half the remainder on the buffer. If the budget is too small or allocation fails, the engine warns and fuses movement with forces. Single-GPU FP64 uses fused movement.

Between mechanics passes the same buffer can hold [secretion inputs](../src/simulation/population/field_exchange.h) in diffusion voxel order. A phenotype or mechanics update invalidates the cached volume, type and live status. A single GPU skips filling the cache when the current step would immediately invalidate it. Mutable rates still come from the owning cell. Contact capture retains its own pre-move geometry.

Ordered contact extensions use the same velocity buffer between mechanics passes. The engine precomputes finite force strengths for each pair of cell types. In FP32, the [neighbor loop](../src/simulation/cell/forces.h) can reject a pair if the largest separation along any axis exceeds the cell's extent plus the other voxel's maximum extent. Each extent includes both the cell radius and the adhesion reach. The remaining neighbors keep their original traversal order and full 3D distance test.

## Timestep and snapshots

1. The engine initializes the field and resident cells. When full saves are enabled, it writes the `initial` snapshot at time zero.
2. The engine advances through `overall.max_time`. Due cell batches are inserted at the start of a step. Diffusion runs next, followed by secretion and uptake. When due, phenotype and its population changes run before mechanics.
3. Phenotype and mechanics both run on the first step with their configured intervals. On later steps, a phase runs when the elapsed time since its last update exceeds its configured interval minus half a diffusion step. The phase receives the elapsed time. Movement uses the current and previous mechanics intervals to integrate velocity.
4. The engine advances the clock by one diffusion step. With full saves enabled, it subtracts that step from the time until the next snapshot. When the remainder is less than half a diffusion step, it writes a numbered snapshot such as `output00000001` and adds one save interval to the remainder.
5. When the loop ends, the engine waits for pending GPU work and writes the `final` snapshot if full saves are enabled. It then reports final time and cell count. The reported time is the clock after the last step.

For large populations with independent births or removals, the host reads the device control record after phenotype commits. It rounds the live prefix up to a block of 128 threads for subsequent launches and index sorts. Storage strides and the allocation limit stay fixed. Ordered interactions, small models and fixed populations retain capacity-sized dispatch.

The engine captures one snapshot at a time. For compact snapshots with shared profiles, up to 2,097,152 rows can drain in the background. Above that count the [cell writer](../src/output/snapshot_projection.cpp) alternates two batches of 131,072 rows. The simulation waits for those rows to leave the GPU and for the cell file to close. A background worker handles the remaining payloads and publishes the manifest last. The next capture and successful exit both wait for that worker. Initial snapshots with per-cell import overrides are written inline during setup.

The [snapshot capture code](../src/simulation/population/output/snapshot.cpp) projects dense values and identifies shared profiles. Matching a hash is insufficient. Each candidate must have the same underlying values, including the sign bit of zeros. Variable volume histories can use a separate dense projection. The writer stores cell and field matrices directly in the selected precision. Some derived quantities such as volume-based radii are evaluated in double precision before packing. The [format guide](user-guide.md#file-layouts) covers fields, cell profiles, contact graphs and the legacy option.

### Diagnostics

- `PHYSICELL_REPORT_PHASE_TIMES=1` reports startup, capture, writer waits and drain times. It also records per-device work, selected scratch allocations, the budget for growth and page usage. Device mapping totals exclude small tables, local scratch and the GPU context. Concurrent intervals can overlap.
- `BIOFVM_REPORT_TRANSFERS=1` counts field uploads and downloads. Cell transfers use separate paths.
- `PHYSICELL_REPORT_STATE=1` runs an extra [final check](../src/simulation/population/output/observation.cpp) inside the simulation timer. It returns counts and state fingerprints. For timings, repeat with this flag unset.

## How storage is chosen

The engine stores common values by cell type and allocates mutable columns when cells can differ. It keeps frequently read state on the GPU. The model determines which optional columns exist, and capture settings determine which observations must survive the next update.

| Data | Storage rule |
| --- | --- |
| Identity, phase, movement, size, positions and voxel membership | Keep active state in device memory. |
| Rates, targets and feature-specific state | Use shared defaults until a rule or an event can change the value for an individual cell. |
| Spare cell slots | Reserve addresses and back rows as needed for eligible populations. |
| Observation columns and volume components | Use device memory by default. Explicit options allow pinned host memory. |
| Snapshots | Retain captured geometry until its last reader finishes. Stage large cell matrices in batches. |

On large growing runs, [GPU stripes](../src/gpu/multi_gpu/stripes.h) divide the initial population and spare rows separately across the devices. The matching mechanics and index buffers follow the same split. This keeps the occupied rows distributed when the reservation is much larger than the initial population. Physical ownership remains stable until a mapping is freed.

### Capacity and mechanics settings

Positions, velocities, total volumes, spatial indexes and concentrations stay on the selected GPUs. The [core cell record](../src/simulation/population/state.h) contains the identity, phase, flags, radius, total volume, movement history and elapsed phase time. Other arrays hold positions and model-dependent values.

The [column allocator](../src/simulation/population/storage/column_storage.h) reserves a stable virtual address for each eligible column. On devices with virtual memory support, independent populations that can divide or die use this policy from 131,072 **total** slots up. The engine divides each address range into fixed GPU-owned regions. Only the occupied prefix and a margin need physical pages. Models with linked interactions, springs or attacks keep their full allocations. Sort buffers and grid storage keep their full allocations. Each writable rate has an independent column, so adding a second rate does not force allocation for every spare slot.

The GPU reserves IDs and counts daughters before their first write. At that synchronization point the host uses the count to back new rows. For populations that can only shrink, it reads the count after [vacancy filling](../src/simulation/population/lifecycle.h). Pending removals and the last captured contact graph protect the old rows until their readers finish. [Snapshot projections](../src/simulation/population/output/snapshot.cpp) are bounded by the captured count and expire on the next advance.

The allocator rounds up to a batch boundary and holds one extra batch, capped at capacity. A batch starts at 65,536 rows and grows with the reservation to limit the number of driver calls. Once two excess batches are free, the allocator returns complete unused mappings to their original GPUs. This leaves room for small population fluctuations and keeps live rows in place. The [CUDA virtual memory API](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html) requires each unmap to cover a complete mapping.

Reserving addresses does not guarantee that later growth will fit. After allocating scratch, startup warns if any GPU has less memory free than its share of the still unbacked columns.

`--host-columns on` places eligible observation columns in pinned host RAM. These include pressure, contact IDs and contact counts when captured, and orientation if the model has no polarized cell type. Mutable death-rate columns can also use host RAM. Mutable secretion columns stay on the GPU even when a death rate is stored on the host. The selected GPU still updates the cells. Mapped storage reserves the complete requested columns at startup. The phase log reports these bytes separately from mapped volume storage.

The [volume column](../src/simulation/population/storage/volume_storage.h) holds the nuclear volume, fluid volume, nuclear solids and cytoplasmic solids for each cell.

By default mutable components stay in VRAM. An explicit `--host-volume-slots N` reserves the last N slots of that column in page-locked host memory. The host allocation is 16 × N bytes in FP32 or 32 × N bytes in FP64 for the whole process. Unoccupied slots need no per-step transfer. [Phenotype updates](../src/simulation/population/phenotype/phenotype_dispatch.h) use mapped memory for small tails and up to three copy buffers of 4 MiB (FP32) or 8 MiB (FP64) per participating GPU for large ones. The device joins those streams before applying population changes. Division, compaction, interactions and readback address the same column by global slot. The GPU still performs all model calculations.

### Cell identity and limits

A [cell ID](../src/simulation/cell.h) is a 64-bit lifetime identifier. Compaction can move a cell to a new slot without changing that ID. Claims compare complete IDs. The all-ones value is reserved for an absent ID or slot. Births check both limits before updating the counters.

Slots use 32 bits by default. `SLOT_BITS=64` widens row indexes, slot counts, interaction targets, offsets and sorting buffers. A wide FP32 build may gather from peer memory when an extra index would exceed the available row stride. The engine warns about that cost. Launch dimensions, available memory and signed 32-bit voxel indexes impose independent limits.

The internal type index holds 65,536 possible definitions. The captured contact ID column costs eight bytes per reserved slot. Graphs use 32-bit snapshot rows and offsets. MAT v4 limits runs with saves to 2,147,483,647 reserved slots. [Integer ID files](../src/output/snapshot_ids.cpp) preserve identities above the exact integer range of the matrix.

`--capacity N` controls the total number of resident slots across all GPUs. The default reserves at least 64 slots and adds 50% headroom when division is possible. `options.gpu_spring_degree` can raise the adjacency budget for attacks and springs. Capacity exhaustion produces a diagnostic.

Compact mechanics uses 10 µm bins by default. `options.gpu_mechanics_bin_width` can select 15 or 30 µm for comparisons. Contact events, glioblastoma docking and automated springs with a nonzero attachment budget use ordered 30 µm bins because traversal can affect which events fire. The engine selects the traversal from the model features and bin geometry.

## Stepping and recovery

[`Simulation`](../src/engine/run.h) owns one run. `advance(until)` stops at a diffusion boundary or the model horizon. `checkpoint(path)` saves a consistent state after pending writes finish. To resume, call `restore(path)` on a fresh simulation before advancing it. `finish()` completes the remaining steps and publishes output. The [CLI and Python guide](user-guide.md#checkpoint-and-restart) covers periodic saves.

The [checkpoint writer](../src/simulation/population/output/checkpoint.cpp) streams active columns and the field through a 4 MiB staging buffer. It preserves previous contact geometry, spring endpoints, phase clocks, random epochs and the next cell ID. Restore rebuilds the attack index from the saved targets. It rebuilds the diffusion index before its next use. The [archive](../src/checkpoint/archive.cpp) checks the payload and [model inputs](../src/checkpoint/input_fingerprint.h). Its binary layout depends on the build.

## Validation

- `make check` exercises host component math, an independent [diffusion reference](../tests/test_diffusion.cpp), MAT input and [capacity, ID and layout limits](../tests/test_population_limits.cpp).
- `make check-analysis` tests the lattice generator, model converter and snapshot reader.
- `make check-gpu` runs the Kokkos components, repeated model loads, [cell storage checks](../tests/test_column_storage.py), [restart cases](../tests/test_checkpoint.py), [glioblastoma tests](../tests/test_glioblastoma.py), and [Python integration](../tests/test_python_bindings.py).
- `make check-models` builds the executable and validates the YAML files under `config/` and `examples/` with no visible GPU. The [validation guide](validation.md#what-runs-where) also lists the memory and peer checks.

Code from the original import that was removed before `c0697b5` can be recovered with `git show 3e222d2:<path>`.
