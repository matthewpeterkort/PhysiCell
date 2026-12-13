# Engine architecture

The engine owns one simulation run, from model setup to the final snapshot. Each run owns its settings, cell definitions, microenvironment, signal lookup tables and host RNG. The engine supports sequential runs in one process.

## Caller's view

`./project_gpu model.yaml` runs the model and reports simulated time, final population, and wall time. The CLI handles arguments and exit status. It calls [`PhysiCell::run_simulation(path)`](../src/engine/run.h). The integration and parity tests use the same executable.

The Linux runtime uses one NVIDIA GPU by default and can use a connected group of GPUs on one host. On macOS, use `make check` for the host checks and the [Python package](python-bindings.md) for analysis. To run a local model on a cluster, copy the YAML and its input files to the CUDA host, keeping their paths relative to the job working directory. Submit the run through the cluster scheduler. Copy the snapshot directory back as a unit so the manifests can resolve their payload files.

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

### Initial cell storage

The [CSV importer](../src/engine/resident_population_setup.cpp) records each position, both voxel indexes and a 16-bit type index. A negative diffusion voxel marks a cell outside the domain. The [orientation column](../src/cuda/population.h) holds three FP64 values when snapshots or polarized division need them. Generated positions and parameter distributions share the host random stream, so the loader preserves their draw sequence even if it discards orientation. [Import timings](benchmarks/nvlink/README.md#loading-the-90m-cell-csv)

## CUDA source layout

The [field](../src/cuda/field.h) and [population](../src/cuda/population.h) interfaces expose owning handles with custom deleters. The host never needs CUDA headers. The [population translation unit](../src/cuda/runtime.cu) links with separate objects for [diffusion](../src/cuda/field/diffusion.cu) and [transfers](../src/cuda/field/transfer.cu). The component tests and simulator use the same compiled field kernels. The build tracks headers for each object, so editing the diffusion source recompiles that file and relinks its callers.

- [Field](../src/cuda/field) owns device field storage and the three diffusion sweeps. A warp stages adjacent X values in shared memory and each lane solves a line in the original FP64 order. The other axes run directly over the same field.
- [Cell](../src/cuda/cell) holds numerical functions for forces, motion, phenotype, rules and contact traversal.
- [Population setup](../src/cuda/population/setup.cuh) owns the configuration and allocation sequence. [Column planning](../src/cuda/population/columns.cuh) checks seed overrides, rules and optional behaviors. [Profile selection](../src/cuda/population/profiles.cuh) checks whether a phase uniquely determines its coefficients. Conflicting histories, transformations and asymmetric division keep per-slot references.
- [Resident state](../src/cuda/population/state.cuh) owns device buffers. Each kernel receives a non-owning view. A [move-only buffer](../src/cuda/device_buffer.cuh) releases its device allocation at destruction. Replacing scratch storage discards its previous contents.
- [Population kernels](../src/cuda/population) handle secretion, phenotype, mechanics, interactions, population changes and snapshot readback. Independent births reserve IDs in dense parent order. Removal fills holes from the old tail in parallel, following the same permutation as sequential swap removal. Shared links and ordered interaction commits still use a separate ordered path.
- [Test adapters](../tests/cuda) run isolated batches on CUDA or a host without a CUDA toolkit. Only the test targets link them.

## One simulation across GPUs

`--gpus N` selects the first N devices visible to the executable. `PHYSICELL_GPU_COUNT` sets the default. An embedded run can override it with `Run_Options::devices`. It keeps the caller's current GPU as primary and adds other visible devices in ordinal order.

The [device group](../src/cuda/parallel/device_group.cu) verifies virtual memory support, all-pairs peer access and native peer atomics. It maps large columns to contiguous addresses backed by equal, page-aligned pieces of GPU memory. Small tables and control data live on the primary. See NVIDIA’s [virtual memory management API](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html).

The [launcher](../src/cuda/parallel/device_group.cuh) divides independent blocks and joins the participating streams with CUDA events. A diffusion thread still owns a complete line through the field, even when it crosses a memory boundary. A secretion update owns a voxel and substrate pair. The primary commits births, removals, ordered interactions and spring changes. Concurrent proposals use system-scope atomics.

### Scheduling small phases

The [field allocator](../src/cuda/field/transfer.cu) keeps fields with fewer than 1,048,576 FP64 values per selected GPU on the primary device. It also runs the diffusion sweeps there. The [sort](../src/cuda/parallel/voxel_sort.cuh) uses a single stable sort below 1,048,576 scheduled rows per GPU. Secretion can run on the primary when both the field and sort are local.

After compaction, [cell updates](../src/cuda/population/state.cuh) run on the primary when the scheduled prefix fits its share of the reserved rows and contains fewer than 1,048,576 rows. Larger updates use the group. These are scheduling heuristics tested on [ARC A100s](benchmarks/nvlink/five-day.md#keeping-small-phases-local). They do not change timesteps, voxel sizes, force laws or event ordering.

For large populations the [voxel sort](../src/cuda/parallel/voxel_sort.cuh) groups rows by contiguous voxel ranges. Prefix sums over source warps and lane ranks preserve row order within each voxel. During that scan the source slot is the thread index. Its distributed row buffer holds the counts until the scatter completes. The host reads one 32-bit range start per GPU. Each GPU then runs a stable local CUB radix sort. Uneven occupancy can leave a GPU with an empty range or more work than its peers.

The [row exchange](../src/cuda/parallel/row_exchange.cuh) sends the inputs needed for that local permutation. Force evaluation follows spatial rank and [movement](../src/cuda/parallel/spatial_forces.cuh) updates dense rows. A cell moving across a partition changes its work assignment at the next rebuild. Its slot stays in place until compaction. IDs, random streams, and both ends of an attachment remain in a shared index space.

Multi-GPU spatial mechanics normally reserves 24 bytes per slot for intermediate velocities. The same memory holds secretion inputs between mechanics passes. Contact capture retains the pre-move geometry for snapshots. Single-GPU runs can fuse forces and movement.

For rolling slabs on multiple GPUs, the [allocator](../src/cuda/population/mechanics_setup.cuh) first tries the full velocity column. If that allocation fails, startup prints one warning with the size of the request and the available scratch. The [planner](../src/cuda/population/slab_layout.h) reserves space for both position arrays, pair inputs and forces before moving any cells. It includes the neighboring layers needed for the force calculation. It narrows wide windows and stops with a byte count if the smallest plan cannot fit. Each GPU [gathers and moves its own slots](../src/cuda/parallel/slab_motion.cuh). The engine never switches to fused movement across GPUs. The [temporary arrays](../src/cuda/population/slab_plan.cuh) each span the selected GPUs, so accesses to a small window can use every card. The next sort reuses the combined workspace.

`PHYSICELL_REPORT_PHASE_TIMES=1` includes per-device block counts for distributed launches and peak mapped bytes per GPU. Those bytes exclude local scratch, small tables and driver allocations. `PHYSICELL_REPORT_STATE=1` runs an extra [final check](../src/cuda/population/observation.cuh) inside the simulation timer. It reads back a bounded set of partial sums and fingerprints. Time a separate run with this flag unset. See the [validation protocol and limits](benchmarks/nvlink/README.md).

## Timestep and snapshots

1. The engine initializes the field and resident cells. When full saves are enabled, it writes the `initial` snapshot at time zero.
2. The engine steps while the current time is at most `overall.max_time`. Each step runs diffusion, then secretion and uptake. When due, phenotype and its population changes run before mechanics.
3. Phenotype and mechanics both run on the first step with their configured intervals. On later steps, a phase runs when the elapsed time since its last update exceeds its configured interval minus half a diffusion step. The phase receives the elapsed time.
4. The engine advances the clock by one diffusion step. With full saves enabled, it subtracts that step from the time until the next snapshot. When the remainder is less than half a diffusion step, it writes a numbered snapshot such as `output00000001` and adds one save interval to the remainder.
5. When the loop ends, the engine waits for pending CUDA work and writes the `final` snapshot if full saves are enabled. It then reports final time and cell count. The reported time is the clock after the last step. The 90M fixture configures `max_time: 0.11` min and reports `0.12` min.

For large populations with independent births or removals, the host reads the device control record after phenotype commits. It rounds the live prefix up to a block of 128 threads for subsequent launches and index sorts. Storage strides and the allocation limit stay fixed. Ordered interactions, small models and fixed populations retain capacity-sized dispatch. The standalone executable requests blocking CUDA waits. Embedded runs keep their caller's scheduling flags.

The engine captures one snapshot at a time. For compact snapshots with shared profiles, up to 2,097,152 rows can drain in the background. Above that count the [cell writer](../src/output/projection.cpp) alternates two batches of 131,072 rows. The simulation waits for those rows to leave the GPU and for the cell file to close. A background worker handles the remaining payloads and publishes the manifest last. The next capture and successful exit both wait for that worker. Initial snapshots with per-cell import overrides are written inline during setup.

The [snapshot capture code](../src/cuda/population/snapshot.cuh) projects dense values and identifies shared profiles. Matching a hash is insufficient. Each candidate must have the same underlying values, including the sign bit of zeros. Variable volume histories can use a separate dense projection. The host writer preserves the existing FP64 math for derived quantities. The [format guide](python-bindings.md#file-layouts) covers fields, cell profiles, contact graphs and the legacy option.

`PHYSICELL_REPORT_PHASE_TIMES=1` prints startup phase times and adaptive slab plan diagnostics. `BIOFVM_REPORT_TRANSFERS=1` reports field uploads and downloads. Adaptive slabs also read back layer offsets, and the final count reads back a population summary. The field counters cover concentration transfers.

## Capacity and mechanics settings

Positions, velocities, total volumes, spatial indexes and concentrations stay on the selected GPUs. The [64-byte cell record](../src/cuda/population/state.cuh) contains the identity, phase, flags, radius, total volume, movement history and elapsed phase time. Other arrays hold positions and model-dependent values.

The [column allocator](../src/cuda/population/column_storage.cuh) reserves a stable virtual address for each eligible column. On devices with CUDA virtual memory support, independent populations that can divide or die use this policy from 131,072 **total** slots up. The engine divides each address range into fixed GPU-owned regions. Only the occupied prefix and a margin need physical pages. Models with linked interactions, springs or attacks keep their full allocations. Sort buffers, grid storage and multi-column rate tables also keep their capacity-sized allocations.

The GPU reserves IDs and counts daughters before their first write. At that synchronization point the host uses the count to back new rows. For populations that can only shrink, it reads the count after [vacancy filling](../src/cuda/population/lifecycle.cuh). Pending removals and the last captured contact graph protect the old rows until their readers finish. [Snapshot projections](../src/cuda/population/snapshot.cuh) are bounded by the captured count and expire on the next advance.

The allocator rounds up to a batch boundary and holds one extra batch, capped at capacity. A batch starts at 65,536 rows and grows with the reservation to limit the number of driver calls. Once two excess batches are free, the allocator returns complete unused mappings to their original GPUs. This leaves room for small population fluctuations and keeps live rows in place. The [CUDA virtual memory API](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html) requires each unmap to cover a complete mapping.

Reserving addresses does not guarantee that later growth will fit. After allocating scratch, startup warns if any GPU has less memory free than its share of the still unbacked columns. With `PHYSICELL_REPORT_PHASE_TIMES=1`, the log reports the initial budget per GPU, selected scratch allocations, mapped rows and bytes, the peak row requirement, and cumulative bytes released. Run `make check-gpu-memcheck` to check growth, compaction, page release and regrowth under Compute Sanitizer.

`--host-columns on` places eligible observation columns in pinned host RAM. These include pressure, contact IDs and contact counts when captured, and orientation if the model has no polarized cell type. A single mutable death-rate column can also use host RAM. Mutable secretion rates and mixed rate tables stay on the GPU. The cells still update on CUDA. Mapped storage reserves the complete requested columns at startup. The phase log reports these bytes separately from mapped volume storage.

The [volume column](../src/cuda/population/volume_storage.cuh) contains four FP64 values per slot for nuclear volume, fluid volume, nuclear solids and cytoplasmic solids. When the [fixed-point check](../src/cuda/population/volume_equilibrium.h) rules out a change, all cells of a type can share one record. A possible division, death, type change, interaction, individual seed override or volume drift disables sharing.

By default mutable components stay in VRAM. An explicit `--host-volume-slots N` reserves the last N slots of that column in page-locked host memory. The setting overrides type sharing. The host allocation is 32 × N bytes for the whole process. Unoccupied slots need no per-step transfer. [Phenotype updates](../src/cuda/population/phenotype_transfer.cuh) use mapped memory for small tails and up to three 8 MiB copy buffers per participating GPU for large ones. The device joins those streams before applying population changes. Division, compaction, interactions and readback address the same column by global slot. All model calculations still run on CUDA.

### Cell identity and limits

A [cell ID](../src/cuda/cell.h) is an unsigned 64-bit lifetime identifier. A slot is a reusable unsigned 32-bit row index. All-ones values mark an empty interaction key and a missing slot, respectively. A run can assign more than 4,294,967,295 IDs across generations while holding at most that many cells at once. Births check both limits before updating the counters. The high word of an ID participates in random draws. Claims compare whole IDs and use ingestion first if the same actor also proposes fusion on that target.

The base cell stays at 64 bytes. Its type index uses 16 bits, allowing 65,536 definitions. Configured type IDs are separate. With snapshots enabled the saved contact ID column costs four extra bytes per slot. Graph targets are still row indexes. MAT v4 limits runs with saves to 2,147,483,647 reserved slots. A saved run rejects IDs above 2⁵³ because the FP64 matrix cannot represent every larger integer. The mechanics voxel count is independently bounded by signed 32-bit indexing.

[Boundary tests](../tests/test_population_limits.cpp) exercise lifetime IDs, slot exhaustion and snapshot lookups. An A40 diagnostic, ARC job 11678270, initialized the next daughter ID at 4,294,967,295. Compact and legacy output agreed on all 280,004 final IDs through 4,295,177,297 and on all 140,002 neighbor entries. A second run initialized the next ID at 2⁵³ − 1 and both formats rejected the inexact range. These tests simulate an old population by setting the counter in a disposable test build.

`PHYSICELL_GPU_CELL_CAPACITY` controls the total number of resident slots across all GPUs. The default reserves at least 64 slots and adds 50% headroom when division is possible. The [million-cell run](benchmarks/spheroid/README.md) needs a larger explicit limit because the population exceeds 1.5 million. `PHYSICELL_GPU_SPRING_DEGREE` can raise the adjacency budget for attacks and springs. Capacity exhaustion produces a diagnostic.

Compact mechanics uses 10 µm bins by default. `PHYSICELL_GPU_MECHANICS_BIN_WIDTH` can select 15 or 30 µm for comparisons. Contact events and automated springs with a nonzero attachment budget use ordered 30 µm bins because traversal can affect which events fire. `options.gpu_mechanics_work` selects the compact work layout. The 90M fixture uses adaptive slabs, which stage one window of geometry at a time. A window that exceeds the budget falls back to a full position view. [Mechanics layout measurements](gpu-space-decisions.md)

## Design choice

The single run function gives the CLI one operation and keeps lifecycle state private. A public stepping API would expose setup and finalization to callers and would require explicit rules for mid-run observation and repeated runs.

## Validation

The [diffusion check](../tests/test_diffusion_cuda.cpp) compares its output with a small independent Thomas solver. The [resident checks](../tests/test_resident_model.py) exercise the actual CUDA runner and verify diffusion-before-secretion and secretion order in a shared voxel.

Run `make check` for host component tests and `make check-analysis` for snapshot format checks. On a CUDA node, `make check-gpu` runs the device checks and repeated model loads. Run `PYTHONPATH=python python3 tests/test_python_bindings.py` to compare compact snapshots with legacy output, including active growth and cell removal. See the [benchmark evidence](benchmarks/spheroid/README.md) for the large-run comparisons.
