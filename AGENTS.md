# Repository skills

For any simulator feature or engine review, read [design-engine-features](.agents/skills/design-engine-features/SKILL.md) before editing model inputs, resident state, kernels, lifecycle or output. Follow it again when reviewing the diff. Give each stateful feature a named type that owns its transitions. Keep shared phases focused on ordering. After a resume or compaction, read the file directly if its guidance is missing from context.

Model authors supply the biological inputs and decide where they apply. Use explicit fields, rates, thresholds, yields and couplings with units. Keep example values out of engine defaults. Only fit parameters or compare with studies when the user asks. A numerical test shows that the simulator follows its inputs. It cannot establish biological validity.

To make the following upstream skills available after cloning or switching branches, run `git submodule update --init --recursive`. Each submodule checks out the revision pinned by PhysiCell.

- For C++ implementation, modernization, and review, read [Trail of Bits' modern-cpp skill](.agents/skills/modern-cpp/plugins/modern-cpp/skills/modern-cpp/SKILL.md). [Upstream revision](https://github.com/trailofbits/skills/tree/c8b882174a4a67ef0ff56ea9eb1f02fd62e764e5/plugins/modern-cpp/skills/modern-cpp)
- For application-wide GPU porting and Nsight Systems profiling, read [NVIDIA's nsight-port-cpu-to-gpu skill](.agents/skills/nsight-port-cpu-to-gpu/skills/nsight-port-cpu-to-gpu/SKILL.md). [Upstream revision](https://github.com/NVIDIA/skills/tree/626c9593352f068759a77201ac3f3ea8c31a8098/skills/nsight-port-cpu-to-gpu)

## Source layout

[FlatBuffers schemas](src/schema/README.md) in `src/schema/*.fbs` define the configuration API. Regenerate bindings with `make flatbuffers`.

Use [Where to change the code](docs/engine-architecture.md#where-to-change-the-code) to locate model configuration, cell behavior, field updates, CUDA scheduling, and extension hooks.

Follow the [package rules and lifecycle call sites](docs/engine-architecture.md#extending-the-contracts) for every new system. Add independent `resident_*` owners by value to `resident_view`. Register snapshot names, units and accessors together in `io/snapshot/observations.h`. Keep `scripts/architecture_legacy.json` and any `architecture_legacy.json` under `tools/` absent. PC601 rejects the retired file even when empty.

Follow [chromatin](src/core/simulation/intracellular/storage/chromatin.h) for `foo_program` → `foo_storage` → `foo_binding` → `resident_foo`. Pack resolved inputs, own buffers and retained names in population storage, bind an empty or enabled borrowed view, and keep row transitions on that view. Assert `ParameterBinding` or `PersistentBinding` at setup. When profiles already own the parameters, follow [protein synthesis](src/core/simulation/intracellular/storage/protein_synthesis.h) and assert `ColumnBinding` with resolved requirements and the existing column allocator. Seed persistent rows once on the shared initialization and insertion path. For [plate state](src/core/simulation/mechanics/state/plate.h), distinguish base seeding, placement after position is known, and sparse measurements. Keep temporary Voronoi geometry in the [sheet workspace](src/core/simulation/mechanics/voronoi/workspace.h).

Keep mutable rows private. Allocate through verified binders and carry initialization provenance through shared seeding when imports already supplied complete rows. Declare host-only queues and workspaces with `host_lifetime` and assert `HostQueue` or `HostWorkspace` in `prepare_columns`. Follow the [lineage queue](src/core/simulation/population/storage/lineage.h) for population-owned storage with a bounded producer and an explicit drain.

Register chemistry members in `chemistry_owners`. Declare `changes_type`, `retains_genome` and `snapshot_type` on each owner. Test transitions through its `Lifecycle<Owner>` fixture and keep each required call in its named lifecycle function. Run `make check-resident` with the backend toolchain for host-side coverage of the shared Kokkos lifecycle.

Register each observation family once in `Snapshot_Observations`. Supply lazy names, units, component width, sharing policy and an accessor. Borrow the frame schema and row context. Check both rows and all components with independent sentinels.

Each simulation role can depend on itself. Across roles, `input/` and `setup/` may depend on `model/`, and `storage/` on `state/` and `device/`. Keep direct includes of `detail/` private to its parent subtree.

## Fast iteration

- Use a small independent Python calculation to check changes to equations.
- Reuse the built CLI or native Python extension for Python, YAML, and input data edits. Run the relevant check directly. These changes do not require a native rebuild.
- When a native change needs verification, build incrementally in the existing directory for that backend and precision. Keep compiler flags stable and reuse the installed Kokkos libraries and local SYCL kernel cache. Build the CLI or Python extension required by the check.
- Batch related native edits and run the targeted check on one backend first. Build the second backend and run broader regressions before handing off the native changes for review.

## Verification

Check the affected inputs through Python and direct YAML. For interacting mechanisms, trace one change through the cell and the shared field, check the resource balance and confirm the disabled case. Report what was tested, any gaps, and any input migration that changes older runs.
