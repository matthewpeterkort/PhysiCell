# Historical PhysiCell host cell storage audit

This audit describes the old CPU cell objects. The current single-GPU simulator uses a 184 B resident cell record plus separate locations, indexes, and scratch. See the [current device allocation breakdown](docs/gpu-space-decisions.md#current-slab-build).

This report records the layout before the first two cuts below. After the dead fields and secretion-cache compaction, the same Clang probe reports **1,424 bytes inline**. See the [removal ledger](REMOVALS.md) for the implementation.

The audited host `Cell` was **1,520 bytes inline** on Apple Clang, arm64, libc++, with 8-byte alignment. Its vectors and smart pointers also refer to heap storage. This audit covers the inherited BioFVM agent, the cell itself, and every member of its embedded records. It also accounts for the main allocations made on the cell's behalf. All proposals keep FP64. Sizes refer to this build's ABI. GPU layouts and savings are design estimates.

## What to borrow

| Reference | Pattern to use here |
|---|---|
| UE5 MassEntity | Run over batches of the data each phase needs. Share configuration and allocate optional components according to feature use. Apply structural changes between passes. Use a small set of meaningful storage layouts and rate-table keys. [MassEntity overview](https://dev.epicgames.com/documentation/unreal-engine/overview-of-mass-entity-in-unreal-engine) · [Sparse elements](https://dev.epicgames.com/documentation/unreal-engine/API/Runtime/MassEntity/FMassCommandAddElements) |
| Unity Entities | Use enable masks for frequently changing states without moving a cell between storage groups every time its flags change. Shared data works best when many cells use the same value. [Enableable components](https://docs.unity.cn/Packages/com.unity.entities@1.0/manual/components-enableable-intro.html) · [Shared components](https://docs.unity.cn/Packages/com.unity.entities@1.0/manual/components-shared-introducing.html) |
| Cabana and CUDA | Use structure-of-arrays for hot fields. Consider arrays of small structure-of-arrays blocks for CPU SIMD once measured. Keep accessors independent of the physical layout so the GPU can use contiguous reads across threads. [Kokkos and Cabana layouts](https://kokkos.org/kokkos-core-wiki/usecases/SoA-and-AoSoA-with-Cabana.html) · [CUDA memory access guidance](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#coalesced-access-to-global-memory) |
| LAMMPS and CUDA CUB | Use spatial bins, compact index ranges, and contiguous neighbor storage. Use tested scan, sort, and selection primitives for counts, offsets, and packing. PhysiCell needs directed contacts in their existing traversal order because rules consume them. [LAMMPS neighbor storage](https://docs.lammps.org/stable/Developer_par_neigh.html) · [CUB device primitives](https://nvidia.github.io/cccl/unstable/cub/api/device.html) |

The storage target is a stable cell ID, a dense local slot, columns for individual state, shared model tables, and optional columns or edge pools for features. Cell ID and slot have different lifetimes. A compaction updates the ID-to-slot mapping and repairs or invalidates slot references at the existing phase boundary. At the proposed population scale use a globally unique wide ID and a narrow slot only where the local partition bound permits it. A global ID expansion is a cost in the budget.

## Exact inline reconciliation

| Record or direct members | Inline bytes |
|---|---:|
| `Basic_Agent` | 304 |
| `Cell` direct pointers and mechanics indices | 24 |
| `Custom_Cell_Data` | 48 |
| `Cell_Functions` | 72 |
| `Cell_State` | 112 |
| `Phenotype` | 928 |
| `Cell` direct flags, padding, displacement | 32 |
| **Total** | **1,520** |

Byte counts below include explicit padding rows. Vector and smart-pointer rows count only their inline handles. Table proposal labels are **Keep**, **Share**, **Sparse**, **Derived**, **Scratch**, or **Remove**. Removals refer to behavior in this retained checkout. Out-of-tree C++ clients that directly access public data members would need an API migration.

Run the Clang record-layout probe from the historical tree under review. The command uses Homebrew's OpenMP headers on macOS.

```sh
printf '#include "core/PhysiCell.h"\nstatic_assert(sizeof(PhysiCell::Cell) > 0, "cell layout");\n' |
  clang++ -std=c++11 -I. -I"$(brew --prefix libomp)/include" \
    -Xclang -fdump-record-layouts -x c++ -c -o /tmp/physicell-cell-layout.o -
```

## Cell direct members

Source [Cell layout](https://github.com/matthewpeterkort/PhysiCell/blob/df0cf2b4831c0599767801ecda43842f66451fd5/core/PhysiCell_cell.h#L174) and [motion and bin updates](https://github.com/matthewpeterkort/PhysiCell/blob/df0cf2b4831c0599767801ecda43842f66451fd5/core/PhysiCell_cell.cpp#L787). Field pairs are grouped only when they have the same disposition.

| Field | Bytes | Disposition and constraint |
|---|---:|---|
| `definition_` | 8 | **Share.** Model row key. Preserve identity through inheritance, division and type changes. Verify its relationship to `type` before unifying them. |
| `container` | 8 | **Share.** Context per partition. The current host accessor also supplies lazy binding. |
| `current_mechanics_voxel_index` | 4 | **Derived cache.** Spatial membership at the last committed bin update. Keep a cached slot while readers require that membership. |
| `updated_current_mechanics_voxel_index` | 4 | **Scratch.** Next bin, computed during movement and committed later. Use a phase buffer or compute at commit with the same boundary handling. |
| `custom_data` | 48 | See custom data below. |
| `functions` | 72 | See callbacks below. |
| `state` | 112 | See mechanics state below. |
| `phenotype` | 928 | See phenotype below. |
| `is_out_of_domain` | 1 | **Keep.** Pack a status bit. Out-of-domain and activity are separate predicates in this code. |
| `is_movable` | 1 | **Keep.** Use a type default and mutable bit or override. Runtime lifecycle and interactions can disable it. |
| Outer alignment before `displacement` | 6 | **Remove with layout.** Separate columns or pack status bits with other status fields. |
| `displacement` | 24 | **Scratch.** Neighbor force calculation needs a local delta. Wall and membrane callbacks also exchange this vector and the neighbor prefilter preserves its final value. Change the callback contract before shortening its lifetime. |

## Basic_Agent, 304 bytes

Source [agent layout](https://github.com/matthewpeterkort/PhysiCell/blob/df0cf2b4831c0599767801ecda43842f66451fd5/BioFVM/BioFVM_basic_agent.h#L63), [construction and binding](https://github.com/matthewpeterkort/PhysiCell/blob/df0cf2b4831c0599767801ecda43842f66451fd5/BioFVM/BioFVM_basic_agent.cpp#L64), [coefficient refresh](https://github.com/matthewpeterkort/PhysiCell/blob/df0cf2b4831c0599767801ecda43842f66451fd5/BioFVM/BioFVM_basic_agent.cpp#L148) and [secretion consumers](https://github.com/matthewpeterkort/PhysiCell/blob/df0cf2b4831c0599767801ecda43842f66451fd5/BioFVM/BioFVM_basic_agent.cpp#L330).

| Field | Bytes | Disposition and constraint |
|---|---:|---|
| vtable pointer | 8 | **Remove from device state.** Keep host polymorphism where the host API needs it. Dispatch GPU phases through supported model keys. |
| `microenvironment` | 8 | **Share.** Context per field or partition. Standalone BioFVM agents can bind a different field. |
| `selected_microenvironment` | 4 | **Remove.** Declaration only in the retained C++ tree. |
| `current_microenvironment_voxel_index` | 4 | **Remove.** Declaration only. The active field lookup uses `current_voxel_index`. |
| `volume` | 8 | **Derived cache candidate.** Consolidate with the canonical cell total after checking setter, initial binding, conversion, and standalone-agent behavior. The secretion solver currently reads this base value. |
| `volume_is_changed` | 1 | **Keep until the coefficient cache is gone.** Pack a dirty bit or use a phase refresh with equivalent invalidation. |
| `current_voxel_index` | 4 | **Derived cache.** Diffusion-grid voxel for sensing and secretion. The mechanics mesh has its own resolution and membership. |
| `owned_rates` | 8 | **Remove from the cell path after binding migration.** This fallback owns rate vectors for standalone agents before aliasing the phenotype. Keep equivalent ownership for those agents. |
| `owned_internalized` | 8 | **Remove from the cell path after binding migration.** Same fallback ownership for molecular vectors. |
| `cell_source_sink_solver_temp1` | 24 | **Scratch or derive.** Per-substrate source term from secretion, target density, and volume ratio. |
| `cell_source_sink_solver_temp2` | 24 | **Scratch or derive.** Per-substrate denominator. Preserve sequential accumulation and the effective refresh point. |
| `cell_source_sink_solver_temp_export1` | 24 | **Sparse or derive.** Gross export used by internalized accounting. This consumer is gated by the tracking option. Keep its arithmetic distinct from normalized export. |
| `cell_source_sink_solver_temp_export2` | 24 | **Scratch or derive.** Voxel-normalized export. Validate normalization and floating-point operation order. |
| `previous_velocity` | 24 | **Keep.** Adams–Bashforth motion reads it on the next update. |
| `is_active` | 1 | **Keep.** A packed status bit for activity and secretion. |
| `secretion_rates`, `saturation_densities`, `uptake_rates`, `net_export_rates` | 32 | **Remove pointer aliases from packed cells.** Select the correct substrate columns or overlay rows directly. Keep the values where the model can change them. |
| `internalized_substrates`, `fraction_released_at_death`, `fraction_transferred_when_ingested` | 24 | **Remove pointer aliases from packed cells.** Use a molecular component and type configuration, with optional allocated payload. |
| `ID` | 4 | **Keep and widen for global scale.** Public identity appears in output and contact graphs. Set reuse and checkpoint rules explicitly. |
| `index` | 4 | **Derived.** Use the dense row being processed as the slot. External references may need an ID-to-slot map. Current swap deletion already changes this field while preserving ID. |
| `type` | 4 | **Keep.** Compact model key in device state. Preserve the numeric type seen by output and rules. |
| `position`, `velocity` | 48 | **Keep.** FP64 columns. Current velocity is reset after movement in the stock integration, but callbacks and snapshots can observe it at defined points. |
| Alignment after the two flags and after `type` | 14 | **Remove with layout.** Three, seven, and four bytes in this ABI. |

**Secretion gate.** Current cached coefficients refresh on the existing binding and volume invalidation paths. Always recomputing from live inputs can change when a rule takes effect. Match the reference refresh behavior first, or make any intended timing change explicit and test it separately. Keep stable cell order within each occupied voxel so successive updates have the same ordering. The CUDA path also owns a separate packed upload batch. Removing the inline cache alone leaves that batch's peak memory. [Existing batch and order](https://github.com/matthewpeterkort/PhysiCell/blob/df0cf2b4831c0599767801ecda43842f66451fd5/BioFVM/BioFVM_microenvironment.cpp#L942)

## Custom_Cell_Data, 48 bytes

Source [custom data layout](https://github.com/matthewpeterkort/PhysiCell/blob/df0cf2b4831c0599767801ecda43842f66451fd5/core/PhysiCell_custom.h#L95) and [copy-on-write schema operations](https://github.com/matthewpeterkort/PhysiCell/blob/df0cf2b4831c0599767801ecda43842f66451fd5/core/PhysiCell_custom.cpp#L75).

| Field | Bytes | Disposition and constraint |
|---|---:|---|
| `schema` | 16 | **Share, already done on CPU.** Replace the shared pointer in device state with an inherited schema key. Names, units, flags and string lookup map belong to host schema metadata. GPU rule inputs can use pre-resolved column IDs. |
| `scalar_values` | 24 | **Keep values.** Use columns keyed by schema or model. Each cell can write its own values. Use a default and overlay only if mutation is rare enough to repay the lookup. |
| `vector_values` | 8 | **Sparse, already optional on CPU.** Use shared shape metadata and per-field columns or a packed offset/value pool when lengths vary. Preserve conserved values through division, ingestion and type conversion. |

## Cell_Functions, 72 bytes

Source [callback layout](https://github.com/matthewpeterkort/PhysiCell/blob/df0cf2b4831c0599767801ecda43842f66451fd5/core/PhysiCell_phenotype.h#L498), [cell construction and conversion](https://github.com/matthewpeterkort/PhysiCell/blob/df0cf2b4831c0599767801ecda43842f66451fd5/core/PhysiCell_cell.cpp#L1018), and [phase logic](https://github.com/matthewpeterkort/PhysiCell/blob/df0cf2b4831c0599767801ecda43842f66451fd5/core/PhysiCell_cell_container.cpp#L166).

| Field | Bytes | Disposition and constraint |
|---|---:|---|
| `instantiate_cell` | 8 | **Share.** Host construction policy. GPU birth uses a model recipe and a device allocation pass. |
| `volume_update_function` | 8 | **Share.** Use volume-law selector plus per-cell disable state. Ingestion can clear it. |
| `update_migration_bias` | 8 | **Share.** Select chemotaxis mode by recipe, with lifecycle controls. Death and some transitions clear it. |
| `update_phenotype` | 8 | **Share.** Model recipe with a disable bit or supported override. Ingestion and other lifecycle paths can change it. |
| `update_velocity` | 8 | **Share.** Run the selected mechanics law over participating cells. Preserve custom callback support through an explicit port boundary. |
| `add_cell_basement_membrane_interactions` | 8 | **Share or sparse.** Optional wall or membrane handler selected by recipe. |
| `calculate_distance_to_membrane` | 8 | **Share or sparse.** Same feature. Its displacement result needs an explicit output in a port. |
| `set_orientation` | 8 | **Share.** Orientation policy by recipe. The persistent orientation remains individual. |
| `cell_division_function` | 8 | **Share or sparse.** Division policy by recipe, with runtime disable state. |

## Cell_State, 112 bytes

Source [state layout](https://github.com/matthewpeterkort/PhysiCell/blob/df0cf2b4831c0599767801ecda43842f66451fd5/core/PhysiCell_cell.h#L147), [neighbor and pressure writes](https://github.com/matthewpeterkort/PhysiCell/blob/df0cf2b4831c0599767801ecda43842f66451fd5/core/PhysiCell_standard_models.cpp#L586), [interaction signals](https://github.com/matthewpeterkort/PhysiCell/blob/df0cf2b4831c0599767801ecda43842f66451fd5/core/PhysiCell_signal_behavior.cpp#L950), and [batch removal](https://github.com/matthewpeterkort/PhysiCell/blob/df0cf2b4831c0599767801ecda43842f66451fd5/core/PhysiCell_cell.cpp#L1132).

| Field | Bytes | Disposition and constraint |
|---|---:|---|
| `attached_cells` | 8 | **Sparse, already lazy on CPU.** Move edges into an optional indexed pool. Preserve detach order, symmetry and removal cleanup. |
| `spring_attachments` | 24 | **Sparse.** Pool edges for cells that participate. Automated springs and attack-created spring links are separate consumers, so an automated-springs toggle alone cannot remove them. |
| `neighbors` | 24 | **Derived cache.** Contiguous directed adjacency from the last mechanics pass. Some rules and snapshots read it between passes. Preserve order, snapshot lifetime and pruning of removed cells. |
| `orientation` | 24 | **Keep values.** Three fixed FP64 coordinates, with no per-cell vector allocation. Used by polarized division and output. |
| `simple_pressure` | 8 | **Keep as mechanics output.** Rules read the most recent completed mechanics value. May be an optional column for a profile that has no readers, including output. |
| `number_of_nuclei` | 4 | **Keep or sparse.** Default one, fusion can change it. Preserve the counter range for models that use fusion. |
| `total_attack_time` | 8 | **Sparse.** Real accounting on attacked cells. Reset and expose the same default at division and output. |
| `contact_with_basement_membrane` | 1 | **Remove candidate.** Built-in code initializes false and exposes it to signals and output. No later built-in writer found. Preserve default output and an explicit override path if custom callbacks set it. |
| Alignment before attack time and tail | 11 | **Remove with layout.** Four internal bytes and seven tail bytes in this ABI. |

## Phenotype, 928 bytes

The embedded records below sum to 920 bytes. The division and removal flags take the other eight bytes with alignment. Sources [phenotype layout](https://github.com/matthewpeterkort/PhysiCell/blob/df0cf2b4831c0599767801ecda43842f66451fd5/core/PhysiCell_phenotype.h#L710), [cycle and death behavior](https://github.com/matthewpeterkort/PhysiCell/blob/df0cf2b4831c0599767801ecda43842f66451fd5/core/PhysiCell_phenotype.cpp#L265), [built-in volume laws](https://github.com/matthewpeterkort/PhysiCell/blob/df0cf2b4831c0599767801ecda43842f66451fd5/core/PhysiCell_standard_models.cpp#L467), and [snapshot readers](https://github.com/matthewpeterkort/PhysiCell/blob/df0cf2b4831c0599767801ecda43842f66451fd5/modules/PhysiCell_MultiCellDS.cpp#L746).

| Embedded member | Inline footprint |
|---|---:|
| `cycle` | 80 B, including `data` at 48 B and `asymmetric_division` at 24 B |
| `death` | 48 B |
| `volume` | 136 B |
| `geometry` | 32 B |
| `mechanics` | 120 B |
| `motility` | 120 B |
| `secretion` | 104 B |
| `molecular` | 80 B |
| `cell_integrity` | 24 B |
| `cell_interactions` | 152 B |
| `cell_transformations` | 24 B |

### Lifecycle

| Record and field | Bytes | Disposition and constraint |
|---|---:|---|
| Phenotype `flagged_for_division`, `flagged_for_removal` | 2 | **Keep or scratch.** Phase-local flags or queued events. Preserve simultaneous-event behavior and queue flush points. |
| Phenotype alignment before `cycle` | 6 | **Remove with layout.** Pack event flags or store them by phase. |
| Cycle `pCycle_Model` | 8 | **Share.** A model key for the currently executing cycle or death model. |
| Cycle_Data `pCycle_Model` | 8 | **Share after a semantic check.** Resolve topology from one row if both pointers identify the same effective model. Inheritance can copy phase data independently, so test inherited and custom models before merging the keys. |
| Cycle_Data `transition_rates` | 24 | **Keep values where mutable.** Shared model rows with overrides or flat per-cell columns for commonly modified rates. Flatten nested vectors using model-owned phase offsets. Keep the order of candidate transitions. |
| Cycle_Data `current_phase_index` | 4 | **Keep.** A narrow index requires an explicit maximum for supported models. |
| Cycle_Data alignment before the timer | 4 | **Remove with layout.** Put indices and timers in separate columns. |
| Cycle_Data `elapsed_time_in_phase` | 8 | **Keep.** Fixed-duration branches depend on it. |
| Asymmetric_Division `asymmetric_division_probabilities` | 24 | **Share or sparse.** Defaults can share a type row. Rules can write individual probabilities and the division handler can update them. An optional overlay must preserve both. |
| Death `configurations` | 16 | **Share, already done on CPU.** Device rows hold death parameters and model keys. The current configuration owns the live references to shared death-rate records. |
| Death `rates` | 24 | **Keep values where mutable.** Apoptosis and necrosis rates can change under rules or the oxygen-dependent model. Store common death-rate columns or use a measured override scheme. |
| Death `dead` | 1 | **Keep.** Pack a state bit. Dead cells can remain present and participate in interactions. |
| Death alignment before model index | 3 | **Remove with layout.** |
| Death `current_death_model_index` | 4 | **Keep or sparse.** The active death-model index affects parameter selection and output. Narrow only after defining a model limit and sentinel. |

### Volume and geometry

| Record and field | Bytes | Disposition and constraint |
|---|---:|---|
| Volume `configured_rates` | 16 | **Share, already done on CPU.** A GPU row key selects the four doubles. A type conversion can retain the old rates, so do not resolve solely from current type. |
| Volume `total` | 8 | **Derived cache candidate.** The standard update sums cytoplasmic and nuclear volumes. Preserve when this total becomes observable and how division and setters scale it. Hot radius and secretion consumers may justify the cache. |
| Volume `fluid` | 8 | **Keep.** The solver advances total fluid and distributes it. Re-summing compartment fluid can change rounding. |
| Volume `fluid_fraction` | 8 | **Derived candidate.** The standard update computes it using a guarded denominator, but initialization and zero-volume paths assign it. Preserve those cases and output. |
| Volume `nuclear` | 8 | **Derived cache candidate.** It feeds the next step's fluid split. Preserve the old-step value across scaling and entry callbacks before dropping it. |
| Volume `nuclear_fluid` | 8 | **Keep for parity.** The last distributed value is used in fusion, scaling and composition bookkeeping. |
| Volume `nuclear_solid` | 8 | **Keep.** Independently integrated biomass. |
| Volume `cytoplasmic` | 8 | **Derived candidate.** Standard update sums cytoplasmic solid and fluid. Replay scale, fusion and ingestion arithmetic before replacing the field. |
| Volume `cytoplasmic_fluid` | 8 | **Keep for parity.** The last split is used in fusion and scaling. Derive from total fluid and nuclear fluid only after testing all write paths. |
| Volume `cytoplasmic_solid` | 8 | **Keep.** Independently integrated biomass. |
| Volume `calcified_fraction` | 8 | **Keep or sparse.** Evolving state, initialized from XML and visible in output. The stock volume laws assign it differently. |
| Volume `rupture_volume` | 8 | **Keep or sparse.** Absolute threshold depends on the individual volume at state entry and on subsequent scaling. |
| Volume `target_solid_cytoplasmic` | 8 | **Keep for parity.** The standard law recomputes it, but the basic law consumes the stored value. Division, fusion and target setters write it and snapshots expose it. |
| Volume `target_solid_nuclear` | 8 | **Keep.** Changes over the cycle and during division, fusion and conversion. |
| Volume `target_fluid_fraction` | 8 | **Share or override.** Often set by type or death-entry mode. Preserve conversion and user-supplied state semantics. |
| Volume `target_cytoplasmic_to_nuclear_ratio` | 8 | **Share or override.** Model/default or phase-specific value. Preserve its independent assignment at conversion and death. |
| Geometry `radius` | 8 | **Derived cache.** Cache once per volume update and feed dense mechanics columns. Repeated force evaluations should not repeat a power operation. |
| Geometry `nuclear_radius`, `surface_area` | 16 | **Derived candidates.** Output can reconstruct them when no other consumer requires the cached value. Preserve the specific formulas and initialization/write points. |
| Geometry `polarity` | 8 | **Share or override.** Default by model where equivalent. Division uses the value, so preserve any runtime variation. |

### Mechanics and motility

| Record and field | Bytes | Disposition and constraint |
|---|---:|---|
| Mechanics `cell_cell_adhesion_strength`, `cell_cell_repulsion_strength` | 16 | **Share or override.** These are writable behavior parameters. Keep dense columns when rules change them frequently. |
| Mechanics `cell_BM_adhesion_strength`, `cell_BM_repulsion_strength` | 16 | **Sparse or share.** Wall or membrane parameters with behavior and export readers. Preserve existing model defaults and writes. |
| Mechanics `cell_adhesion_affinities` | 24 | **Share or override.** Type-indexed values with per-cell setters. Prefer sparse overrides when most rows equal the defaults. |
| Mechanics `relative_maximum_adhesion_distance` | 8 | **Share or override.** A correctness input for contact range and the spatial prefilter. |
| Mechanics `maximum_number_of_attachments` | 4 | **Share or sparse.** Optional attachment configuration. Keep model-specific caps and runtime overrides. |
| Mechanics alignment before elastic constant | 4 | **Remove with layout.** |
| Mechanics `attachment_elastic_constant`, `attachment_rate`, `detachment_rate` | 24 | **Share or sparse.** Used by attachment or spring phases. Preserve behavior mutation and attack-created attachments. |
| Mechanics `relative_maximum_attachment_distance`, `relative_detachment_distance`, `maximum_attachment_rate` | 24 | **Remove.** Declarations and constructor writes only in the retained C++ tree. The active springs code uses other fields. |
| Motility `is_motile` | 1 | **Keep.** Lifecycle updates can disable motility. A mask avoids storage moves on toggles. |
| Motility alignment after `is_motile` | 7 | **Remove with layout.** |
| Motility `persistence_time`, `migration_speed`, `migration_bias` | 24 | **Share or override.** Start from a trait/default row. Keep fields mutable where model rules or callbacks change them. |
| Motility `migration_bias_direction` | 24 | **Keep values or make scratch after tracing readers.** Use three fixed coordinates. Existing callbacks and snapshots can observe the stored vector. |
| Motility `restrict_to_2D` | 1 | **Share or keep a bit.** The direction sampler branches on it, so preserve its effective value per cell. |
| Motility alignment after `restrict_to_2D` | 7 | **Remove with layout.** |
| Motility `motility_vector` | 24 | **Keep values.** Three coordinates persist between random direction updates. Dense fixed-size columns remove per-cell heap allocation. |
| Motility `chemotaxis_index`, `chemotaxis_direction` | 8 | **Share or override.** Recipe selects the gradient and sign. Preserve per-cell variations if a model supports them. |
| Motility `chemotactic_sensitivities` | 24 | **Share or sparse.** Per-substrate weights. Keep overrides because the behavior API can write them. Preserve rate and gradient iteration order. |

### Transport, molecular state, and interactions

| Record and field | Bytes | Disposition and constraint |
|---|---:|---|
| Secretion `pMicroenvironment` | 8 | **Share.** Field handle in context or a compact field key where needed. Current code uses it for lazy binding and sizing. |
| Secretion `secretion_rates`, `uptake_rates`, `saturation_densities`, `net_export_rates` | 96 | **Share defaults and keep values where mutable.** Use substrate-by-slot columns for active channels or sparse override rows where writes are rare. Model rules and lifecycle paths alter rates. |
| Molecular `pMicroenvironment` | 8 | **Share.** Same field context. Preserve synchronization to the selected field. |
| Molecular `internalized_total_substrates` | 24 | **Sparse.** Allocate individual amounts for models or cells that can carry them. Built-in division, fusion, ingestion, release, signals and output still touch these arrays, so disabled tracking alone is an insufficient guard. |
| Molecular `fraction_released_at_death`, `fraction_transferred_when_ingested` | 48 | **Share or sparse.** Store common fractions by model or as defaults plus overrides. Preserve explicit edits and output shape. |
| Cell_Integrity `damage` | 8 | **Keep or sparse.** Stateful damage participates in interactions and rules. |
| Cell_Integrity `damage_rate`, `damage_repair_rate` | 16 | **Share or override.** Model parameters with behavior access. |
| Cell_Interactions `apoptotic_phagocytosis_rate`, `necrotic_phagocytosis_rate`, `other_dead_phagocytosis_rate` | 24 | **Share or override.** Common reaction parameters, with rule writes. |
| Cell_Interactions `live_phagocytosis_rates`, `attack_rates`, `immunogenicities`, `fusion_rates` | 96 | **Share type-pair defaults and keep overrides.** Victim susceptibility can vary too. Preserve lookup by resolved type row and updates through rules. |
| Cell_Interactions `attack_damage_rate`, `attack_duration` | 16 | **Share or override.** Values can be read and set through the behavior API. |
| Cell_Interactions `pAttackTarget` | 8 | **Sparse.** Only active attacks need a reference. Use a validatable cell handle and keep the target lifetime safe through deletion and compaction. |
| Cell_Interactions `total_damage_delivered` | 8 | **Keep or sparse.** Accumulates actual work and is exported and read as a signal. Can remain nonzero after an attack ends. |
| Cell_Transformations `transformation_rates` | 24 | **Share or sparse.** Share type-to-type defaults. Keep rule changes and the existing transform order and state semantics. |

## Heap, shared storage, and peak memory

Let `m` be the number of substrates, `n` the number of types, `p` the phase count, and `l` the number of cycle links. These are **logical payloads at exact capacity**, with 8-byte doubles, pointers, and 24-byte vector headers on this host. Some allocations are optional. Use capacities and allocator accounting in measurements.

| Storage beyond the inline object | Payload or accounting rule |
|---|---|
| Basic_Agent temporary coefficient vectors | `32m` bytes for the four value arrays. The 96 bytes of inline vector headers are already counted. At five substrates the group is **256 bytes per cell** inline plus heap payload. |
| Ownership fallbacks during Basic_Agent construction and initial binding | Up to seven heap vector headers plus `56m` bytes of payload while both owned rate and molecular groups exist. Rate and molecular bind operations release the fallback owners. Record construction peaks separately. |
| Secretion, molecular, chemotaxis sensitivity arrays | `32m + 24m + 8m` bytes when all are populated. Across these groups and the coefficient caches, the total is `96m`, or **480 bytes** at five substrates. |
| Type-indexed arrays | `56n` bytes when adhesion affinities, four interaction rows, transformation rates and asymmetric division probabilities all have one FP64 entry per type. Check row lengths for the chosen model. |
| Cycle and death rates | About `24p + 8l` bytes for nested transition vector headers plus values, and eight bytes per death rate. Topology, shared death parameters and volume-rate rows are charged to shared tables. |
| Orientation and two motility vectors | 72 bytes when all three three-coordinate vectors are allocated. |
| Custom fields | Eight bytes per scalar. For vectors, include the optional vector-container allocation, 24 bytes per vector header, and eight bytes per stored vector element. Names and schema maps are charged once per unique schema. |
| Neighbor and spring lists | Eight bytes per allocated host pointer slot. Ordinary attachments also have an optional heap vector header. Count reserved capacity, which can remain after the current neighbor count falls. For packed device adjacency, account for offsets and edge capacity as well as indices. |
| Allocation and population storage | One heap-allocated object per cell today, allocator overhead, and its owning slot in the dense population vector. A sparse ID-to-slot table or slot generation is a cost in the new layout. |
| Outside the cell object | The spatial index and mechanics probe, queues, secretion grouping and staging, diffusion fields and halos, snapshot buffers, shared schemas and parameters, and allocator slack. These are separate contributions to peak memory. |

For the case with five substrates, **1,520 inline + 480 substrate-related payload = 2,000 bytes** before type-indexed arrays, neighbors, lifecycle arrays, three-coordinate vectors, custom values, or allocator overhead. This is a conditional subtotal based on populated arrays. The audit did not measure heap capacities, peak RSS or peak VRAM. [Agent allocation](https://github.com/matthewpeterkort/PhysiCell/blob/df0cf2b4831c0599767801ecda43842f66451fd5/BioFVM/BioFVM_basic_agent.cpp#L191) · [Phenotype allocation](https://github.com/matthewpeterkort/PhysiCell/blob/df0cf2b4831c0599767801ecda43842f66451fd5/core/PhysiCell_phenotype.cpp#L1049) · [Host mechanics probe](https://github.com/matthewpeterkort/PhysiCell/blob/df0cf2b4831c0599767801ecda43842f66451fd5/core/PhysiCell_cell_container.cpp#L123)

## Which work earns its place

| Priority | Change | Measurable acceptance check |
|---|---|---|
| 1 | Delete two unused agent indices and three write-only mechanics numbers. **32 bytes of named fields** are candidates before remeasuring ABI layout. Evaluate the constant basement membrane signal separately because it has public readers. | Recompile the size probe. Compare built-in mechanics, boundary and output fixtures with the current binary. |
| 2 | Remove or narrow secretion coefficient storage. Start with the internalized-only export cache or an exact reference implementation that reproduces cache refresh and stable voxel order. Account for the existing GPU upload buffers too. | Compare shared-voxel field output, changes to secretion rules, volume, timestep and binding, plus internalized mass balance. Report full-loop time and peak allocated bytes independently. |
| 3 | Make one canonical dense mechanics layout. Move stable ID, position, motion history and mechanics inputs into columns. Eliminate the same-field copies when the last legacy reader moves. Pack the directed neighbor snapshot in an ordered pool. | Compare force, pressure, contact order, rules that read old contacts, movement across bins, and next-step coordinates. Verify removal and compaction with several cells leaving in one phase. |
| 4 | Share lifecycle and type-pair defaults and allocate optional payload by model feature. Prefer a few related rows with bounded sparse overrides. Keep frequently changing per-cell values dense. | Measure override frequency, active feature populations, lookup cost and peak memory. Compare type conversion, all death phases, conserved custom data, spring and attack state, and snapshot labels and values. |
| 5 | Switch the CPU reference and CUDA slice to the same data contract. Keys become narrow local indices where bounded and device code consumes flat tables. Keep phase boundaries and numeric update order in the initial port. | Check exact parity on deterministic fixtures where attainable. Document ensemble tolerances and random draw mapping before changing execution order. Measure peak VRAM with the field, edges, scratch, and staging all in the same run. |

A concrete planning example uses **280 bytes per cell** for selected dense FP64 columns. That is 16 bytes for stable ID, type and flags, 72 for three position/velocity vectors, 24 for persistent motility, 120 for the existing fifteen volume doubles, 8 for radius, 8 for volume-rate and cycle keys, 16 for cycle/death phase and the timer, 8 for pressure, and 8 for two cached bin indices. This worksheet covers those columns. Add orientation, mutable overlays, custom data, contacts and all scratch separately. At 50 billion cells that subset alone would be **14 TB**.

Size sparse columns against actual participation. An FP64 value costs eight bytes in a dense column. One sparse entry with a 32-bit owner slot and a separate FP64 value column costs 12 bytes before lookup structures and spare capacity. With that encoding, the payload alone breaks even at two-thirds participation. A dense lookup table or a sort buffer lowers that threshold. Clustered feature use by type may favor a separate dense block for that type.

Keep the initial fixtures deterministic and include both a small exact-output case and a large throughput case. Physically reordering cell iteration can change the thread-local random draws even when the equations stay the same. Also preserve separate diffusion and mechanics grids and the snapshot distinction between a previous contact list and a fresh neighbor query. [Random-number implementation](https://github.com/matthewpeterkort/PhysiCell/blob/df0cf2b4831c0599767801ecda43842f66451fd5/core/PhysiCell_utilities.cpp#L143) · [Cell timestep](https://github.com/matthewpeterkort/PhysiCell/blob/df0cf2b4831c0599767801ecda43842f66451fd5/core/PhysiCell_cell_container.cpp#L146)

## Pre-port closeout

The completed host changes removed the dead fields, compacted secretion coefficients, made the three fixed-coordinate fields inline, flattened cycle rates, and removed transient molecular allocations at cell construction. The latest three changes reduce heap allocations. The inline probe remains **1,424 bytes** on this host.

| Remaining area | Decision for the port |
|---|---|
| Motion and spatial ownership | Start the GPU port with canonical position, velocity history, radius and mechanics inputs. Include sensing and force evaluation in the same resident slice. The current host probe duplicates six double columns and a pointer per entry, or 56 bytes per packed cell before capacity and offsets. Retire the copy as its consumers migrate to canonical columns. |
| Contacts and lifecycle events | Make the directed contact snapshot and adjacency a packed index pool. Preserve traversal order and retain the contact snapshot until its last rules consumer. Resolve competing writes to the same cell before committing events. Reuse the existing division and removal phase boundaries. |
| Per-type recipe, identity, and dispatch | Put callback selection, field handles, rate tables and schema metadata behind model IDs. Keep stable global IDs separate from local slots. Retain explicit lifecycle flags and test each mutable callback override. |
| Optional state and mutable parameter tables | Measure model participation and actual override frequency. Allocate molecular amounts, attachment edges, attack state and custom payload by feature. Each omitted component needs defined defaults in rules, events, and output. Keep actively varying rates in dense columns. |
| Substrate transport and cache lifetime | Keep the field and solver data resident. Form coefficients from the correct version of the inputs at the existing refresh points. Keep stable within-voxel order. Compare scratch space and retained state before changing cache lifetime or fusing transport passes. |
| Derived physical values | Remove duplicated totals, radii, and geometry caches from the device contract only when there is an explicit owner, a correct read point, and parity evidence for volume scaling and events. Keep FP64 in the initial port. |
| Precision and model reduction | Compare precision variants only after the storage and execution baseline is stable. Treat fewer cell states, fewer contacts, or coarser regions as model changes that need their own validation. |

Move the first mechanics slice to CUDA with the output, memory, and ordering checks above. Further changes to the host object should serve a reader needed by that slice or fix a demonstrated correctness problem. This keeps the CPU reference available and limits code that would otherwise be replaced during the port.

## Historical hybrid CUDA sensing

The retired hybrid timestep deduplicated voxel requests for built-in chemotaxis. The GPU evaluated the gradient stencil in FP64. CPU motility read the compact result through the existing gradient interface. Later reads outside the batch could materialize the original mechanics snapshot even after diffusion advanced. Standalone BioFVM tests still exercise these gradient epochs.

ARC job `11661995` compared the previous hybrid build with sparse sensing on one A100. Each side ran five alternating trials with eight CPU threads, a 20,000-cell input, 1,048,576 voxels, five substrates, 200 diffusion ticks, and snapshots disabled. The median simulation loop fell from 2.774 s to 2.182 s. The whole process fell from 8.88 s to 8.15 s. Field plus gradient traffic fell from 1,560 MiB to 70 MiB, with zero full-field downloads on this workload. Secretion still moved about 486 MiB on each side. A separate CUDA fixture matched 71 snapshot and graph files byte-for-byte.

This slice uses one extra device copy of the field per gradient epoch to preserve late reads. The snapshot occupies 40 MiB on this fixture, plus request and result buffers. These are allocation sizes for the sensing path. Peak VRAM was outside this measurement.

## Historical hybrid mechanics storage and indexing

The pair-force rows carry the existing stable cell ID. Shared motion uses it to validate that a dense slot still represents the same cell after CPU interactions. This removes the separate host identity vector for shared motion. The CPU still assigns IDs and owns the population.

CUDA pairs share adhesion affinity rows by cell type. A cell with a different value gets an override row. This retains exact FP64 values, including values changed by rules. For three types and no overrides, the affinity payload is 72 bytes per batch instead of 24 bytes per cell.

CUDA retains the mechanics voxel centers, ordered neighbor bins, and ordered cell membership between batches. The host compares the actual lists in order and sends a replacement when they change. Empty bins skip the distance check because they contribute no pair forces or contacts. Voxel reach remains a dynamic input. Local integration fixtures check force values and contact order with shared and overridden affinities. The CUDA fixture also checks expected transfer bytes when the layout is reused. A100 timing and peak VRAM measurements are scheduled for the integrated port.

The bundled model has zero net export rates. When no active cell has cached export coefficients, the combined secretion path omits the export column from both host staging and device storage. At five substrates this removes 40 bytes per active row from each copy of the batch. A transition to a nonzero export or a cached signed zero restores the column at the existing coefficient refresh point. The local secretion fixture compares the field against the CPU reference across changes in rates, export, and voxel membership.

Pair-force positions now occupy a separate device column that motion updates in place. The next force pass compares its host inputs against the last motion output and patches changed rows. If those inputs match, it reuses all 24 position bytes per cell on the device. Host events, slot changes, and population growth remain safe because any differing coordinates are uploaded before the next force calculation. The host still reads positions and owns cell lifetime.

The resident secretion path stores coefficients in active-cell order. CUDA builds a sorted base of packed voxel and row keys. A small membership change replaces only the affected voxel lists. A device bitmap marks the superseded base groups so each voxel and substrate has a single writer. The row index preserves the sequence of updates within a voxel. Unchanged membership reuses both lists. Initialization and changes beyond the patch budget rebuild the base. The current budget caps changed voxel entries and replacement rows at one eighth of the active population, up to 4,096. The host still stages the active rows and scans the keys to assemble replacement lists when membership changes. The integrated run will measure the crossover between patching and a full rebuild.

Pair forces and motion now share a single location row on the device. Its three position coordinates and two voxel IDs occupy 32 bytes per slot, down from 56 bytes split between position and motion output buffers. When a full secretion layout rebuild matches the last device motion result, CUDA generates keys from the resident diffusion voxel IDs and skips the 8-byte key upload per active cell. Verify placement against the host because division, compaction, and interactions can change it. The host still owns the cells, updates both grids, and refreshes secretion coefficients. The 8-byte increase in the host's input location row supplies the voxel IDs when the device needs a correction.

CUDA builds contact offsets from the per-cell force results using a prefix sum with reusable scratch. This skips the upload of one 32-bit offset per cell plus a sentinel when there are contacts. Empty graphs skip the scan and carry no device offsets. The host still needs its own contact offsets and contact results until event application moves to the device.

## Resident timestep storage

The resident standalone path keeps one device location row per slot and uses indexed links for both voxel memberships. Mechanics preserves the reference bin insertion and swap-removal order. Diffusion bins keep ascending dense row order so secretion arithmetic within each voxel follows the reference. CUDA selects rows whose voxel changed and commits those moves. The regular timestep requires no population sort. Models with destructive interactions sort proposed event keys by stable cell ID before committing conflicting writes. The linked-bin and population commits run on the device and serialize their mutations. Spring graphs, attack state, conserved custom data, and snapshot buffers allocate when their model enables them.

The base 64-bit layout budgets **604 bytes per reserved slot**. The cell state uses 384 bytes, its location uses 32, the two voxel links use 24, and the mechanics inputs, force results, and moved-row indices use 164. This excludes field and voxel storage, CUDA scratch, type data, and optional feature arrays. The default allocation reserves 50% growth, with a minimum of 64 slots. The resident arrays allocate that capacity once.

## Host cache audit after the CUDA port

ARC job `11664894` measured the 393,216-voxel, five-substrate fixture at each startup boundary. Host RSS was about 383 MiB after tissue setup. CUDA context initialization added 191 MiB, mostly file-backed and shared mappings. At the end of the run the CUDA process used 1.5 MiB more anonymous host memory than the CPU process. RSS stayed flat after the first CUDA timestep. The pre-cut peak was 580 MiB of host RSS. CUDA allocations are measured in VRAM separately.

| Storage | Reader and lifetime | Disposition |
|---|---|---|
| Second host AoS density buffer and second host SoA density buffer | Repository-wide search found only constructors, resize calls, and writes. The retained solvers use the primary SoA buffer. The explicit solver that needed a previous field was already removed. | Deleted in all modes. The two allocations represented 39 MiB of doubles and row headers on this fixture, before allocator overhead. |
| Host gradient payload, snapshot, and stamps | Classic mechanics uses the host gradient accessors. Fully resident motility samples the device field, and MultiCellDS writes no gradients. | Resident startup defers the host payload. An explicit host gradient request creates it on demand. The payload and nested vector headers represented 99 MiB before allocator overhead. Epoch snapshots and stamps already allocate on demand. |
| Diffusion-grid face and Moore neighbor lists | Cartesian LOD uses fixed strides. Resident secretion uses device bins. The only Moore-list readers use the separate mechanics mesh. MultiCellDS writes centers and volumes. | Skip both lists on the resident diffusion mesh. The lists represented at least 64 MiB of indices and headers before allocation slack and overhead. The mechanics mesh still supplies its ordered topology. |
| Primary host AoS and SoA density buffers | Initial-condition loading writes AoS, the first reference LOD step fills SoA, and the GPU uploads SoA. The current snapshot writer reads the host layout. | Keep both for startup and snapshots. Releasing them after upload and restoring only the required layout on a snapshot would avoid retaining another 39 MiB of payload and row headers. That would reduce steady-state RAM. Lowering the startup peak requires a lighter initialization path. |
| Dirichlet values, activation flags, and node list | The CPU boundary API uses the tables. The resident model rejects fixed-concentration nodes, but setup still initializes dense per-voxel tables. | Dense boundary tables are the next large optional allocation. A shared default and sparse overrides would keep CPU boundary behavior and avoid the allocation for grids without fixed-concentration nodes. |
| Voxel records, coordinates, and mechanics setup | Initial cell placement, voxel volume, grid coefficients, and MultiCellDS require geometry. Mechanics bins and topology supply ordering at upload. | Keep the geometry needed by startup and export. On regular meshes, deriving voxel centers and volumes from the Cartesian axes could avoid storing a coordinate vector per voxel. Mechanics topology is small on this fixture. |
| Solver coefficients and feature scratch | Host LOD needs its coefficients for the initial solve. CUDA copies the coefficients at setup. Standalone BioFVM batch fixtures and CPU bulk sources allocate scratch when exercised. | Coefficients scale with the sum of grid axes. The native field retains a small duplicate host coefficient record. The resident timestep uses its own device buffers. |

On the same ARC fixture, job `11664909` measured peak host RSS after the cuts at **331 MiB for resident CUDA** and **357 MiB for classic CPU**, down from 580 MiB and 399 MiB respectively. Native CUDA integration and all resident snapshot and event fixtures passed. The deterministic snapshot fields still matched exactly, with a maximum absolute cell-value difference of `6.66e-16`. The populated CUDA run reported one initial field upload and zero field downloads.
