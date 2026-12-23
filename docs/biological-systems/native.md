# Native directory and ownership map

[Architecture index](README.md) · [Model packages](studies.md) · [Migration sequence](../biological-systems-implementation-plan.md#4-delivery-order)

## Placement rule

Choose the outer directory by **who owns the work**, then the inner directories by **what changes together**. A reusable formula knows its operands. A mechanism knows what its state means. A population pass knows where the rows live and when to execute. A backend knows how to reach the hardware. The same biological term can appear at these boundaries, with only one owner of each calculation or state transition.

## Production paths

Follow one row from named inputs through preparation to the numerical update. The [population chemistry phase](../../src/simulation/population/phenotype/chemistry/advance.cpp) captures the opening pools and runs the operations in their existing order. The split uses ordinary headers in the same Kokkos dispatch. Biological state remains with its domain owner.

| Mechanism | Host configuration and packing | Live state and operations |
| --- | --- | --- |
| Reaction chemistry | [Records](../../src/cell_model/chemistry/network.h), [reader](../../src/config/cell/chemistry/network.cpp), [signals](../../src/engine/setup/chemistry/signals.cpp), [inventory](../../src/engine/setup/chemistry/inventory.cpp) and [reaction table](../../src/engine/setup/chemistry/reactions.cpp) | [Species bindings](../../src/simulation/cell/chemistry/species_binding.h), [requests](../../src/simulation/cell/chemistry/reaction_inputs.h), [allocation](../../src/simulation/cell/chemistry/allocation.h) and [commit](../../src/simulation/population/phenotype/chemistry/commit.h) |
| Replication and repair | [Fork reader](../../src/config/cell/replication/forks.cpp), [fork packing](../../src/engine/setup/replication/forks.cpp) and [repair packing](../../src/engine/setup/replication/repair.cpp) | [Licensing](../../src/simulation/cell/replication/origins/licensing.h), [fork progression](../../src/simulation/cell/replication/forks/progress.h), [pulse labels](../../src/simulation/cell/replication/labeling/label.h), [replication](../../src/simulation/population/phenotype/replication/advance.h) and [repair](../../src/simulation/population/phenotype/replication/repair.h) |
| Cell fate | [Checkpoint](../../src/config/cell/fate/checkpoint.cpp), [mitosis](../../src/config/cell/fate/mitosis.cpp), [apoptosis](../../src/config/cell/fate/apoptosis.cpp) and [setup](../../src/engine/setup/fate) | [Entry](../../src/simulation/cell/fate/checkpoints/entry.h), [spindle progression](../../src/simulation/cell/fate/mitosis/progression.h), [caspase state](../../src/simulation/cell/fate/apoptosis/intrinsic.h) and [commitment event](../../src/simulation/population/phenotype/fate/apoptosis.h) |
| Expression and translation | [Synthesis reader](../../src/config/cell/expression/translation.cpp), [generated reactions](../../src/engine/setup/expression/translation.cpp) and [chromatin packing](../../src/engine/setup/expression/chromatin.cpp) | [Variation](../../src/simulation/cell/expression/variation.h), [translation](../../src/simulation/cell/expression/translation.h), [chromatin](../../src/simulation/population/phenotype/expression/chromatin.h) and [ATP budget](../../src/simulation/cell/metabolism/budget.h) |
| Metabolism and uptake | [Reader](../../src/config/cell/metabolism/read.cpp) and [packing](../../src/engine/setup/metabolism/pack.cpp) | [Cell metabolism](../../src/simulation/cell/metabolism), [membrane exchange](../../src/simulation/population/transport/membrane), [shared supply](../../src/simulation/population/transport/supply) and [flux consumers](../../src/simulation/population/phenotype/metabolism) |
| Mechanics | [Configuration](../../src/config/cell/mechanics/read.cpp) and [plate setup](../../src/engine/setup/population/plate_position.h) | [Contact](../../src/simulation/cell/mechanics/contact), [motion](../../src/simulation/cell/mechanics/motion), [plate](../../src/simulation/cell/mechanics/plate), [attacks](../../src/simulation/population/mechanics/attacks) and [springs](../../src/simulation/population/mechanics/springs) |
| Fields | [Field setup](../../src/engine/setup/field/pack.cpp) | [Mesh](../../src/simulation/field/mesh), [boundaries](../../src/simulation/field/boundary), [fluid](../../src/simulation/field/fluid), [diffusion](../../src/simulation/field/diffusion), [chemistry](../../src/simulation/field/chemistry) and [Thomas arithmetic](../../src/simulation/primitives/numerics/thomas.h) |
| Population lifecycle | [Population packing](../../src/engine/setup/population/population.cpp) and [measurements](../../src/engine/setup/population/cell_measurements.cpp) | [Seeding](../../src/simulation/population/lifecycle/seeding), [division](../../src/simulation/population/lifecycle/division/daughter.h), [removal](../../src/simulation/population/lifecycle/removal), [lineage](../../src/simulation/population/lifecycle/lineage), [capture](../../src/simulation/population/output/capture) and [restart](../../src/simulation/population/output/restart) |

The [packed profile](../../src/simulation/cell/chemistry/profile.h) assembles the records. The [dependency check](../../scripts/check_boundaries.py) rejects imports of that aggregate by local mechanisms and imports of the full host network by its constituent records. The [resident view](../../src/simulation/population/storage/chemistry/resident.h) still coordinates the optional chemistry columns and their transfers. Its split, relocation and checkpoint methods preserve the existing state order.

The following design sketch includes possible future subdivisions. Use the table above for current filenames.

## Target tree

```text
src/
  main.cpp  python_module.cpp         entry points into the same engine
  extensions/                         extension contracts and registration
  numerics/                           existing shared vector math
  field/                              host microenvironment and physical inputs
    mesh/  boundary/  supply/  fluid/
  cell_model/                         named host declarations
    chemistry/
      species.h  reaction.h  regulation.h
    expression/
      transcription.h  translation.h
    replication/
      licensing.h  forks.h  recovery.h
    fate/
      checkpoint.h  mitosis.h  apoptosis.h
  config/
    cell/
      chemistry/
        species.cpp  reaction.cpp  regulation.cpp
      expression/
        transcription.cpp  translation.cpp
      replication/
        licensing.cpp  forks.cpp  recovery.cpp
      fate/
        checkpoint.cpp  mitosis.cpp  apoptosis.cpp
    initial/                          measured rows and starting populations
  engine/
    run.cpp  resident_population.cpp  clocks and coordination
    setup/
      chemistry/
        species_table.h  inventory.cpp  reactions.cpp  signals.cpp
      expression/
        translation.cpp  transcription.cpp
      replication/
        forks.cpp  repair.cpp
      fate/
        gates.cpp  mitosis.cpp  apoptosis.cpp
      population/
        columns.cpp  initial_state.cpp
  simulation/
    primitives/                       pure values and local equations
      identity/
        species_id.h  field_id.h  reaction_id.h
      quantities/
        amount.h  concentration.h  measure.h
      regulation/
        hill_response.h  factor_product.h
      reactions/
        term.h  kinetics.h  reaction.h  extent.h
      allocation/
        requests.h  proportional.h  redistribution.h  workspace.h
      transport/
        permeability.h  carrier.h  flux.h
      stochastic/
        draw_key.h  binomial.h  count.h
      time/
        hazard.h  duration.h
      inheritance/
        partition.h
    cell/                             domain behavior and state transitions
      rules/
        evaluate.h
      chemistry/
        species_binding.h  regulation.h  reaction_inputs.h  profile.h
      expression/
        promoter.h  chromatin.h  translation.h  turnover.h
      metabolism/
        uptake.h  oxidation.h  carbon.h  atp.h  biomass.h
      replication/
        origins/  forks/  repair/  labeling/
      fate/
        cycle/  checkpoints/  mitosis/  apoptosis/
      mechanics/
        contact/  plate/  motion/
    field/                            resident data and numerical updates
      mesh/  diffusion/  boundary/  chemistry/  fluid/
    population/
      storage/
        chemistry/  expression/  replication/  fate/  mechanics/
      phenotype/
        chemistry/  cycle/  interactions/
      transport/
        membrane/  supply/
      mechanics/
        contacts/  springs/  attacks/
      lifecycle/
        seeding/  division/  removal/  lineage/
      output/
        capture/  restart/
    spatial/                          bin membership, indexing and row exchange
  output/                             external formats and file publication
  checkpoint/                         archive protocol and input identity
  gpu/                                execution, buffers, peer operations
    cuda/  sycl/  multi_gpu/
```

This tree shows how the library can grow. Each proposed file needs real callers. For small cohesive owners, keep the equation, parameters and transition beside each other. Create a nested directory once a second responsibility needs its own dependency boundary. Do not split a header merely because another type name exists. Use repository-relative includes rooted at `src`, e.g. `simulation/primitives/regulation/hill_response.h`. A path expresses ownership. Preserve public names unless a migration explicitly changes them.

Keep top-level entry headers such as [simulation/field.h](../../src/simulation/field.h) small. The field and cell guidance calculation share [fiber direction](../../src/simulation/field/mesh/fiber.h). The dependency check now rejects direct or transitive field imports of cell biology with no exceptions. Keep [extension requirements](../../src/extensions/plan.h) at the existing setup boundary. Selecting another combination of supported model inputs needs no registration there.

## First extraction in file order

Start in [reaction_inputs::modulation](../../src/simulation/cell/chemistry/reaction_inputs.h). The existing callers now share an ordered product and a mathematical response. The adapter still selects the signal.

1. [`apply_positive_hill`](../../src/simulation/primitives/regulation/hill_response.h) accepts the running factor, a positive signal and half value in matching units, the exponent and the direction. It preserves the division order and exponent-one fast path.
2. [`factor_product`](../../src/simulation/primitives/regulation/factor_product.h) traverses a borrowed range in order. Empty ranges return one. A nonpositive activating signal stops evaluation immediately. A nonpositive inhibiting signal leaves the factor unchanged.
3. [Chemistry regulation records](../../src/simulation/cell/chemistry/regulation.h) preserve the packed `chemical_regulator` and `regulator_range` layout. [Setup](../../src/engine/setup/chemistry/network.cpp) still resolves names and checks units. The product borrows `reaction_inputs` as a reader and passes scalar response parameters directly.
4. [Host tests](../../tests/cpp/primitives/regulation/test_regulation.cpp) check both response directions, termination, packed sizes and the distinct behavior-rule calculation. The existing callers in [protein synthesis](../../src/simulation/cell/expression/translation.h), [allocation](../../src/simulation/cell/chemistry/allocation.h), [lesion repair](../../src/simulation/cell/replication/repair/lesions.h) and the [population phase](../../src/simulation/population/phenotype/chemistry/advance.cpp) retain their original update order.

The first two headers must compile independently of the third. The phase keeps its existing dispatch, state and synchronization. An analyst adding one more use of a supported response changes the profile alone. A contributor adding a new mathematical law can find the equation without opening the scheduler.

## Dependency rules

| Owner | May depend on | Keep out |
| --- | --- | --- |
| Primitive leaf | Precision, host/device annotation, standard device-safe math and explicitly named smaller value types | YAML, named host models, cell state, Kokkos dispatch, field storage, files and vendor APIs |
| Cell mechanism | Primitive values, local state, domain parameters and small borrowed operand views | Whole resident population, field ownership, model setup and writers |
| Field mechanism | Primitives, mesh, field-local data and existing execution adapters | Cell-specific rate laws and phenotype headers. The transport pass connects cell demand to field supply. |
| Named model and parser | Host declarations and input validation. Parser may read host model types. | Device allocations, kernel launchers and a dependency from the model back to parsing |
| Host setup | Model declarations, packed records, checked indices, validation and source context | Owning runtime trajectories or a second implementation of a rate law |
| Resident storage | Packed types, state columns and narrow row views | Parsing, biological defaults and experiment-specific scheduling |
| Population and spatial passes | Participating views, lifecycle operations, Kokkos and execution adapters | Model authorship, hardcoded case names and direct vendor calls |
| Capture and restore | Explicit state transfer and versioned records | Recomputing biology in a writer, reading mutable device state after capture |

Enforce new boundaries prospectively. Generate a list of existing dependency exceptions with owners before moving anything. Check direct includes and transitive reachability, including relative paths. Reject cycles and new exceptions. Test both a permitted consumer and a fixture where a regulation leaf transitively imports population state. Apply visibility checks to compiled sources as well as public headers. A folder called `detail/` is internal to its enclosing owner and has no callers outside it.

## File-by-file migration of the current cell directory

This index accounts for the 41 original headers in [simulation/cell](../../src/simulation/cell). Names in the first column omit `.h`. Retain specialized data when sharing an equation would erase meaning. Move code only in the implementation step that exercises it.

| Original files | Owners and split | First review |
| --- | --- | --- |
| `reaction_kinetics` | Pure response to `primitives/regulation/`. Signal lookup and phase eligibility to `cell/chemistry/reaction_inputs.h`. Algebraic laws to `primitives/reactions/`. | A1, A3 |
| `rules` | Keep the cross-behavior evaluator in `cell/rules/evaluate.h`. The chemistry product and the behavior rule use different aggregation laws. | A1 characterization |
| `chemistry_parameters` | Split by the ownership table below. Keep a composition header for the concrete packed profile only. | A1–A3 |
| `chemical_allocation`, `counted_binding` | Request scratch and the two allocation policies to `primitives/allocation/`. Keep discrete refunds and product accounting with their chemical consumers. | A3 |
| `chemical_seed`, `initial_measurement` | Input records stay independent of packed chemistry. Apply initial state at `population/lifecycle/seeding/` through the owning type. | A2 |
| `chromatin`, `production_variation`, `protein_synthesis`, `synthesis_state` | Accessibility and promoter history under `cell/expression/`, ATP budget and biomass under `cell/metabolism/`. | A3, B3 |
| `metabolism`, `metabolic_parameters`, `atp_rates`, `biosynthesis` | Exchange formulas to `primitives/transport/`. Preserve uptake, carbon, oxygen, ATP and yield policies in `cell/metabolism/`. | B2 |
| `random_bits`, `random`, `binomial`, `molecule_events` | Draws and count conversion in `primitives/stochastic/`. Preserve caller-specific purposes, eligibility and funding. | B3 |
| `phase_duration`, `molecular_checkpoint`, `mitosis`, `intrinsic_apoptosis` | Duration math in `primitives/time/`. Domain transitions under their respective `cell/fate/` directories. | B3 |
| `replication_state`, `replication_forks`, `fork_label`, `fork_polymerase`, `fork_recovery`, `fork_response` | Template, origin, fork, recovery and pulse states remain in `cell/replication/`. Split into its subdirectories by state lifetime. | B3 |
| `dna_damage`, `lesion_repair` | `cell/replication/repair/` owns lesion inventory, generation and funded repair. Keep damage sources independent of the selected cell-cycle gate. | B3 |
| `forces`, `motion`, `axial_extent`, `plate_parameters`, `plate_attachment`, `cell_footprint`, `live_extrusion` | `cell/mechanics/{contact,motion,plate}/` holds local geometry and transitions. Pair enumeration and cross-cell commits stay in population passes. | B4 |
| `biology`, `biology_updates`, `phenotype_and_interactions` | Split response math, growth, motion and cycle decisions by consumer. Move lineage records to a small shared record header used by capture and lifecycle. | B3–B4 |

### Split the large records at the actual seams

| Existing home | Destination and rule |
| --- | --- |
| [chemistry_parameters.h](../../src/simulation/cell/chemistry/profile.h) | Move `chemical_term` and rate-law data to reaction leaves. The domain signal enumeration and its index stay with the signal adapter. Partition rules, promoter state, repair, fork, mitosis and death records go beside their respective consumers. Only `cell/chemistry/profile.h` assembles the concrete `chemical_profile`. No child record may include its enclosing profile. |
| [intracellular_chemistry.cpp parser](../../src/config/cell/chemistry/network.cpp) | Keep `configure_intracellular_chemistry` as the coordinator. Move `read_regulators`, `read_forks`, `read_apoptosis` and `read_mitosis` into the corresponding subdirectories. The parser validates shape and syntax. |
| [native setup](../../src/engine/setup/chemistry/network.cpp) and [reaction packing](../../src/engine/setup/chemistry/reactions.cpp) | Keep the current entry points. Move signal resolution, inventory checks and reaction packing together with their narrow inputs. Keep generated protein reactions in expression setup. Verify the identity and order of every generated term. |
| [resident chemistry](../../src/simulation/population/storage/chemistry/resident.h) | Extract borrowed row views and owner-specific initialization, transfer and reset operations. Keep one allocation for each actual quantity. A convenience façade must not copy all pointers into every new function. |
| [intracellular update](../../src/simulation/population/phenotype/chemistry/advance.cpp) | Preserve Kokkos dispatch and the order of chemical commitments. Make per-owner calls read clearly. Splitting a file must not create a launch, a barrier or a new array. |

### Where one piece of state goes

For a hypothetical refractory period after a commitment, the declaration and unit in minutes live in `cell_model/fate/checkpoint.h`. Parsing reads the named option. Setup resolves its phase and guards. `simulation/cell/fate/checkpoints/refractory.h` owns setting, expiring and resetting the deadline. The corresponding resident storage allocates only enabled state. The phase reads eligibility. The lifecycle calls the owner's inheritance and cleanup operations. Capture records the deadline and the checkpoint stream transfers it. A caller that wants only eligibility never sees all resident columns. No directory other than the owner implements deadline arithmetic.

## Build and test layout

The [Make rules](../../make/engine.mk) list host input and setup directories separately from device field and population directories. Register a new directory in the appropriate list before adding a translation unit. The boundary test checks every source, including nested sources, against the selected backend.

1. Keep primitive headers header-only. For new compiled directories use explicit source lists grouped by host, Kokkos and backend target in Make. Preserve the extension catalog, special include flags, host compiler and CUDA/SYCL driver selection. Validate every tracked `.cpp` against exactly one applicable class, including optional targets, entry points and backend-specific exclusions. Compare dry-run commands before and after. Do not recursively compile the entire tree.
2. Mirror the responsibility in tests. Use `tests/cpp/primitives/regulation/` for host arithmetic, `tests/python/api/chemistry/` for typed inputs and `tests/python/integration/chemistry/` for end-to-end behavior. Add a paired study under `tests/python/tools/` for profile composition. Register new files in [tests.mk](../../make/tests.mk) and CI before moving old cases. Compare collected test IDs and counts, with no duplicate registrations.
3. Move a definition and its callers in the same change. Use one temporary forwarding include only when an external consumer needs it. Never retain two definitions. Validate a clean CLI, extension, incremental rebuild and the source and wheel packages. [MANIFEST.in](../../MANIFEST.in) includes nested headers and sources but Make still determines what is compiled.
4. Measure headers independently, the changed host target, device rebuilds, actual kernel resource usage and native outputs. Keep profiler runs separate from timed runs. Record both the cost of an unused feature and the active cost for equivalent work.

## Evidence from the first boundary

At `c4f8ce4`, a scan of quoted project includes under `src/` found 207 headers and 88 translation units. Sixteen files directly included `chemistry_parameters.h`. A total of 38 translation units could reach it transitively. The scan resolves relative paths and `-Isrc` without preprocessing conditions. These are candidates for rebuilds. Use actual dependency files from each backend to establish which ones rebuild.

I compared three isolated translation units with Apple Clang 21, C++20 and `-MM`. All compiled with their target header first. Counts include the selected header and exclude system headers.

| Experiment | Project headers | Meaning |
| --- | ---: | --- |
| Include current `reaction_kinetics.h` | 5 | Pulls in chromatin and the shared parameter declarations. |
| Move the same header under regulation and fix its include paths | 5 | Renaming the path alone did not isolate the math. |
| Extract a small `HillResponse` header depending only on precision and host/device annotation | 3 | The isolated curve can be tested without either biological header. |

For a two-factor chemistry response I varied the first input over 0, 0.01, 0.5, 1, 2 and 10, the exponent over 1, 2 and 2.3 and both response directions independently. The second signal was 0.72, with half value 0.3 and power 2. All 72 combinations matched the original product bit for bit in each host precision at `-O3`. Preserve the original short circuit for a zero activating signal in the production extraction. This probe establishes a smaller isolated dependency set. It did not change the full application or establish faster build or GPU times.
