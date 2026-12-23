# Directory structure and composition

**A developer should know where to put the next change. An analyst should know which file changed the result.** The directory tree needs to answer both questions while preserving the existing host and device execution paths.

| Problem | Telltale sign | Design response |
| --- | --- | --- |
| Physical design | Editing a standalone equation rebuilds unrelated models. | Narrow the header dependencies and make source ownership explicit. |
| Module boundaries | A developer has to edit shared storage and a scheduler to add a pure rate law. | Separate reusable computation, state owners and orchestration. |
| Model composition | A researcher cannot tell which file supplied a parameter or why combining two studies changed it. | Use an ordered manifest with source records, explicit replacement and one owner per quantity. |

**Start with module boundaries.** A directory for each computational capability would put the same uptake event in transport, conservation, spatial fields and scheduling. Give the event one owner. Use the [fifteen capabilities](../biological-systems-implementation-plan.md#1-the-fifteen-capabilities-are-the-acceptance-criteria) as cross-cutting acceptance tests.

| If you are changing… | Start here |
| --- | --- |
| Running a model, comparing interventions or auditing saved results | [Analyst workflows](workflows.md) |
| A C++ equation, packed record, biological state, device pass, build target or restart | [Native ownership and file map](native.md) |
| A Python input, reusable profile, study, override, output or analysis | [Model packages and composition](studies.md) |
| A GPU workload, memory layout, kernel schedule or performance gate | [GPU execution and scalability checks](gpu.md) |
| An implementation milestone | [Bottom-up implementation plan](../biological-systems-implementation-plan.md#4-delivery-order) |
| The scope of the model | [Computational primitives and distinguishing experiments](../computational-primitives.md#family-index) |

The [production map](native.md#production-paths) lists the migrated entry points on `feature/well-mechanisms`. Design sketches also show possible future directories. Add a directory with its first implementation, tests and a named responsibility.

## Three changes the structure must make easy

| Change | Expected edit | Evidence of a bad boundary |
| --- | --- | --- |
| Add a regulation curve used by multiple reactions | Implement and test a pure function under `simulation/primitives/regulation/`. A selectable new curve also needs configuration, packing and public-input tests. | Editing membrane exchange, the scheduler, checkpoint layout or backend adapters for a stateless formula. |
| Add a pathway using existing rates and inventories | A module in the study library, an explicit reference in the study and a paired control. | Editing C++, a global pathway registry or a Python branch keyed by pathway name. |
| Introduce a new persistent refractory period | A named state owner beside its transition law, explicit input and lifecycle policy, a narrow resident view, required transfer and output code, replay tests. | A timer buried in the timestep, a shared parameters header or an analysis script that changes fate. |

## Ten terms that determine what goes where

Ranked by how strongly each affects the repository. The linked sources describe the original concepts. The last column applies them to PhysiCell.

| Term and source | Meaning for this problem | Ask the implementation agent to… |
| --- | --- | --- |
| 1. [Composition root · Mark Seemann](https://blog.ploeh.dk/2011/07/28/CompositionRoot/) | A small, identifiable place connects independently defined parts of a system. | Locate the study assembly point and the native setup entry. Keep wiring out of equation headers. |
| 2. [Direct dependencies · Bazel](https://bazel.build/concepts/dependencies) | Each component should name what it actually uses. | Reject a leaf that obtains a type through an unrelated aggregate header. |
| 3. [Target visibility · Bazel](https://bazel.build/concepts/visibility) | A boundary defines which other components may use an internal service. | Check allowed directory edges in CI and demonstrate one forbidden dependency fails. |
| 4. [Ports · libSBML](https://sbml.org/software/libsbml/5.18.0/docs/formatted/python-api/classlibsbml_1_1_port.html) | A module exposes named connection points to a containing model. | Distinguish shared ATP, an internal enzyme and a reported flux even if local names collide. |
| 5. [Hierarchical model composition · SBML](https://sbml.org/documents/specifications/level-3/version-1/comp/) | Larger models can be assembled from independently defined fragments. | Resolve both inline and modular studies to the same effective model. |
| 6. [Composition order · Hydra](https://hydra.cc/docs/advanced/defaults_list/) | The order of the configuration list affects the assembled result. | Preserve declared order, forbid implicit file discovery and report every replacement. |
| 7. [Package · Hydra](https://hydra.cc/docs/advanced/overriding_packages/) | A component's location in the assembled model can be distinct from its source file path. | Show that moving a file and updating its reference preserves its biological identity. |
| 8. [Self-contained header · LLVM](https://llvm.org/docs/CodingStandards.html) | A public C++ header compiles when included by itself. | Compile each new leaf first in a minimal translation unit with both precision modes. |
| 9. [Include What You Use · IWYU](https://include-what-you-use.org/) | A source file includes the declarations it uses directly. | Inspect compiler dependencies before and after splitting a header and remove accidental imports. |
| 10. [Acyclic source dependencies · C++ Core Guidelines SF.9](https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines) | C++ source dependencies should have an ordering even when biological reactions feed back on each other. | Reject new include cycles. Preserve legal feedback through committed state. |

### What carries over

- **Build systems** offer direct dependencies and visibility. Apply them to the existing Make build. A static include graph cannot establish device memory cost or legal biological update order.
- **Systems biology exchange formats** offer ports and hierarchical composition. Use the idea of explicit connections. Importing a component does not supply kinetics, an allocation policy or proof of conservation.
- **Experiment configuration systems** offer composition order and package placement. Make the effective values inspectable. PhysiCell should retain its explicit replacement checks even where other tools allow later files to win silently.

## What an experienced systems engineer would challenge

Measure the effect of an edit before deciding how many files to create. Start with real includes, generated dependency files, compile commands, public import sites, frozen plate bytes, resolved YAML, commit-time transfers, raw events and GPU traces. Ask a developer to find where two requests compete and an analyst to locate the source of a changed rate. Record wrong turns, unintended changes and successful completion.

Use Clang `-MM` for an isolated include test, actual host and device `.d` files for rebuild scope, a directory dependency check for forbidden edges, `make -n` for source classification and clean builds to catch omitted objects. Inspect the built source distribution and wheels. Check resolved model diffs, stable random draws, field and molecular ledgers and exact checkpoint replay. Use the [timing protocol](../biological-systems-brief.md#what-would-convince-us) to compare equivalent executions.

Moving files can break package discovery, scripts that bundle a subset of sources for the cluster, import paths, profile hashes and restart fingerprints. A directory also cannot enforce a dependency by itself. Treat an illegal include, an unregistered device source and a silent biological override as testable failures.

## Implementation prompt

> Design PhysiCell so a contributor can locate a behavior by its physical owner and a researcher can assemble a large experiment from independently editable files. Read the native and study maps here, the implementation plan and AGENTS.md. Work on one end-to-end change at a time. Begin with the regulation extraction and the matched study example. Keep the existing Make, Kokkos, Python and YAML entry points.
>
> Before moving code, record the owner, consumers, build target, transitive include set, active state and behavioral tests. Use nested domain directories for independent responsibilities. Keep the smallest useful contract at each boundary. Let configuration select supported mechanisms, native setup resolve identities, domain owners commit transitions and shared phases schedule work. Keep public names stable.
>
> Prototype competing layouts or composition rules whenever a reproducible experiment can decide between them. Compare a move alone against genuine dependency isolation, inline versus modular study resolution, and common versus rare large profiles. Measure rebuild scope, analyst task success, correctness, memory and throughput. Recommend the option supported by the results. Leave notation preferences, scientific allocation choices and acceptable tradeoffs that evidence cannot settle to the project owner.
>
> Deliver the first working slice with its file map, positive and negative boundary checks, the exact reference and candidate inputs, native parity and performance results, and the compatibility story for existing users. State any unverified claims. Avoid wholesale moves that cannot be reviewed independently.
