---
name: design-engine-features
description: Design, implement or review PhysiCell features across Python and YAML inputs, C++ and Kokkos kernels, cell and field state, lifecycle, snapshots and restart.
---

# Design PhysiCell engine features

Keep the simulation readable at two levels. The caller should show **when** an event happens. The type responsible for a feature should explain **what changes** and preserve its invariants.

## Classify the mechanism

Find the first capability that cannot express the hypothesis. Start with experiment inputs, then try a Python recipe over existing records. Add schema and host lowering for permanent spelling, a focused primitive for new math, an existing state family or named owner for independent history, and a kernel or phase only for a distinct clock or synchronization requirement.

Combine the applicable checks. Use both native input paths for model changes.

| Change | Minimum verification |
| --- | --- |
| Experiment | Native preparation and expected observations |
| Shorthand | Equivalence to explicit inputs |
| Coefficient | Independent numerical expectation and disabled case |
| Primitive | Direct values, limits and precision |
| Regulator | Producer, units, sampling time and disabled observation |
| Persistent state | Initialization, division, relocation, type change and restart |
| Resource consumer | Competition, limited supply and conservation |
| Observable | Initial and live values, units, labels and optimized layouts |
| Relationship | Stable IDs, removal, relocation and reconstruction |

## Find the owner before writing code

Read [engine ownership and execution](../../../docs/engine-architecture.md#ownership-and-execution). Trace one existing feature from input to output. Compare the current branch with its base when reviewing a PR. Use [resident_rule_state](../../../src/core/simulation/population/phenotype/interactions/rule_state.h) for column operations and [resident_attack_graph](../../../src/core/simulation/mechanics/population/attacks/graph.h) for relationships that must survive a move.

In the current plan or review, name the quantity, units, lifetime, writer, consumers and the invariant a test will protect. Keep this short. Choose the smallest design that expresses the behavior.

- For a new coefficient in an existing equation, extend its typed parameters.
- For a stateless relationship, write a small host/device function on domain values. See [consume_nutrient](../../../src/core/simulation/cell/metabolism/uptake.h). Return the result to the calling phase. Keep file I/O, allocation, kernel launches and the full population view outside it.
- For independent state or lifecycle rules, give the feature a named type with operations that maintain those rules. Keep related data together in a focused header beside the subsystem. Let [state.h](../../../src/core/simulation/population/state.h) compose these views. Keep the implementation in the feature file. Derive transient quantities when cheap. Avoid a new persistent column for a value needed only during one phase.

## Put each decision at its boundary

1. Declare configuration fields in the [FlatBuffers schemas](../../../src/schema/README.md). Exercise both Python and direct YAML through shared C++ model preparation. Reject invalid units, missing required coefficients, unknown or removed keys and incompatible combinations. Keep FlatBuffers on the host. Resolve names and pack typed indices and parameters before launching kernels. Validate checkpoint compatibility at restore. Trust the resolved types inside the simulation.
2. Give the model author control over named fields, rates, yields, thresholds and couplings. State the units. Keep conservation, unit conversions and numerical bounds in the shared equation. Preserve inheritance. A child that omits `metabolism` inherits its parent's block. `Metabolism(uptake=[])` or `metabolism: {uptake: []}` clears it. A disabled mechanism must have no effect.
3. Keep allocations with the existing host storage owner. Give device code a small borrowed view over just the columns it needs. Centralize optional storage and disabled behavior in that view or skip an entire disabled phase. Preserve real runtime checks such as available mass, capacity and concurrent writes.
4. Keep the timestep responsible for ordering. Let each phase consume explicit inputs and publish its result once. Share equations across backends. Keep backend operations in GPU adapters. When mechanisms interact, identify which phase owns each budget and whether consumers read the old or updated value.
5. Let output code serialize captured state. Retain archive order and the meaning of existing fields. Version an unavoidable format change and test its compatibility policy.

## Review division and relocation as different events

Use the existing `view.rule_state.inherit(parent, daughter)` and `view.rule_state.relocate(from, to)` calls in [division](../../../src/core/simulation/population/lifecycle/division/daughter.h) and [relocation](../../../src/core/simulation/population/lifecycle/removal/relocate.h) as the pattern. A lifecycle caller may pass slots, stable IDs or a split fraction. Keep feature-specific arithmetic, indexing, enable checks and event writes inside the responsible type.

| Quantity | Division | Relocation of a surviving cell |
| --- | --- | --- |
| [Hypoxia memory](../../../src/core/simulation/population/phenotype/metabolism/hypoxia.h) | Copy the intensive value before any daughter type change | Preserve the value |
| [Intracellular amount](../../../src/core/simulation/intracellular/state/membrane.h) | Partition once and check the two amounts sum to the original | Move the full amount once |
| [Lineage](../../../src/core/simulation/population/lifecycle/lineage/events.h) | Increment the generation, preserve the founder and emit one division with stable IDs | Preserve ancestry and emit no birth or loss |
| Per-step flux | Clear the new daughter's transient rates | Preserve the survivor's rates |

Trace seeding and later insertion, type changes, ingestion, death, removal, slot reuse, snapshots and restore where relevant. Check existing generic column copies before adding a transfer. A feature must have one writer per transition.

## Check the diff before handing off

- Read the shared callers. If a new feature adds a chain of pointer checks, a per-column loop or a biological equation there, move the behavior into the owning type. A wrapper accepting the entire `resident_view` and repeating those assignments still leaks the dependency. Remove the old path in the same change.
- Preserve types when moving code into a header. If an include cycle appears, extract the shared type or pass a narrower view. For example, pass [one cell’s metabolic flux row](../../../src/core/simulation/population/phenotype/metabolism/fluxes.h) to a consumer. The storage type alone calculates the offset. Reject a change that makes consumers reconstruct it from a raw pointer, width and slot.
- Read the feature alone. Its state transitions should be understandable without reconstructing them from the scheduler. Prefer direct typed calls. Avoid a generic callback registry, virtual dispatch or a catch-all feature container.
- Test the smallest case that can expose an error. For instance, vary an uptake rate with release disabled and then enabled. Check that the product follows actual consumption under limited supply. Verify disabled behavior, invalid input and affected lifecycle transitions by stable ID.
- When equations change, compare the native path to a Python calculation with the same inputs. Run the nearest coupled case and check resource budgets and restart consistency. Follow the [build guidance](../../../AGENTS.md#fast-iteration) and report which backends ran.
