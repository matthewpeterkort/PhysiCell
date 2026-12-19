---
name: design-engine-features
description: Design, implement, refactor or review PhysiCell engine features. Use for model inputs, resident state, cell lifecycle, field exchange, shared C++/Kokkos kernels, snapshots and restart. Skip standalone literature review and Python-only assay analysis.
---

# Design PhysiCell engine features

Keep the simulation readable at two levels. The caller should show **when** an event happens. The type responsible for a feature should explain **what changes** and preserve its invariants.

## Find the owner before writing code

Read [engine ownership and execution](../../../docs/engine-architecture.md#ownership-and-execution). Trace one existing feature from input to output. Compare the current branch with its base when reviewing a PR. Use [resident_rule_state](../../../src/simulation/population/phenotype/rule_state.h) for column operations and [resident_attack_graph](../../../src/simulation/population/mechanics/attack_graph.h) for relationships that must survive a move.

In the current plan or review, name the quantity, units, lifetime, writer, consumers and the invariant a test will protect. Keep this short. Choose the smallest design that expresses the behavior.

- For a new coefficient in an existing equation, extend its typed parameters.
- For a stateless relationship, write a small host/device function on domain values. See [consume_nutrient](../../../src/simulation/cell/metabolism.h). Return the result to the calling phase. Keep file I/O, allocation, kernel launches and the full population view outside it.
- For independent state or lifecycle rules, give the feature a named type with operations that maintain those rules. Keep related data together in a focused header beside the subsystem. Let [state.h](../../../src/simulation/population/state.h) compose these views. Keep the implementation in the feature file. Derive transient quantities when cheap. Avoid a new persistent column for a value needed only during one phase.

## Put each decision at its boundary

1. Parse external inputs in the Python and native entry points that accept them. Exercise direct YAML too. Reject invalid units, missing required coefficients and incompatible combinations there. Resolve names and pack typed indices and parameters before launching kernels. Validate checkpoint compatibility at restore. Trust the resolved types inside the simulation.
2. Keep allocations with the existing host storage owner. Give device code a small borrowed view over just the columns it needs. Centralize optional storage and disabled behavior in that view or skip an entire disabled phase. Preserve real runtime checks such as available mass, capacity and concurrent writes.
3. Keep the timestep responsible for ordering. Let each phase consume explicit inputs and publish its result once. Share equations across backends. Keep backend operations in GPU adapters. When mechanisms interact, identify which phase owns each budget and whether consumers read the old or updated value.
4. Let output code serialize captured state. Retain archive order and the meaning of existing fields. Version an unavoidable format change and test its compatibility policy.

## Review division and relocation as different events

Use the existing `view.rule_state.inherit(parent, daughter)` and `view.rule_state.relocate(from, to)` calls in [lifecycle.cpp](../../../src/simulation/population/lifecycle.cpp) as the pattern. A lifecycle caller may pass slots, stable IDs or a split fraction. Keep feature-specific arithmetic, indexing, enable checks and event writes inside the responsible type.

| Quantity | Division | Relocation of a surviving cell |
| --- | --- | --- |
| [Hypoxia memory](../../../src/simulation/population/phenotype/hypoxia.h) | Copy the intensive value before any daughter type change | Preserve the value |
| [Intracellular amount](../../../src/simulation/population/storage/intracellular.h) | Partition once and check the two amounts sum to the original | Move the full amount once |
| [Lineage](../../../src/simulation/population/lineage.h) | Increment the generation, preserve the founder and emit one division with stable IDs | Preserve ancestry and emit no birth or loss |
| Per-step flux | Clear the new daughter's transient rates | Preserve the survivor's rates |

Trace seeding and later insertion, type changes, ingestion, death, removal, slot reuse, snapshots and restore where relevant. Check existing generic column copies before adding a transfer. A feature must have one writer per transition. The [non-tail removal regression](../../../tests/test_tumor_biology.py) forces a survivor into a vacated slot and checks ancestry, exposure and glucose together.

## Check the diff before handing off

- Read the shared callers. If a new feature adds a chain of pointer checks, a per-column loop or a biological equation there, move the behavior into the owning type. A wrapper accepting the entire `resident_view` and repeating those assignments still leaks the dependency. Remove the old path in the same change.
- Preserve types when moving code into a header. If an include cycle appears, extract the shared type or pass a narrower view. For example, pass [one cell’s metabolic flux row](../../../src/simulation/population/phenotype/metabolic_fluxes.h) to a consumer. The storage type alone calculates the offset. Reject a change that makes consumers reconstruct it from a raw pointer, width and slot.
- Read the feature alone. Its state transitions should be understandable without reconstructing them from the scheduler. Prefer direct typed calls. Avoid a generic callback registry, virtual dispatch or a catch-all feature container.
- Exercise the invariant with a small deterministic test. For state changes, force the relevant transitions, including a non-tail removal, disabled behavior and restart. Assert by stable ID. Test invalid input at the entry point.
- Run the affected native path and a coupled case with other features enabled. Follow [build guidance](../../../AGENTS.md#fast-iteration) and [calibrate-biology](../calibrate-biology/SKILL.md) for biological evidence. Report the tested backends, any remaining gaps and whether the change preserved the existing numerical behavior.
