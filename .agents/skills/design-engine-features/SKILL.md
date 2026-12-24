---
name: design-engine-features
description: Design, implement, or review PhysiCell engine changes that affect model inputs, numerical kernels, resident state, cell lifecycle, snapshots, or restart.
---

# Design PhysiCell engine features

Follow the [task contract](../../../AGENTS.md). Stay inside the current
task's goal, allowed paths, and size cap. If a dependency falls outside
that contract, stop and report it.

Translate the requested behavior into an engine contract. Keep the scheduler
responsible for when work runs. Give each stateful feature a named type that
owns its transitions and preserves its invariants.

For biological changes, use [mechanistic-modeling](../mechanistic-modeling/SKILL.md)
during design and diff review. Start with two interventions the researcher
must be able to distinguish. If existing inputs and outputs already express
both, demonstrate them in a model. Add engine code only for the missing
behavior or a demonstrated defect.

## Trace the current path

Read [engine ownership and execution](../../../docs/engine-architecture.md#ownership-and-execution)
and [where to change the code](../../../docs/engine-architecture.md#where-to-change-the-code).
Follow the closest implementation from Python and direct YAML through
validation, packing, kernel execution, and its consumers. Read the actual
state, call sites, and tests. For a PR review, compare with the base branch.
Cover snapshots and checkpoint transfer if state or output changes.

For the affected behavior, identify the quantity and units, lifetime, sole
writer at each transition, consumers, and the invariant and failure case that
a test can distinguish. When phases interact, identify the commit point and
say whether each consumer sees the state before or after it. State which
existing behavior the change must preserve, including when it is disabled.

## Choose the smallest seam that owns the behavior

| Change | Default implementation |
| --- | --- |
| An additional coefficient in an existing equation | Extend the existing typed parameters. |
| A stateless equation or allocation rule | Use a focused host/device function on domain values. Pass the inputs it needs and return the result. Keep allocation, file I/O, and kernel dispatch at their current owners. |
| Persistent state with independent transitions | Give it a named type with operations for those transitions. Keep its layout, arithmetic, and transfer rules together. Use [rule state](../../../src/simulation/population/phenotype/interactions/rule_state.h) for a column example and the [attack graph](../../../src/simulation/mechanics/population/attacks/graph.h) for relationships. |
| A consumer across subsystems | Pass a typed value or borrowed view for just the columns and operations it needs. The owner computes offsets and controls mutation. For a shared budget, return the amount actually committed so the next phase can use it. |
| A configurable family of mechanisms | Reuse the same executable with typed parameters when the equations and invariants are shared. Add another mechanism type when the state or transition rules differ. Exercise a second materially different configuration before claiming reuse. |

Name the specific invariant, dependency, or measured cost that justifies a new
type, interface, kernel, or resident column. Derive transient values when
cheap. Use direct calls from shared phases. A wrapper around the full
`resident_view` still couples the consumer to the full state. If a header
cycle appears, extract the shared value type or narrow the dependency.

If two feasible designs differ in accuracy, memory traffic, or build cost,
prototype the smallest case that separates them. Compare against the current
implementation on the same inputs. Measure the relevant quantity, such as
timing error, bytes per cell, launches, or incremental rebuild time.
Recommend the design supported by those results. Leave choices about which
biology or assay to support to the model author or user.

## Preserve engine contracts

- Validate external inputs in Python and direct YAML as applicable. Resolve
  names and units during setup. Reject invalid values, unknown settings, and
  unsupported combinations there. Pass typed indices and parameters into
  kernels. Keep conservation, capacity, and concurrent-write checks where
  the live state is updated.
- Keep measured rates, yields, thresholds, and couplings in model input.
  Preserve inheritance and explicit disable semantics. For example, an omitted
  `metabolism` block inherits, while `Metabolism()` or
  `metabolism: {uptake: []}` clears it.
- Allocate through the existing host owner and give device code a phase-local
  view. Skip optional state and work when the mechanism is disabled. Share
  equations across backends and keep backend operations in GPU adapters.
- Keep snapshot writers on captured state. Preserve the order and meaning of
  existing serialized data. When a format change is necessary, version it and
  test which older inputs, readers, and checkpoints it supports.

## Trace the lifecycle

Cover the transitions the feature actually uses, including seeding and
scheduled insertion, division, relocation, type change, ingestion or fusion,
death, removal, slot reuse, and restore. Check generic column copies before
adding a transfer. Shared lifecycle code passes the slots, IDs, or split
fraction. The owning type performs its own update.

| State | On division | On relocation |
| --- | --- | --- |
| Intensive state such as hypoxia memory | Inherit the value before any daughter type change. | Preserve the value. |
| Conserved intracellular amount | Partition once. Verify that both amounts sum to the original. | Move the full amount once. |
| Lineage | Preserve ancestry and emit one division with stable IDs. | Preserve ancestry without emitting a birth or loss. |
| Per-step flux | Clear the daughter's value. | Preserve the survivor's value. |

## Verify behavior before handoff

- Use the smallest input that exposes the failure, such as two consumers
  over-requesting one pool or a division and relocation exercising the same
  columns. Test outcomes through the native entry point or production kernel.
  Use exact stable IDs for lifecycle assertions.
- When equations change, compare against an independent calculation using the
  same inputs. Refine the timestep or mesh when it can affect the conclusion.
  For coupled features, test relevant phase order, exhausted supply, and
  restart across a real transition. Check the disabled case and changed
  Python and YAML inputs.
- Read the diff from the caller and the owner. The caller should reveal the
  order and the owner should reveal the behavior. Check for duplicated writers,
  unnecessary state, and broad imports. Follow [the repo's build and verification guidance](../../../AGENTS.md#fast-iteration).
  Report the input a researcher can change, the observable it affects,
  the configurations and backends that ran, and what remains unverified.
