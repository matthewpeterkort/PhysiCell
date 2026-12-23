# Intracellular chemistry and DNA replication

This contract connects the [intracellular chemistry implementation plan](intracellular-chemistry-plan.md)
to the [replication implementation plan](replication-implementation-plan.md).
Chemistry can demonstrate
transport, reactions, and washout on its own. Replication adds a consumer
of those same pools. For the [OHSU reference assay](au565-gemcitabine.md),
the relevant inputs include normal nucleotides and an activated drug that
competes with them for incorporation. The engine resolves those species
from the model for each cell type.

## State and ownership

| Owner | State and outputs | Contract |
| --- | --- | --- |
| Intracellular pools | Soluble amounts in fmol per cell. Concentration in mM is derived from the current cell volume in µm³. | Own the only backing amount for each resolved species. Expose a cell-local read view and a bounded withdrawal operation. |
| Intracellular chemistry | Reaction parameters and realized fluxes in fmol per cell per min. | Commit reaction changes to the pools before replication reads them. Report reaction fluxes separately from material consumed by replication. |
| Replication and checkpoint | Progress as a fraction of the current replication target, DNA-bound amounts in fmol per cell for tracked species, and stress and checkpoint state with model-defined units. | Compute replication demand from available pools, current progress, and the active phase. Commit DNA incorporation and update progress and stress from the realized demand. Publish progression eligibility and the configured effect of stress on fate. |
| Cell lifecycle | Phase, phase time, division, and death state. | Apply the existing phase and death transitions using replication's eligibility and fate inputs. Own phase entry and death onset. Record transitions at their commit times. |

## Pool interface

Resolve species and phase names during model setup. The packed replication
parameters use typed pool references and a typed phase selector. A reference
can resolve to a membrane-backed pool or an internal-only pool. Resolve
aliases to the same reference before aggregating demands for a species.
Validate that every enabled cell type can access each referenced species in
both Python and direct YAML.

The initial interface has two operations on one cell's pools:

1. **Read available amounts.** Read the committed amounts after membrane
   exchange, chemistry, and existing transport consumers. Use the cell's
   volume to derive concentrations when evaluating rates. The view is valid
   only for this cell update and exposes neither the population layout nor
   writable storage.
2. **Commit bounded withdrawals.** Supply requested extents and
   stoichiometric withdrawals for competing incorporation pathways. Each
   request is an extent for the current update in fmol per cell. Resolve
   competition from a common starting inventory, bound all debits by
   available supply, and return the committed extent for each pathway.
   The result must be independent of declaration order within numerical
   tolerance. Reuse the allocator selected in the
   [chemistry plan](intracellular-chemistry-plan.md#2-implement-and-verify-the-reaction-step)
   where its semantics match. The replication owner records each pathway's
   destination and updates progress and stress from those extents.

The read, withdrawal, and incorporation update run within the same cell-local
kernel work item. This gives the pool debit and the corresponding DNA credit
one commit point, with no intervening consumer. Replication limits demand to
the remaining synthesis capacity before submitting it. The withdrawal
operation covers material availability. Model parameters and the replication
equations determine competition between normal and alternative incorporation,
which incorporation advances replication, and which causes stress.
An unavailable reactant yields zero extent for its pathway. Count any other
tracked reaction products or losses explicitly in the applicable inventory.

For the proportional allocation candidate, suppose normal and alternative
incorporation request extents of
6 and 4 fmol and both require one unit of a shared reactant per unit of extent.
If only 5 fmol of the shared reactant is available and the other pools suffice,
the committed extents are 3 and 2 fmol. The pool loses exactly 5 fmol of the
shared reactant. Replication records the actual normal and alternative
incorporation. This is a numerical fixture with synthetic inputs.

## Timestep and phase transitions

1. Apply any due medium events. Run transport, membrane exchange and the
   configured intracellular reactions. Finish the transport phase, including
   any existing pathway that consumes the same pool, before replication.
2. Run the enabled replication and checkpoint update once per diffusion step.
   Use the live cell phase at the start of that update. Eligible cells request
   material for that interval. Cells outside the replication phase request
   zero incorporation and can still update recovery or checkpoint state
   according to the model. Dead cells skip the update.
3. When phenotype is due, consume the committed replication state. Gate only
   the configured live-cycle transitions. Keep death evaluation available to
   arrested cells. Use any stress-dependent fate contribution through the
   existing death path and keep phase changes and death onset in lifecycle
   code. The first implementation applies phase changes on the existing
   phenotype clock. A cell entering the replication phase begins requesting
   material on the next diffusion step. Measure the resulting timing error
   by refining both clocks.
4. Process division, removal, and mechanics through the existing lifecycle
   paths. Save observations or checkpoint state at completed step boundaries.
   A restart begins with the next scheduled update and has no pending debit.

For an engine step beginning at `t`, a scheduled medium event at `t` acts
before transport. The native run loop labels the resulting completed step
and its lineage events at `t + dt_diffusion`. Use that convention for new
lifecycle records and keep the scheduled event time distinct in exposure
diagnostics. A regular snapshot labelled `t` shows the state before an
intervention due at `t`. Record the observation convention in the
[assay plan](flat-well-assay-plan.md#2-verify-delivery-in-a-well-with-measured-volume).
[Native run loop](../src/engine/run.cpp) · [Medium schedule dispatch](../src/engine/resident_population.cpp)

Insert the replication call at the boundary between transport and phenotype
in the [resident timestep](../src/simulation/population/timestep.cpp). Keep
the per-cell biology inside the replication state owner. Allocate state
only when enabled and skip its work for models that omit replication. Use
the same update on CUDA and SYCL. [Current transport ordering](../src/simulation/population/transport/advance.cpp) ·
[Current phase and death evaluation](../src/simulation/population/phenotype/phenotype.h)

## Lifecycle and conservation

- **Seed and insert.** Initialize soluble pools through their existing owner.
  Initialize replication progress, DNA-bound amounts and stress from the
  configured state. Validate consistency with the initial phase.
- **Divide.** The pool owner partitions soluble amounts once. The replication
  owner partitions conserved DNA-bound amounts according to the configured
  segregation model and initializes the next cycle's progress for both
  descendants. Specify how stress is inherited or reset. Never implement a
  stress reset by dropping tracked DNA-bound material.
- **Relocate or change type.** Relocation copies both states intact. For an
  allowed type change, map tracked material to compatible pools and
  replication state or account for an explicit destination. Validate
  supported transitions at setup where the destinations are known.
- **Die or leave the model.** Stop replication at death onset. Retain bound
  material until a configured release, degradation, transfer, or removal
  accounts for it. Soluble pools follow their existing owner. If ingestion
  or fusion is enabled, specify which owner handles each tracked quantity.
  Clear state before reusing a slot.
- **Capture and restore.** For a declared conserved drug inventory, account
  for soluble species, DNA-bound equivalents, and explicit source or sink
  terms. Capture persistent amounts, progress, stress and checkpoint state,
  and validate the packed configuration at restore. Save realized step
  fluxes as diagnostics when requested. Use stable IDs to join events and
  snapshots. [Pool lifecycle](../src/simulation/population/storage/chemistry/membrane.h) ·
  [Population lifecycle](../src/simulation/population/lifecycle/commit.cpp) ·
  [Checkpoint transfer](../src/simulation/population/output/restart/checkpoint.cpp)

## Acceptance tests at the boundary

- **Chemistry project.** Expose committed pool reads and the bounded
  withdrawal operation with a small native consumer fixture. Check that the
  consumer sees products of the current step, shared reactants cap all
  pathways, aliases draw from one physical pool, and pool debits match
  realized extents. Exercise both pool layouts and a zero-supply case.
- **Replication project.** Check that zero realized supply cannot advance
  supply-dependent synthesis, and that withdrawal and DNA incorporation
  balance for each tracked inventory. Exercise intentional differences in
  normal and alternative incorporation, checkpoint arrest and recovery,
  and death while arrested. Test entry into the replication phase and refine
  both step sizes. Confirm that omitting replication preserves the chemistry
  trajectory.
- **Coupled assay.** Verify exposure, intracellular activation, washout and
  recovery against an independent small reference calculation. Wash out the
  extracellular drug and confirm that internal and DNA-bound drug persist
  and evolve according to their own kinetics. Compare uninterrupted and
  restarted runs across phase transitions and division. Check equivalent
  Python and YAML inputs, both native backends, and a second configured
  network using the same handoff.
