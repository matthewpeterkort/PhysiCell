# Generalize intracellular chemistry

Build configurable intracellular species and reaction kinetics on top of the
existing PhysiCell pool and membrane machinery. A model author should be able
to explain what a cell takes up, what it converts or clears, and what remains
inside it after an exposure changes. The same executable should run different
reaction networks supplied through Python or YAML. The
[OHSU AU565 assay](au565-gemcitabine.md) is the first use case.

The deliverable for this project is a verified time course of parent compound,
intracellular intermediates, products, and clearance. DNA synthesis and cell
fate will consume these quantities through the
[chemistry-to-replication handoff](chemistry-replication-handoff.md). The proposed
schema and numerical method below are implementation decisions to verify
against a reference calculation before making the API public.

## Starting point

- Reversible membrane exchange already couples extracellular supply to
  intracellular amounts in fmol. The current pool indexing, initial values,
  lysis and ingestion behaviors depend on membrane substrate indices.
  [Pool storage](../src/simulation/population/storage/chemistry/membrane.h) ·
  [Membrane exchange](settings-reference.md#reversible-membrane-exchange)
- `carbon_entry` already resolves and packs reactions and limits their extent
  by available reactants. Its species all need membrane-backed pools and its
  rates are prescribed. The reactions run in declared order, so a product can
  feed the next reaction during the same step.
  [Reaction step](../src/simulation/cell/metabolism/oxidation.h) ·
  [Model packing](../src/engine/setup/metabolism/pack.cpp) ·
  [Existing contract](settings-reference.md#conserved-carbon-entry-network)
- Metabolic exchange currently exits when there are no metabolic exchange
  columns. An intracellular-only network needs to run even when no field
  exchange is active. Current snapshots name intracellular columns through
  field substrates, so chemistry-only species need their own metadata.
  [Transport dispatch](../src/simulation/population/transport/membrane/exchange.cpp) ·
  [Snapshot capture](../src/simulation/population/output/capture/snapshot.cpp)

## Input and runtime contract

| Input | Proposed contract |
| --- | --- |
| **Species** | Declare named intracellular species. Each species identifies an existing membrane pool or declares an internal-only pool with an initial amount. A membrane alias reads and writes the existing amount. Internal-only species have no extracellular grid and do not count toward the field substrate limit. Resolve aliases once and reject ambiguous names. |
| **Reactions** | Declare reactant and product stoichiometry and a typed rate law. Start with constant rate, first-order conversion, and single-substrate saturation. Support a typed, non-consuming inhibition term for the reference case. The model supplies the controlling pool, coefficients, units, and the reaction whose rate it modifies. Concentration-based rates use current cell volume. |
| **Conservation** | Declare conserved inventories such as carbon or drug equivalents as weights on species. Check closed reactions against the inventories they claim to conserve. Represent clearance that leaves the modeled inventory explicitly and report it in the budget. A pool can also clear into a separately tracked product. Conservation applies to the declared inventory, with any omitted cofactors or products documented by the model. |
| **Ownership** | Intracellular pools own amounts in fmol per cell. A realized reaction extent is in fmol per cell for an update. Flux is that extent divided by the interval in min. Membrane exchange owns field-to-cell transfer and intracellular chemistry owns its declared reaction extents. A consumer that needs concentration reads a derived value in mM. |
| **Exposure coupling** | Apply scheduled medium changes and membrane exchange using the existing transport path. Run chemistry against the resulting amounts, then make committed amounts available to later phases. Changes in the medium reach intracellular chemistry through the configured exchange law. Washout leaves internal pools intact and they continue to react and exchange. |
| **Compatibility** | Existing `carbon_entry`, membrane exchange, and downstream oxidation keep their current ordering, amounts, and readouts. In particular, preserve the legacy ordered reaction path. New networks may share a membrane-backed pool with other metabolism when the update order and budget ownership are defined and exercised by a coupled test. |

Start with equivalent typed Python inputs and direct YAML. Validate unique
names, available pools, reaction terms, finite nonnegative initial quantities
and coefficients where appropriate, supported rate laws and units, and pool
and inventory compatibility. Resolve names and pack typed parameter records
before launching kernels. Keep presets, compound identities, and fitted or
measured constants in model files.

In the reference case, dFdCDP inhibits a configured nucleotide-production
reaction. Its amount changes that reaction's rate and is not consumed by the
inhibition term. Specify where replenished nucleotide comes from, either
tracked precursor pools or a declared source with an inventory entry. The
replication mechanism draws from the resulting pools through the handoff.

### Check membrane transport separately from intracellular clearance

Keep the existing reversible effective permeability as the baseline. Use
short-time uptake across extracellular concentrations and a washout
trajectory to compare it with a saturable, reversible membrane law.
Measure or bound the parent compound outside and inside the cell and
account for active product formation. A plateau in net intracellular
parent compound could reflect either uptake or rapid conversion. A single
dose-response endpoint cannot separate those effects.

In a normalized numerical fixture, the linear rate `C` and the saturating
rate `2 C / (1 + C)` both give 1 at `C = 1`. At `C = 10` they give 10
and about 1.82. Use both low- and high-exposure conditions and the washout
time course when judging which rate law is adequate. This fixture
illustrates the design comparison and supplies no compound parameters.

If the permeability model misses the measured flux, extend the membrane
law with typed capacity and saturation parameters from the cell profile.
Add explicit competition when the assay varies a competing substrate and
supports that inference. Preserve a single membrane flux writer, apply the
same committed amount to both sides, and check reversed flux and shared
extracellular supply under depletion. Compare that law with the same
intracellular chemistry model so the transport choice is tested directly.
[Existing membrane exchange](settings-reference.md#reversible-membrane-exchange)

## Implementation sequence

### 1. Resolve pools separately from extracellular fields

- Introduce a host-side species layout for chemistry. Each resolved reference
  identifies an existing membrane amount or a compact internal-only amount.
  Extend the existing pool state owner with an optional segment for the
  internal-only amounts. Preserve transport indexing and use one physical
  amount backing each membrane alias.
- Reuse the existing population allocation, seed and insertion paths.
  Initialize chemistry-only pools once, split soluble amounts at division
  under the existing volume partition, and preserve all amounts on slot
  relocation. Define how amounts carry through type changes. For initially
  unsupported combinations with ingestion or fusion, identify the missing
  transfer semantics and reject the combination at setup. Record any loss or
  release on removal that is needed to close the declared budget.
- Verify a mixed population with and without chemistry, a network with no
  membrane fields, and a membrane alias shared by exchange and reaction.
  Verify that the feature contributes no resident allocation for models
  that omit it.
  [Allocation](../src/simulation/population/storage/column_setup.h) ·
  [Population lifecycle](../src/simulation/population/lifecycle/commit.cpp)

### 2. Implement and verify the reaction step

- Build a small independent Python reference for a conversion chain and a
  branched network with a shared reactant. Include an explicit clearance path.
  Check units, nonnegativity, declared inventory closure, and an analytical
  first-order trajectory. Use synthetic coefficients in numerical checks.
- Implement the typed rate laws and stoichiometric update in a focused
  host/device module with access to one cell's pool rows. Use the same
  equation code for CUDA and SYCL. For the first implementation, evaluate
  requests from amounts at the start of each reaction substep, sum requested
  withdrawals per pool, then limit competing extents by available amounts.
  For each overdrawn pool, use the ratio of available to requested amount.
  Scale each reaction by the smallest ratio among the pools it consumes
  before committing all updated amounts together. Products become available
  on the next substep. This avoids prioritizing a branch by declaration order.
  Treat this as a candidate allocation method. With 1 fmol of A and 0.1 fmol
  of B, two 1 fmol requests for `A` and `A + B` yield 0.5 and 0.1 fmol. That
  leaves 0.4 fmol of A even though the A-only branch could use it. Keep this
  case in the reference. Compare the proportional method with a smaller
  substep and consider residual redistribution if it improves agreement
  with the reference kinetics at comparable cost.
- Compare trajectory error, inventory residual, and work per simulated
  minute under timestep refinement, including fast activation and
  clearance. Pick the coarsest substep that meets the documented tolerance
  over the supported range. Test inhibition at zero and at a nonzero
  inhibitor level and check that the modifier leaves its own pool unchanged
  when no other reaction acts on it.
- Keep the legacy ordered executor and its semantics covered by the existing
  tests. Exercise a reaction-only setup and an exposure with field exchange,
  activation, and washout. Check that one source of available material cannot
  be consumed twice across phases.
  [Native metabolism tests](../tests/cpp/test_metabolism.cpp) ·
  [Transport ordering](../src/simulation/population/transport/advance.cpp)

### 3. Publish the quantities and support restart

- Capture configured intracellular amounts and optional realized fluxes with
  resolved names and units. Keep existing membrane concentration columns and
  readers compatible. Expose committed amounts and bounded withdrawals
  through the [pool interface](chemistry-replication-handoff.md#pool-interface).
  Export per-well totals for extracellular material, intracellular
  material, declared sources and clearance, and measured state when available.
- Append or version checkpoint state as required. Check that restore validates
  the resolved pool layout and that a restart across exposure or washout
  preserves amounts and event timing. Check snapshots and transfer at division,
  relocation and removal. Keep capture independent of the kernel scheduler.
  [Current checkpoint transfer](../src/simulation/population/output/restart/checkpoint.cpp) ·
  [Snapshot metadata](../src/output/snapshot.cpp)

### 4. Prove the implementation is reusable

- Run two different reaction networks and cell-type profiles through the same
  executable. Use different species, rate laws, or reaction wiring supplied
  through model inputs. Include one network with an extracellular exposure
  and one with internal-only conversion.
- Configure the parent compound and active metabolite pools for the OHSU
  reference case using explicitly sourced inputs. Verify the current native
  dose and refresh in the bath before interpreting intracellular results.
  Compare against independently measured intracellular amounts if suitable
  AU565 data are available. Record missing measurements and parameter
  uncertainty alongside any run.
- Run targeted Python and direct-YAML input checks, native reaction and
  lifecycle checks, and the coupled exposure case on CUDA and SYCL. Record
  timestep and precision sensitivity, resident bytes per participating cell,
  and the cost of reaction stepping and output. Use the results to set
  supported network sizes and timesteps rather than setting assay-specific
  defaults.

This project is complete when both configurable networks pass conservation,
lifecycle and restart checks, the coupled exposure reproduces the reference
calculation, and the engine exposes the same pool quantities to output and
later cell mechanisms. Predicting an experimental cell-fate response also
requires measured reaction parameters and the follow-on replication model.
