# Cell-level protein synthesis and turnover

Give each cell one translation capacity. Let the model author specify which
proteins a cell type produces, what regulates production, and what each
protein costs. Inside the cell, represent machinery by rates, amounts, and
capacity. Connect metabolic energy supply to the same ATP pool used by
translation, nucleotide production, and drug activation. A cell must be
able to exhaust that pool, reduce production, and recover after refeeding.

**Status.** The native and Python paths are implemented. See the
[settings reference](settings-reference.md#cell-level-protein-synthesis)
and [executable study](protein-study.md). This document retains the original
design sequence and test targets. For the current checks see the
[native tests](../tests/cpp/test_molecular_checkpoint.cpp) and
[integration suite](../tests/python/integration/test_protein_synthesis_run.py).
The performance thresholds below remain targets.

| PR | Depends on | Change | Files in scope |
| --- | --- | --- | --- |
| P0 | Base | Run profiles beyond both fixed chemistry limits | Chemistry packing, scratch storage, update, native tests |
| P1a | P0 | Resolve ATP recharge, maintenance and competing demands together | ATP accounting, chemistry setup and update, native tests, settings reference |
| P1b | P1a | Regulate translation, mature proteins and recycle residues | Cell definitions, chemistry packing, reaction kernel, native tests, settings reference |
| P1c | P1b | Connect incorporation to solid growth and maintenance deficits to recovery | Phenotype, lifecycle, checkpoint transfer, native tests, settings reference |
| P2 | P1c | Python cell definitions, profile overlays, and well accounting | Python model and study modules, API and integration tests, well guide |
| P3a | P2 | Charge protein production on the selected pathway to the shared budget | Cell profiles, study controls, input validation, example guide |
| P3b | P2 | Replenish nucleotide precursors and the energy-carrier inventory from finite sources | Transport and chemistry profiles, well accounting, integration tests |
| P4 | P3a and P3b | Verify the combined model through division and DNA replication | Flat-well studies, validation fixtures, integration tests, well guide |

Start with P0. Review the native input contracts alongside the P2 Python
interface. P3a and P3b can proceed independently after P2. P4 requires both.

## Gaps in the current engine and initial design

| Gap | Consequence | Required change |
| --- | --- | --- |
| [ATP accounting](../src/simulation/cell/metabolism/atp_rates.h) returns a rate. The [well profile](../examples/flat_well/profiles/epithelial.yaml) converts ADP to ATP using an independent external reaction. | Cutting fuel can leave ATP regeneration active. | P1a makes actual metabolic supply limit ADP conversion. |
| [Cell division](../src/simulation/population/storage/chemistry/resident.h) splits molecular amounts. A fixed capacity per daughter would double family capacity immediately. | The model can create production capacity at birth. | P1b scales both capacity and requested rates with cell size. |
| Several existing expression reactions draw on external sources. | An energy-limited cell can keep producing selected regulators for free. | P3a converts those sources to budgeted production and tests competition. |
| In the well example, the initial CDP pool supplies nucleotide synthesis. | Replenishing enzymes alone cannot sustain replication after a required precursor runs out. | P3b adds finite precursor supply and carrier renewal. P4 isolates their effects across generations. |
| The expanded well exceeds the species limit. Generated reactions can exceed the reaction limit too. | The combined experiment can fail at setup. | P0 exercises both limits together. |
| One pass assigns ATP to reactions blocked on another resource. | Available ATP sits idle despite unmet feasible demand. | P1a redistributes unspent resources. |
| Recharging only the opening ADP misses carriers released within the interval. | The same steady supply can give different closing ATP as the clock changes. | P1a balances actual spending and recharge together. |
| Per-protein regulation leaves total capacity unchanged. | Another target can take up the slack during a cell-wide slowdown. | P1b regulates shared capacity separately. |
| Newly made protein is immediately functional. | Production and maturation cannot be varied independently. | P1b optionally separates immature and mature pools. |
| Full recycling makes every degraded residue reusable. | Repeated turnover can conceal a need for fresh precursor. | P1b separates recovery from loss. |
| [Solid volume](../src/simulation/cell/fate/cycle/transitions.h) can grow independently of translation. | A blocked cell can keep gaining solids. | P1c lets net structural incorporation own live solid growth. |
| A maintenance deficit disappears from behavior as soon as ATP returns. | Two cells with different histories can recover identically. | P1c lets a measured deficit history regulate capacity. |

The observed increase in S-phase duration across generations motivates
these checks. It does not establish which resource caused the slowdown.

## Model contract

The unit of simulation is the cell. Keep ribosomes, transcripts, and
organelle-specific machinery implicit. A single effective translation rate
can represent their combined influence. This model cannot distinguish two
ways of changing ribosome traffic that produce the same effective rate.
Revisit that approximation if an experiment needs that distinction.

Use an optional sibling of `intracellular_chemistry` under each phenotype.
The proposed fragment uses synthetic numbers chosen for hand calculation.
The existing chemistry block declares all pools and their starting amounts.

```yaml
cell_definitions:
  - name: epithelial
    phenotype:
      intracellular_chemistry:
        record_fluxes: true
        species:
          - {name: amino_acids, initial_fmol: 4}
          - {name: ATP, initial_fmol: 6, inventory: {adenosine: 1}}
          - {name: ADP, initial_fmol: 0, inventory: {adenosine: 1}}
          - {name: P, initial_fmol: 0}
          - {name: Q, initial_fmol: 0}
      protein_synthesis:
        size_basis: total
        reference_volume_um3: 1000
        capacity_fmol_residues_per_min: 4
        amino_acid_pool: amino_acids
        energy_pool: ATP
        spent_energy_pool: ADP
        proteins:
          - name: P
            synthesis_fmol_per_min: 2
            residues_per_protein: 2
            energy_per_protein: 4
            half_life_min: 60
            recycling_fraction: 1
            priority: 0
          - name: Q
            synthesis_fmol_per_min: 1
            residues_per_protein: 4
            energy_per_protein: 8
            half_life_min: 120
            recycling_fraction: 1
            priority: 0
```

- `name` resolves to the existing free protein pool. It also keys a
  [study overlay](../python/physicell/study_profiles.py). Count all forms
  of the same protein under one identity. The half-life applies to free
  mature protein. Named degradation reactions can remove one bound
  partner and preserve the others.
- Capacity is fmol of amino acid residues incorporated per minute at
  the reference volume. Protein requests use fmol of whole protein per
  minute at that volume. Use `size_basis: total` or `size_basis: solid`
  with a reference volume of the same kind. Multiply both rates by
  `volume / reference_volume` once
  using the last committed phenotype. Total volume scaling is a
  configurable approximation motivated by [size-dependent synthesis](https://pubmed.ncbi.nlm.nih.gov/39791360/).
  It assumes that changes in total volume track biosynthetic capacity.
  Osmotic swelling is a failure case for that assumption.
  Each protein costs its length in residues and the stated number of energy
  equivalents. In this example each equivalent converts one ATP to one ADP.
  This reduction does not distinguish individual energy carriers.
- Use existing [regulators](../python/physicell/chemistry.py) and optional
  phase restrictions on synthesis. A zero rate shuts off production.
  A positive half-life specifies first-order loss of free mature protein
  and requires an explicit `recycling_fraction` in [0, 1]. Omit both for
  stable protein. P1b defines the fate of the residues.
- Lower integer priority claims translation capacity first. Omitted priority
  is zero. Ties share capacity proportionally. Priority concerns translation
  capacity alone. Ordinary chemistry still competes for the same molecules.
  A model can represent background demand as one bulk protein pool with
  its own costs and turnover.
- Omission inherits the parent's block. An explicit block replaces it,
  and `proteins: []` clears it. Resolve inherited references against the
  child's final chemistry. Use named study overlays for selective edits.
  Keep the original behavior for models without this feature.

## P0. Fit the combined chemistry profile

- [ ] **Reproduce the limit.** Resolve [the well](../examples/flat_well/study.yaml)
  before packing. The baseline has 45 species and 41 reactions. Adding
  amino acids, bulk protein and two precursor pools already gives 49 species.
  Count immature forms, generated reactions and all overlays before checking
  the [current 48 and 64 limits](../src/simulation/cell/chemistry/profile.h).
- [ ] **Own scratch storage.** Keep the small-profile path. In
  [setup](../src/engine/setup/chemistry/network.cpp), size a reusable
  workspace for larger profiles. Pass disjoint rows to the existing
  [chemistry calculation](../src/simulation/population/phenotype/chemistry/advance.cpp)
  for starting amounts, demand, products, remaining supply and requests.
  Bound concurrent rows by a device memory budget and reuse them across
  batches. Keep the equations shared. Check offsets, per-type widths, union
  of resident columns and flux labels. Report required and available bytes
  if even one row cannot fit. Never truncate a profile.
- [ ] **Proof.** Run 48/64, 49/64, 48/65 and 49/65 species/reaction
  fixtures. Have the final reaction consume the final species. Compare
  amounts, rates and cumulative extents with a hand calculation and force
  both paths on the same small case. Mix types, reuse scratch rows, resume
  a checkpoint and repeat on CUDA and SYCL. Keep scratch out of snapshots.
- [ ] **Performance.** Measure peak scratch bytes, batch launches, spills,
  occupancy and time per cell-step. Apply the disabled-path limit below.
  Reject a design that enlarges every small cell's fixed arrays. Repeat
  with the resolved P4 profile before release.

## P1a. Let metabolism power the cell

- [ ] **Depends on P0.** Add an optional
  `phenotype.metabolism.atp.coupling` block through
  [metabolism configuration](../src/config/cell/metabolism/read.cpp) and
  [setup](../src/engine/setup/metabolism/pack.cpp). Resolve the pool names after
  chemistry packing. Use [the realized ATP flux](../src/simulation/population/phenotype/metabolism/atp.h)
  in the [chemistry update](../src/simulation/population/phenotype/chemistry/advance.cpp).
  Keep the phase order in [timestep.cpp](../src/simulation/population/timestep.cpp).
  Document both coupled and reporting-only modes in [settings](settings-reference.md).
- [ ] **Input contract.** Require a configured metabolic ATP calculation,
  distinct internal `energy_pool` and `spent_energy_pool` names, and a
  finite nonnegative `maintenance_fmol_per_min`. Use an explicit positive
  `reference_volume_um3` for maintenance and a finite positive
  `max_recharges_per_carrier_per_min` for the effective turnover ceiling.
  Scale maintenance by the same volume ratio as translation. When both
  blocks are enabled, match pools, size basis and reference volume.
  Omission preserves reporting-only accounting.
  Keep the finite initial-pool case available for isolated tests.
- [ ] **Single source of energy.** Reject a second ADP-to-ATP regeneration
  reaction on the coupled pair, including the example's `ATP_regeneration`.
  Require each ATP consumer to return one ADP per ATP spent. Reserve
  ADP consumption and ATP creation for recharge. Allow a separately
  balanced addition of new ADP from P3b at the end of the substep.
  Verify the selected oxygen and lactate fluxes represent realized
  metabolism. Reject configurations that count transport-only storage
  or an unrelated lactate source as energy production. Treat the existing
  substrate maintenance allocation and ATP maintenance as distinct costs.
  Document which costs the author has included in each.
- [ ] **Couple supply and use.** Pass the current transport step's valid
  production rate to a pure `atp_budget` calculation for each active,
  live, in-domain cell. Use zero potential for an invalid flux row.
  Run even with no ordinary reactions. For each substep of `dt` minutes,
  let `A` and `D` be opening ATP and ADP in fmol. Evaluate kinetics from
  opening concentrations. Only the allocator sees the throughput budget.

  1. Compute potential `F = realized_rate × dt` and usable potential
     `B = min(F, max_recharges_per_carrier_per_min × (A + D) × dt)`.
     With no carriers, recharge is zero regardless of fuel.
  2. Pay `M = min(maintenance_requested, A + B)`. Offer `A + B − M`
     to the shared allocator below. Let `S` be `M` plus ATP spent on
     **realized** reaction extents, including synthesis.
  3. Recharge `R = min(B, D + S)`. Commit `ATP = A + R − S` and
     `ADP = D + S − R` once, then add new ADP. Exclude these same
     carrier deltas from ordinary product writes. Record `F − R` as
     unused potential. Never carry unused energy forward.

  This reduced law permits concurrent ATP use and regeneration under
  constant supply. Estimate the turnover ceiling from maximal recharge
  flux and carrier inventory under the same conditions. It bounds
  repeated reuse of a small pool.
  Rapidly changing supply or concentration-dependent rates still require
  timestep refinement.

- [ ] **Share constrained reactants.** In coupled or synthesis-enabled
  profiles, use progressive filling across all ordinary and generated
  requests after P1b's capacity cap. Leave existing uncoupled profiles
  without synthesis on their current allocation rule. Use a shared
  host/device function with no writes to live pools during allocation.

  1. Start every positive request at zero fulfillment. For each reactant
     sum `requested_extent × stoichiometry` over unfrozen requests.
  2. Increase all unfrozen requests by the same fraction of their original
     requests. Use the smallest of the fraction left to completion and
     `remaining_supply / summed_demand` over positive demands.
  3. Debit scratch supplies together. Freeze completed requests and all
     consumers of every exhausted reactant, including initial zeroes.
     Repeat for the rest. With no remaining constraints, grant the balance.
     Commit only final extents. Products become available next substep,
     except for the carrier exchange defined above.

  Resolve ties together using a precision-scaled tolerance on each pool's
  balance. Every round must finish or remove at least one request and
  one limiting resource. Fail on nonfinite values, lack of progress or
  overspend beyond roundoff. Record limiting pools in opt-in diagnostics.
  Equal fulfillment is an allocation assumption. Exercise it with
  different stoichiometries and reversed record order.
- [ ] **Observe the balance.** Retain the original production-rate readout.
  Record actual recharge, unused potential, paid maintenance, and unmet
  maintenance separately through opt-in diagnostics. Reconcile ATP changes
  against all realized consumers. Check ATP plus ADP across division and
  account separately for explicit carrier sources, sinks, and removal.
  Recharging ADP cannot replenish the total carrier inventory.
- [ ] **Unit proof.** In [metabolism tests](../tests/cpp/test_metabolism.cpp),
  start at reference volume with 0 ATP and 10 ADP in fmol. Over one minute,
  supply 6 fmol of ATP potential and request 2 fmol of maintenance. Expect
  4 ATP and 6 ADP with no other reactions. With an initially full pool
  of 1 ATP and 0 ADP, supply and maintenance each at 1 fmol/min and a
  nonbinding ceiling, require 1 ATP, 0 ADP and 1 fmol recharged after
  one minute at 1, 2 and 10 substeps. Recharging opening ADP first
  would leave 0, 0.5 and 0.9 ATP respectively. Check full ATP with no
  demand, no carriers, a binding ceiling, zero supply, unpaid maintenance,
  and a blocked reaction that returns its unused ATP budget. Refine
  concentration-dependent cases against an independent calculation.
- [ ] **Allocation proof.** With 4 ATP, request 2 P at 2 residues and
  4 ATP per protein, plus an independent reaction requesting 4 ATP.
  Give capacity for 4 residues. At 0, 1 and 4 available residues expect
  `(P, other extent)` of `(0, 4)`, `(0.5, 2)` and `(2/3, 4/3)` fmol.
  The old one-pass fraction grants the other reaction only 4/3 even
  at zero residues. Run the same case as ordinary reactions in P1a and
  with generated synthesis in P1b. Check ties, permutations, no inputs,
  and successive shortages across three resources.
- [ ] **Live proof.** In a small native well, isolate the oxidative route
  and withdraw its oxygen supply. Follow field uptake, reported ATP rate,
  actual recharge, and an ATP-consuming reaction through depletion and
  refeeding. Verify recovery and repeat with glycolytic supply alone.
  With coupling omitted, the rate readout must leave the chemical pools
  untouched. Check that a checkpoint resumed between exchanges agrees.
- [ ] **Performance.** Apply the disabled-path and storage probes below.
  Compute recharge inside the existing update. Fail if coupling requires
  a new launch per chemistry substep or a second ATP amount per cell.

## P1b. Allocate cell-wide translation capacity and material

The [AU565 audit](au565-gemcitabine-audit.md#a3-preserve-protein-identities-and-regulated-turnover-during-migration)
led to two additions. Use `degradation_reactions` to select existing
first-order losses of a bound partner. Use `turnover_regulators` to
modulate the free protein degradation rate.

- [ ] **Depends on P1a.** Add a typed
  block beside chemistry in [phenotype.h](../src/cell_model/phenotype.h).
  Parse it in `src/config/cell/` through
  [parse_cell_definitions.cpp](../src/config/cell/parse_cell_definitions.cpp).
  Resolve it in [chemistry setup](../src/engine/setup/chemistry/network.cpp).
  Document the accepted keys in [settings](settings-reference.md).
- [ ] **Validate once at setup.** Require a finite positive reference
  volume, distinct resource pools, a positive
  integer length, finite nonnegative capacity and rates, positive energy
  cost, nonnegative integer priority, and valid regulators and phases.
  Require internal protein and energy pools. Allow a transport-only membrane
  alias for amino acids. Reject unresolved names, duplicate targets, aliases
  that spend the same pool twice, and conflicting explicit sources or
  degradation sinks. Binding and release of the same protein must still work.
  Report the type, protein, and offending key.
- [ ] **Pack once per type.** Give a `protein_synthesis_program` the typed
  capacity, priority ranges, and indices for its generated reactions.
  Compile production, optional maturation and turnover into the existing
  reaction and term arrays. Reserve `synthesize_P`, `mature_P` and
  `degrade_P` as applicable. Include them in flux labels, reject collisions
  and size P0 scratch after expansion.
- [ ] **Regulate the whole cell.** Compile optional `capacity_regulators`
  with the existing [regulator laws](../src/simulation/cell/chemistry/reaction_inputs.h)
  and source units. Evaluate their product once per cell per substep.
  An empty list gives factor 1. Keep each target's regulation and phase
  restrictions on its request. A shared inhibitor can lower the ceiling
  for every target even when other targets could absorb spare capacity.
- [ ] **Separate production from function.** A target may declare a distinct
  internal `immature_pool` and finite nonnegative `maturation_per_min`
  together. Give both forms the same identity and length. Synthesis credits
  the immature pool. Only the mature form can act as a catalyst, bind a
  partner or drive a checkpoint. Reject incompatible consumers of the
  immature pool. Omission credits mature protein directly. Zero rate traps
  newly made protein. This first-order conversion assumes no additional
  energy cost or loss. Explicit activation chemistry can follow maturation.
- [ ] **Account for inventories.** Derive residue weights for free and
  bound forms from the protein inventory tags and lengths. Require an
  unambiguous unit tag for a protein that participates in complexes.
  A simple free pool such as P can use an implicit unit tag. Check equivalent
  nucleotide inventories for ATP and ADP. Record synthesis and degradation
  as explicit sources and sinks of protein identity. Check the residue and
  energy-carrier balances independently. During packing, permit only a
  unit change of the target's identity tag per fmol, positive for synthesis
  and negative for degradation. Maturation and binding preserve identity.
  For each fmol degraded, return `length × recycling_fraction` fmol of
  residues to the precursor pool and account for `length × (1 − recycling_fraction)`
  as irreversible loss from the modeled inventory. Derive loss from actual
  degradation extents, including those of removed cells. An extracellular
  release would require a separate explicit transfer. Close the residue
  balance including loss and preserve every unrelated inventory tag.
  Use this check on generated reactions instead of the existing
  blanket `external` exemption. Reject a fixture that creates a second
  protein tag or spends ATP without crediting its spent carrier.
- [ ] **Run in the existing substep.** Use a pure host/device calculation
  beside [reaction kinetics](../src/simulation/cell/chemistry/reaction_inputs.h).
  Extend [react](../src/simulation/population/phenotype/chemistry/advance.cpp)
  to cap synthesis requests before accumulating common demand. Keep the
  [scheduler](../src/simulation/population/timestep.cpp) responsible for
  ordering. The chemistry pools remain the sole owners of amounts.

For substep length `dt` in minutes, use the following update.

1. Read the opening pools and configured volume ratio `size`. For protein
   `i`, request
   `q_i = rate_i × size × regulation_i × dt` in the permitted phase.
   Request maturation of `immature_i × (1 − exp(−maturation_per_min_i × dt))`.
   Request degradation of `free_i × (1 − 2^(−dt / half_life_i))`.
2. Start with `capacity × size × global_regulation × dt` residues.
   In each priority group sum
   `q_i × length_i`. Skip a group with zero demand. Multiply the group's
   requests by the smaller of one and remaining capacity divided by demand.
   Subtract its reserved residue count. Sort groups during packing.
3. Submit capped requests and ordinary reactions to P1a. Without metabolic
   coupling the ATP budget is just opening ATP. All synthesis targets use
   the same two resources. Exhausting either blocks all remaining synthesis.
   Unaffected reactions can still progress. Degradation competes with
   binding for free protein. Charge only realized synthesis. Recycled
   residues and matured proteins become available on the next substep.
4. Commit the deltas once. Preserve existing consumer timing. Replication
   reads committed nucleotide amounts, while the origin firing calculation
   reads the substep's initial kinase activities. Verify this one-substep
   distinction when testing an effect on S entry.

Use the P1a coupling for metabolism-driven experiments. The
[ATP accounting outputs](settings-reference.md#atp-production-rate-accounting)
remain available independently.
For membrane-backed amino acids, resolve the substrate index and reject
that index in bulk biosynthesis stoichiometry or maintenance demand.
Internal pools compete through reaction stoichiometry. P1c owns the
optional growth link. With independent volume control, document which
material the bulk biomass yield includes. The loader can detect a shared
substrate index but cannot infer overlap hidden in an empirical yield.

- [ ] **Unit proof.** Add GoogleTests to
  [test_molecular_checkpoint.cpp](../tests/cpp/test_molecular_checkpoint.cpp).
  Run `make check-molecular`. Test both record orders, exhausted resources,
  unequal priorities, phase gating, and a protein competing with binding.
  With synthesis off and no binding, start with 2 fmol of P of length 4.
  After one half-life, 1 fmol remains. At 75% recovery expect 3 fmol
  of reusable residues and 1 fmol lost. Repeat at zero and full recovery
  and with two half steps. For isolated maturation use `k = ln(2)` per
  minute and 2 fmol initially immature. After one minute expect 1 fmol
  of each form and zero new translation cost. Test zero and omitted rates.
- [ ] **Regulation proof.** With excess material and combined demand above
  capacity, inhibit at the shared regulator's half-response. The fragment's
  effective capacity falls from 4 to 2 fmol of residues/min. Tied targets both
  halve production. Inhibit P alone and verify Q can take the spare
  capacity. Remove the inhibitor and verify recovery.
- [ ] **Live proof.** Run the fragment in one 1000 µm³ live cell with one
  one-minute chemistry substep. Add a competing ATP-to-ADP reaction that
  requests 4 fmol. Capacity reduces P and Q requests to 1 and 0.5 fmol.
  Total ATP demand is 12 fmol against 6 available. Expect P = 0.5, Q = 0.25,
  amino acids = 2, ATP = 0, ADP = 6 fmol, and a competing extent of 2 fmol.
  Check snapshot values, then reverse the protein list. With zero capacity,
  the competing extent is 4 fmol and the protein amounts stay zero.
- [ ] **Division proof.** Divide a 1000 µm³ cell with capacity 4 into
  two 500 µm³ daughters. With equal regulation their capacities sum to
  4 and their unconstrained requests sum to the parent's requests.
  Repeat with unequal volumes. Verify that subsequent growth increases
  capacity and that a division alone creates neither ATP nor protein.
- [ ] **Performance.** Use the protocol below. Fail on any extra launch per
  chemistry substep, any duplicate resident protein amount, or a disabled
  regression above the proposed limit.

## P1c. Connect protein production to growth and recovery

**Depends on P1b.** Both links are opt-in hypotheses. Keep them independent.
Test growth against measurements of solid volume and incorporated protein.
Test recovery against translation after refeeding at matched ATP. A delay
in S entry alone cannot identify either coupling.

### Structural protein and cell size

- [ ] **Select one growth owner.** Under `protein_synthesis.solid_growth`
  require a nonempty list of distinct structural protein identities, a
  finite positive `solid_um3_per_fmol_residue` and a `nuclear_fraction`
  in [0, 1]. Use `size_basis: solid` for translation and coupled maintenance.
  The proposed yield maps net incorporation to effective dry volume.
  Count the starting structural pool as already present in initial solids.
  Check that its implied nuclear and cytoplasmic shares fit at seeding.
  Reject simultaneous positive biomass volume yield or another live
  solid growth writer. Preserve independent growth when this block is absent.
- [ ] **Commit across clocks.** Give `protein_growth_state` one signed
  pending amount in µm³. Each chemistry commit adds
  `yield × Σ length_i × (synthesized_i − degraded_i)` over selected
  proteins using actual extents in fmol. Loss of solid protein counts
  regardless of residue recovery. Maturation, binding and release contribute
  zero. Transfer the amount once at the next [phenotype update](../src/simulation/population/phenotype/phenotype.h)
  and clear it. Do not multiply an integrated amount by phenotype time.
- [ ] **Update geometry.** In [the volume calculation](../src/simulation/cell/fate/cycle/transitions.h)
  replace live nuclear and cytoplasmic solid relaxation with the signed
  shares of that amount. Preserve fluid dynamics, recalculate radii,
  and reject negative solids beyond roundoff. During the next interval,
  use the resulting solid volume for scaling. Fluid swelling alone cannot
  raise capacity. Keep death volume rules and cycle gates independent.
  Blocking growth alone provides no guarantee that division stops.
- [ ] **Proof.** With a synthetic yield of 2 µm³ per fmol of residues
  and nuclear fraction 0.25, incorporate 3 fmol of residues and degrade
  1 across several chemistry steps. Expect +1 nuclear and +3 cytoplasmic
  µm³ once. Repeat with different chemistry and phenotype clocks and a
  restart before commitment. Check net loss, zero production with stable
  protein despite high volume targets, swelling alone and independent
  growth with the block omitted. Follow radius and next-step capacity.

### Maintenance and recovery

- [ ] **Expose a physical input.** For positive maintenance demand P1a
  reports `shortfall_fraction = (requested − paid) / requested`.
  At zero demand the fraction is zero.
  A capacity regulator can select `source: maintenance_shortfall` with
  dimensionless half-response (`units: none`) and an inhibitory Hill law.
  Require coupled
  maintenance and a finite positive `maintenance_memory_min` on its ATP
  coupling. Reject unused memory settings. This models a reversible
  slowdown after a deficit without forcing death or changing a cycle rate.
- [ ] **Retain only the history needed.** `maintenance_history` owns one
  dimensionless exponentially weighted fraction `h` in [0, 1], initially
  zero. Capacity reads the opening value. On each chemistry commit set
  `h = f + (h − f) × exp(−dt / maintenance_memory_min)` where `f` is
  the current shortfall fraction, assumed constant over this substep.
  It changes no ATP balance. Report both instantaneous and filtered values.
- [ ] **Proof.** With an empty ATP pool, no recharge and positive demand,
  one time constant of deprivation gives `h = 1 − exp(−1)`. After one
  fully paid time constant it falls to `(1 − exp(−1)) × exp(−1)`.
  Repeat with smaller substeps, partial payment and zero demand. Refeed
  two otherwise matched cells with identical ATP, ADP, precursors and
  requests above capacity. Only the history-enabled cell should show a
  transient reduction versus its unregulated control. Require recovery
  and unchanged spending per unit of protein.

### Transfer and cost

- [ ] **Lifecycle.** Initialize both states on seeding and insertion.
  Split pending volume with structural material and copy intensive history
  at division. Move both intact on relocation. Flush pending live growth
  once before death or a change of growth model, preserve compatible
  history and clear disabled state. Account for removed material before
  clearing a slot. For ingestion or fusion reconcile material transfer
  once or reject unsupported combinations during setup. Test slot reuse.
  Version [checkpoint transfer](../src/simulation/population/output/restart/checkpoint.cpp)
  for optional state and verify resume mid-deficit and mid-growth.
- [ ] **Performance.** Budget at most one resident real per slot for
  each enabled link beyond requested diagnostics. Allocate neither column
  when both links are absent. No additional chemistry launch.

## P2. Expose the same model through Python and study files

- [ ] **Depends on P1c.** Extend [biology.py](../python/physicell/biology.py),
  [chemistry.py](../python/physicell/chemistry.py),
  [config.py](../python/physicell/config.py), [model.py](../python/physicell/model.py),
  and [public exports](../python/physicell/__init__.py). Add typed
  `ATPCoupling`, `ProteinSynthesis`, `ProteinProduction` and `SolidGrowth`
  records. Reuse `ReactionRegulator`. Support construction,
  inspection, replacement, explicit clearing, and YAML round trips.
- [ ] **Profile reuse.** Put the block in an external cell profile using
  the existing study file reference. Teach
  [study_profiles.py](../python/physicell/study_profiles.py) the new units.
  Resolve parameter references and named overrides before packing. Keep
  examples, source records, and unmeasured values in profiles.
- [ ] **Readouts.** Reuse `chemical_pool_P`, `chemical_rate_<type>.synthesize_P`,
  and the corresponding cumulative extent and degradation outputs.
  Report rates in fmol protein per minute and amounts in fmol. Derive
  capacity use from realized rates and lengths. Record effective capacity,
  maturation and degradation extents, recovered and lost residues, ATP
  throughput and shortfall, history, pending and committed solid volume.
  Preserve separate units for fmol of protein, residues and ATP, minutes,
  µm³ and fractions. Extend
  [well_material.py](../python/physicell/well_material.py) so a tracked
  residue inventory includes free precursor, immature and mature proteins,
  complexes, irrecoverable loss and removed material exactly once. Include
  field stock and exchanges for a membrane precursor. Require recorded
  extents for a loss audit. Use the same lengths and identity tags
  as native setup. Count an RNR adduct once for its RNR residue content
  and separately for its drug content. Include exchanges and declared losses.
- [ ] **Unit proof.** Exercise Python construction and invalid inputs in
  [API tests](../tests/python/api/test_intracellular_chemistry.py). Include
  child inheritance, disabled children, and conflicting profile overrides.
  Reject fractions outside [0, 1], incomplete maturation pairs, duplicate
  production targets, unmatched size bases, competing growth writers and invalid
  coupling references. Validate the expanded profile beyond both old limits.
  Drive bad YAML through [native validation](../tests/python/integration/test_validation.py)
  independently of the Python checks.
- [ ] **Live proof.** Resolve the P1a through P1c cases using external profiles.
  Run the saved YAML and the Python-authored model with identical inputs.
  Compare amounts and extents. Then deliver a finite amino acid pulse via
  a shared field to two cells. Check field loss against intracellular gain
  and incorporation. Block transport with zero initial precursor and
  zero initial protein. Verify zero new protein. Reject a model that also
  assigns that membrane substrate to maintenance.
- [ ] **Performance.** With input hashes and output columns matched, require
  zero additional per-cell bytes and zero additional launches relative to P1c.
  Check the Python and CLI paths against the same kernel timing probe.

## P3a. Charge regulated protein production to the shared budget

- [ ] **Depends on P2.** Derive a new numerical cell profile from
  [epithelial.yaml](../examples/flat_well/profiles/epithelial.yaml).
  Start with the G1 and replication controls. Move cyclin E and p27
  production and free turnover into the synthesis block. Preserve the
  existing E2F, mitogen, and phase dependencies. Add CDK2, CDC7, RNR,
  and an explicit bulk protein. Use the bulk pool for the P1c growth
  example. Give CDC7 an immature form in a separate variant and choose
  a partial recycling fraction for a turnover control. Declare the remaining
  sources on the selected path, including production of complexes. Charge the
  newly made components once and keep binding and release as transfers.
- [ ] **Unit proof.** Reject duplicate production through a legacy
  external reaction and the synthesis block. Check identity tags across
  free and bound forms so binding alone incurs zero synthesis cost.
  Verify that a profile with synthesis omitted retains its prior behavior.
- [ ] **Live proof.** In [study controls](../examples/flat_well/study_controls.py),
  hold regulation fixed and exhaust ATP or amino acids separately.
  Require zero new production of each budgeted protein after exhaustion.
  Restore supply and verify recovery. Increase background demand under
  limiting capacity and verify the predicted reduction in a competing
  protein's production. Contrast a shared capacity inhibitor with a
  target-specific inhibitor. Reconcile actual costs with recorded extents.
- [ ] **Performance.** Run the enabled probe below with three targets,
  then report the incremental cost of the full profile and background pool.

## P3b. Replenish precursors and energy carriers

- [ ] **Depends on P2.** Build two independently switchable supply routes
  in [flat_well](../examples/flat_well/). Use the existing membrane and
  stoichiometric reaction inputs. One route supplies CDP for dCTP synthesis.
  The other supplies new adenylate molecules as ADP. Make that ADP
  available for recharge on the next chemistry substep. Distinguish
  energy spent on conversion from addition of new carriers by inventory.
  Give each route a finite extracellular source, transporter, conversion
  yield, energy cost, and declared products. State the units and any
  assumed conversion steps in the profile. Keep ATP recharge in P1a.
- [ ] **Unit proof.** In [well accounting](../python/physicell/well_material.py),
  reconcile each precursor across medium, free pools, incorporated material,
  exchanges, and removals. In a closed cell, recharging 6 fmol of ADP
  leaves total ATP plus ADP unchanged. A synthetic one-for-one conversion
  of 2 fmol of imported adenylate precursor increases that total by 2 fmol.
  Verify that the source loses the corresponding amount.
- [ ] **Live proof.** Start with finite stores. Block each transporter
  independently, exhaust its store, then restore transport and supply.
  If conversion itself spends ATP, test the zero-carrier case with no
  rescue and a separate case with a finite starting inventory.
  Verify that CDP renewal supports dCTP production when the other inputs
  are available. Track total ATP plus ADP through a division with and
  without carrier renewal. Check that empty medium cannot refill either
  inventory and that a restart during depletion preserves the balances.
- [ ] **Performance.** Measure the added transport columns and pool bytes
  against P2. Apply the disabled-path limit below, require zero new
  columns when omitted, and report the enabled cost per live cell-step.

## P4. Verify replenishment across generations

- [ ] **Depends on P3a and P3b.** Combine both profiles in
  [flat_well](../examples/flat_well/) and register it in
  [profile validation](../tests/python/integration/test_validation.py).
  Use [study controls](../examples/flat_well/study_controls.py) for paired
  perturbations. Document the run in the [well guide](well-study.md).
- [ ] **Connect a downstream consumer.** Start with CDC7 and measure its
  effect on MCM phosphorylation and origin firing with the alternative
  initiation route disabled. Extend the example to CDK2 and RNR. Include
  free and complexed CDK2, plus free and drug-bound RNR, in their totals.
  Preserve existing regulatory reactions. Replace a synthetic production
  or decay reaction when synthesis takes ownership of that same process.
- [ ] **Unit proof.** In the [native chemistry integration suite](../tests/python/integration/test_intracellular_chemistry_run.py),
  follow stable cell IDs through division, relocation, death, slot reuse,
  and restart. Check [existing transfer rules](../src/simulation/population/storage/chemistry/resident.h).
  Daughters share the parent's existing material and cumulative extents by
  partition. Include immature protein, active complexes, pending growth,
  maintenance history and previously lost residues in the transfer checks.
  Recompute requests and capacity from each daughter's selected volume.
  A dead cell stops synthesis. Check that continuation and restore agree.
  Preserve existing disabled checkpoint compatibility.
- [ ] **Live proof.** Start paired cells with zero CDC7 and zero initial
  MCM phosphorylation. Supply all other required inputs. In the enabled
  case require new mature CDC7, phosphorylation, then firing and S entry.
  Disable CDC7 production and require that the early route stays blocked.
  With maturation blocked, require new immature CDC7 and translation
  spending but no CDC7-driven phosphorylation. Restore maturation and
  verify the first downstream event reads mature protein on a later substep.
  In a separate dividing cohort compare total protein across the family
  against initial amount plus realized production minus degradation.
  Check a second cell type with a different allocation priority. The
  result should follow its profile without rebuilding.
- [ ] **Exercise the combined well.** Use one small profile with both
  supplies, a limiting shared field, competing ATP demand, maturation,
  partial recycling, structural growth and maintenance feedback. Run
  matched controls changing one input at a time. Keep this check separate
  from the eight renewal combinations below.

  | Change | Required observation |
  | --- | --- |
  | Remove amino acid supply and exhaust the free pool with turnover disabled in both arms. | Synthesis stops, the independent reaction can still use ATP and solid growth stops at the next phenotype commit. |
  | Reduce recycling with the same turnover in a closed pulse and chase. | Loss increases by the missing recovery. Total residues close across field, cells, loss and removals. |
  | Withdraw metabolic fuel, then refeed with feedback on and off. | Recharge falls, the unpaid fraction rises and history delays translation recovery at matched ATP. Track subsequent bulk incorporation and size. |
  | Inhibit capacity with ample material, then remove inhibition. | Production of competing targets falls and recovers. Observe immature then mature CDC7 and the effect on origin firing. |
  | Resume after a deficit with pending solid growth. | Uninterrupted and restored runs agree on amounts, history, geometry and event order through the next division. |

  Repeat at half and quarter chemistry timestep with fixed transport
  and phenotype clocks, then refine those clocks separately. Check balance
  at every commit. Report convergence of amounts and event times for the
  deterministic fixture, including any change in which transition fires.
- [ ] **Separate causes across generations.** Run a small untreated cohort
  with matched seeds for all eight combinations of protein renewal,
  CDP renewal, and adenylate renewal enabled or disabled. Switch only
  the synthesis rates for CDK2, CDC7, and RNR in the protein comparison.
  Keep turnover, background demand and recharge settings fixed. Record
  generation, cell volume, protein amounts and concentrations, ATP and ADP,
  CDP and dCTP, origin firing, S entry, S exit, and division. Retain cells
  still in G1 or S at the horizon. Verify that disabling each route removes
  its realized supply. Report which resource limits each condition even if
  restoring proteins leaves S duration unchanged. Dynamic origin licensing
  and its checkpoint require a separate implementation decision.
- [ ] **Performance.** Measure the enabled workload below. Stop and inspect
  the limiting kernel if the proposed budget is exceeded. Record saturation,
  resource balances, and phase events with the timing.

## Performance and completion criteria

These are proposed review limits. Measure the baseline before each change
on its parent revision, beginning with the chemistry baseline on trunk.
Use the same device, precision, compiler flags, seed, chemistry clock, and
initial population. Alternate at least five warmed runs of each version.
Report median and range. Repeat noisy comparisons before judging a regression.

| Probe | Comparison | Proposed failure threshold |
| --- | --- | --- |
| Disabled path | Existing small chemistry workload with all new blocks omitted | More than 2% slower median simulation time per live cell-step beyond run variation, or any added resident bytes per cell |
| Enabled path | Same small population and declared pools with synthesis off and on for three proteins | More than 10% slower median time per live cell-step beyond run variation, or any extra kernel launches per substep |
| Storage | Device allocations at two capacities with identical pool schema and flux recording off | Any extra persistent state beyond one real per slot per enabled P1c link. Itemize explicit pools, flux columns and scratch separately. |
| Expanded profile | P0 and P4 with the same resolved widths and batch budget | Any scratch allocation above budget, growth in scratch with population beyond batch capacity, or additional launches per batch for allocation rounds |

Keep model coefficients per type. Scan requests and regulator terms once
when supply suffices. With multiple shortages, bound allocation rounds
by one plus the smaller count of requests and distinct reactants. Measure
round counts and time on feasible and deliberately constrained cases.
Time a fixed population with snapshots off and enough steps to dominate
startup. Check counters and
actual protein production in a separate instrumented run. Include local
memory spills and occupancy if the chemistry kernel slows down.

Start locally with `make check-molecular` and an independent calculation.
Use the smallest native integration case for the coupled path. Check CUDA
and SYCL before handing off native changes. Report any backend gaps and
input migrations. The numerical examples establish control of synthesis,
turnover, and cellular behavior. The effect on AU565 timing remains an
open question for a separate study.
