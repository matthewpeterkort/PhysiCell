# PhysiCell computational primitives

The [implementation plan](biological-systems-implementation-plan.md) maps these operations to the fifteen computational capabilities and the C++ code to migrate. The [gap table](biological-systems-implementation-plan.md#phase-c--prove-scalability-and-fill-demonstrated-gaps) assigns a decision point to every proposed capability.

**Which operation would let me run an experiment that I cannot express today?** Start with that question. Use the six [execution responsibilities](biological-systems-brief.md#where-the-computation-belongs) to decide where work belongs after defining what must happen.

This is a design inventory for the host, cell and field engine at `c4f8ce4`. It covers 176 distinguishable operations in 15 families. Some already compose from smaller operations, some have dedicated implementations, and some are candidates. The count describes the review surface. It does not measure biological completeness or prescribe a kernel, class or YAML keyword per row.

## How an analyst would use this

| Question | Smallest useful experiment | What to inspect | Where to start |
| --- | --- | --- | --- |
| Why did an active metabolite disappear? | Close membrane transport versus block activation. | Intracellular parent and active product before washout, plus the bath ledger. | T03, RX06, O02, O07. [Existing study](well-study.md#distinguish-drug-entry-from-activation) |
| Does a limiting resource change the other branch? | Supply a shared input and limit one private cofactor. | Requested and funded amounts, residual pool and both products. | B01–B02 and B09. [Worked example](#two-conserving-models-can-disagree) |
| Does localization itself matter? | Double only nuclear volume at fixed nuclear amount and fixed cell volume. | Nuclear and cytoplasmic concentration, local reaction rate and actual phase transition. | Q06, T07, R01. [Volume test](#a-compartment-name-is-not-a-volume) |
| Did the cell die or leave the image? | Compare live wash loss, a field exit and death onset. | Whole-well and visible counts, stable lifetime, loss reason and remaining cargo. | M11, L14, O03–O07 |
| Are sisters similar because of inheritance? | Freeze the founder plate, change partition, then alter post-birth production separately. | Mother and daughter sums at birth and later sister contrasts at matched ages. | N02, N05, N07, O05 |

Only show the researcher the relevant quantities, interventions and observations. An expandable explanation should disclose owners, units, evidence, what was held fixed, allocation policy, event timing, assumptions and runtime cost. The IDs below are documentation references. No user needs to write them in a model.

## What deserves to be a primitive?

A primitive has a contract that cannot be removed without losing an intervention, violating an invariant or changing the meaning of a result. Evaluate independence at three levels.

| Level | Examples | Criterion for adding something |
| --- | --- | --- |
| Model semantics | Amount, binding, finite capacity, division, lineage, sampling | Two experiments require different state, transitions or observations. |
| Numerical method | Exact update, jump sampling, field solve, splitting, event location | The current method misses accuracy, stability or stochastic requirements on a discriminating case. |
| Execution operation | Map, segmented reduction, scan, gather, scatter, compaction, synchronization | An equivalent implementation demonstrably changes throughput, memory or scalability. |

### The contract for each operation

Record these before designing a new user option. The catalog identifies the distinguishing quantity and test. A proposed entry still needs a concrete technical specification before implementation.

| Decision | Required information |
| --- | --- |
| Identity | Physical owner and scope, stable identity, compartment or reference geometry, continuous amount vs integer count vs intensive state, dimensions and admissible range. |
| Read | Required inputs, aliases, prior or current time level, spatial support, immutable vs mutable parameters and source of evidence. |
| Evaluate | Pure formula, eligibility, active interval, numerical assumptions, random key and draw semantics. Include the zero-input and saturation limits. |
| Request and commit | Demands, shared budgets, priority or sharing policy, sole writer, destinations, actual funded amounts, rejected amounts and publication time. |
| Lifetime | Initialization, insertion, division, relocation, type change, ingestion or fusion, loss, slot reuse and restore. Mark inapplicable cases or explicitly reject unsupported combinations. |
| Observe | Downstream consumer, raw intermediate, native event, measurement transformation, units, denominator, missingness and comparison control. |
| Cost | Frequency, participating cells, voxels or edges, persistent bytes, scratch, extra memory traffic, launches, output bytes and disabled path. |

**Admission rule.** First try composition. For example, a reversible complex can use two declared reactions and conserved inventories. An oscillation can emerge from feedback. Neither needs a universal new opcode. In contrast, two modules sharing a limited resource require agreement on commit semantics even if their rate laws are identical.

### What might actually be irreducible?

The catalog deliberately includes higher-level operations so a proposed set of primitives can fail a real use case. Here is a **candidate basis** for the behavior of a model. Each row names an effect or a boundary that an optimizer must preserve. These are design contracts, not proposed runtime instructions.

| Operation | Input → result | What would break if it were implicit? |
| --- | --- | --- |
| Declare | Identity, scope, units, allowed states → typed quantity | An alias could allocate a second pool. |
| Initialize | Definition and starting measurements → first state | A cell entering late could inherit a previous slot's history. |
| Read | Owner, quantity and time level → value | A feedback loop could read a partially updated state. |
| Transform | Typed values and pure function → derived value | An amount could be mistaken for concentration. |
| Select | Predicate and population or graph → eligible set | A dynamic selection could replace a fixed cohort. |
| Relate | Endpoints and context → persistent link or transient adjacency | Two equal contact counts could erase partner identity. |
| Reduce | Values grouped by owner → sum, extrema, count or statistic | A shared resource could be treated as private. |
| Draw | Distribution and reproducible event key → sample | A layout change could alter biological randomness. |
| Request | Current state, law and interval → proposed extent | An unfulfilled demand could be counted as production. |
| Allocate | Requests, constraints and policy → feasible grants | Two pathways could spend the last unit twice. |
| Transfer | Granted extent and weighted sources and destinations → paired deltas | Crediting a product could leave its source unchanged. |
| Advance | State, dynamics, interval and solver → candidate next state | Solver error and model assumptions could become inseparable. |
| Detect | Guard and prior state → event eligibility and time | A persistent condition could repeatedly initiate a one-shot event. |
| Schedule | Event, owner and time → pending action | A delayed event could be lost or applied to a reused slot. |
| Commit | Validated deltas or state transitions → published state and receipts | Observers could see a mixture of pre- and post-update states. |
| Change ownership | Create, partition, merge, transform or retire → identities and transferred state | Division, fusion and loss could double-count material or ancestry. |
| Observe | Committed state, sampling rule and cohort → record | A reporter call could masquerade as a biological transition. |

For example, phosphorylation lowers to reading enzyme and substrate, evaluating a rate, requesting conversion, allocating substrate and energy, committing stoichiometric transfers and observing the modified fraction. A spatial uptake law adds a cell–voxel relation and a reduction by voxel. A delayed transition adds detection, scheduling and cancellation. A feature that needs none of those additional effects should incur none of their costs.

**Fusion boundary.** Combine pure work that reads the same time level. Never move a transfer across allocation, sample a mutable value across a commit, share a random draw merely because the distributions match or reorder conflicting events without proof. A dependency graph belongs in preparation unless live topology demands updates. Even then, update only the affected edges.

## Two conserving models can disagree

In the existing [shared-supply integration case](../tests/python/integration/test_intracellular_chemistry_run.py), reactions A → P and A + B → Q each request 1 fmol. Initially A = 1 fmol and B = 0.1 fmol. Both products start at zero.

| Allocation in [chemical_allocation.h](../src/simulation/cell/chemistry/allocation.h) | A left | B left | P | Q |
| --- | ---: | ---: | ---: | ---: |
| One pass, `legacy` | 0.4 | 0 | 0.5 | 0.1 |
| Redistribute after B runs out, `share` | 0 | 0 | 0.9 | 0.1 |

In one pass, each branch initially gets at most half its request from A. B limits Q to 0.1. With redistribution, both branches first receive 0.1. The branch producing P can then use the remaining 0.8. Both satisfy A + P + Q = 1 and B + Q = 0.1. A conserved total alone cannot detect a change in policy.

A host probe called both allocators and the product update on identical continuous requests. It exercised FP32 and FP64, both reaction orders and B equal to 0, 0.1 and 1 fmol. The central case above held for both orders and precisions. At B = 0 the two P values were 0.5 and 1. At B = 1 they agreed at 0.5. This is an isolated allocation check. A complete synthesis model may also reserve ATP, translation capacity or whole molecules.

Today the code selects the one-pass route when synthesis is disabled and counting is off. The other route shares demand after applicable reservations. **Make the selected policy visible in the resolved model.** Test an unrelated module being enabled before treating composition as semantics-preserving. Keep historical behavior available. Choosing which physical competition model belongs in a study is a scientific decision.

<details>
<summary>Reproduce the isolated host check with a C++20 compiler</summary>

Run in Bash from the repository root. The columns are precision bits, reversed order, redistribution enabled, initial B, final A, final B, P and Q. This calls the native helpers directly without a device build.

```bash
set -eu
work=$(mktemp -d)
cat > "$work/probe.cpp" <<'CPP'
#include "simulation/cell/chemistry/allocation.h"
#include <array>
#include <cmath>
#include <iostream>
using namespace BioFVM;

int main() {
    const chemical_term terms[]{{0,1},{2,1},{0,1},{1,1},{3,1}};
    const chemical_reaction r[]{{.first=0,.products=1,.end=2}, {.first=2,.products=4,.end=5}};
    for (bool reverse : {false,true}) {
        const chemical_reaction ordered[]{r[reverse],r[!reverse]};
        const reaction_batch batch{ordered,terms,2,4};
        for (real b : {real(0),real(0.1),real(1)}) {
            for (bool share : {false,true}) {
                std::array<real,14> data{1,b};
                auto w=chemical_workspace::row(data.data(),4,2,false);
                w.remaining[0]=1;
                w.remaining[1]=b;
                w.requests[0]=w.requests[1]=1;
                if (!(share ? batch.requests().share(w) : batch.requests().legacy(w))) return 1;
                synthesis_step step{};
                if (!step.products(batch,w,protein_synthesis_program{})) return 2;
                std::cout << sizeof(real)*8 << " " << reverse << " " << share << " " << b;
                for (int i=0; i<4; ++i) std::cout << " " << w.remaining[i];
                std::cout << "\n";
            }
        }
    }
}
CPP
for mode in 0 1; do
    c++ -std=c++20 -Isrc -DPHYSICELL_FP32="$mode" "$work/probe.cpp" -o "$work/probe"
    "$work/probe"
done
```

</details>

## A compartment name is not a volume

[IntracellularSpecies](../python/physicell/chemistry.py) accepts a name, optional substrate alias, initial amount and inventory. The typed constructor rejected a `compartment` keyword in this review. [The cell sampler](../src/simulation/population/phenotype/chemistry/advance.cpp) supplies one inverse whole-cell volume to [generic species regulators and concentration-dependent rates](../src/simulation/cell/chemistry/reaction_inputs.h). Dedicated mechanisms can use other compartments.

**Synthetic test.** Keep 0.001 fmol of nuclear cargo in a 2,000 µm³ cell. Change nuclear volume from 100 to 200 µm³ while preserving total cell volume. The intended local concentration changes from 0.010 to 0.005 mM. The whole-cell calculation gives 0.0005 mM in both cases. Separate names preserve amounts, but do not supply the missing denominator. Test a local regulator and its consumer next. A static rate rescaling would fail when the volume changes during a run.

## Coverage and status

**E** means an existing reusable path for the stated operation. **S** means a specialized or restricted path, including internal engine operations. **C** means a composition to try with existing mechanisms. **P** means a proposed general capability with an explicit test. The last two categories are design candidates. They do not imply that a particular experiment requires them. A test in the last column is a specification unless a result is explicitly reported.

The first twelve families cover model behavior and state. A and X cover numerics and execution. O covers observation and inference. API entries index all 105 exports in [the Python package](../python/physicell/__init__.py) once by primary family. Module-local names, YAML-only settings and internal implementation details do not all appear in that export list. This index is a coverage check, not evidence of support for every combination.

Independent checks on the taxonomy came from [SBML package boundaries](https://sbml.org/documents/specifications/level-3/version-1/) for composition, constraints and spatial processes, [SBML Multi](https://sbml.org/documents/specifications/level-3/version-1/multi/) for multistate species, [Catalyst](https://docs.sciml.ai/Catalyst/stable/) for different mathematical interpretations of one network, and [SED-ML](https://sed-ml.org/) for experiments and derived measurements. No file-format compatibility is implied.

### Try to break the proposed basis

These are suggested software challenges for the five examples in the architecture discussion. They are deliberately reduced hypotheses. No particular biochemical rate or cellular response is assumed.

| Example | First configuration to try | Distinction that could require a new primitive |
| --- | --- | --- |
| MAPK | Chain two modification cycles (RX08) and close a feedback loop (R08). | Equal total modified protein with different combinations of occupied sites. Expand explicit states first, then test site rules (RX11) against that reference. |
| PI3K–AKT–mTOR | Split mobile and recruited material into two pools, then regulate an existing translation budget (B05). | Equal recruited amounts at different membrane areas. Match surface density independently of whole-cell concentration (Q06). |
| AMPK | Let two consumers share ATP, vary recharge, observe committed growth and maintenance (B01–B05). | Equal ATP with different adenylate ratios. Determine whether a typed ratio (R09) is needed and define the zero case. |
| Mitochondrial metabolism | Test the existing oxygen-dependent ATP program (B07) with uptake restricted and restored. | Equal substrate levels at different membrane potentials require charge and energy accounting (T08–T09) if that is the intervention. |
| Autophagy | Use sequestration, loss and recycling reactions (RX07, G05). | Equal cargo amounts with different compartment numbers or delivery times may require compartment topology (Q07), trafficking (T11) or delay (R11). |

**First composition test.** Combine two independently authored modules consuming one pool. Run each alone, both together and both with one disabled. Permute their order. Reconcile the source and all products, verify the intended allocation policy, check that a disabled module changes neither active outcomes nor random draws, and compare the compiled result with a hand-written reference. Repeat across division and restart. A divergence in any one of these checks is more informative than a count of supported pathways.

**First performance test.** Measure the original engine workload, a single simple profile, a mixed population with one rare large profile and the same mixture with the rare module omitted. Separate physical work from the overhead of describing it by comparing equivalent explicit and composed inputs for every case. Record allocated bytes per slot, scratch and peak device storage, kernel launches and loop time. Use the [matched baselines and timing protocol](biological-systems-brief.md#what-would-convince-us). Do not infer speed from this inventory.

**How to find omissions.** Add a row when an experiment needs a distinct owner, unit, topology, history, conservation rule, event or readout that none of the current rows can represent. If a new example is just a composition, add a test instead. Atomistic motion, fluid dynamics beyond prescribed fields and hardware-specific instruction sets are outside this cell-and-well inventory. Changes in scope require another audit.

## Family index

| Family | E | S | C | P | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| [ID · Identity, scope and units](#identity-scope-and-units) | 5 | 1 | 0 | 3 | 9 |
| [Q · Quantities, geometry and representation](#quantities-geometry-and-representation) | 2 | 3 | 0 | 3 | 8 |
| [RX · Reaction laws and stoichiometry](#reaction-laws-and-stoichiometry) | 6 | 2 | 2 | 2 | 12 |
| [B · Budgets, competition and constraints](#budgets-competition-and-constraints) | 1 | 7 | 0 | 2 | 10 |
| [R · Sensing, regulation and memory](#sensing-regulation-and-memory) | 4 | 3 | 1 | 4 | 12 |
| [G · Gene expression, turnover and growth](#gene-expression-turnover-and-growth) | 0 | 7 | 1 | 2 | 10 |
| [D · Template replication, damage and repair](#template-replication-damage-and-repair) | 0 | 10 | 0 | 1 | 11 |
| [T · Transport across interfaces](#transport-across-interfaces) | 3 | 3 | 1 | 4 | 11 |
| [F · Fields, boundaries and fluid operations](#fields-boundaries-and-fluid-operations) | 3 | 7 | 0 | 2 | 12 |
| [M · Motion, shape and mechanics](#motion-shape-and-mechanics) | 4 | 7 | 0 | 2 | 13 |
| [L · Relations, lifecycle and inheritance](#relations-lifecycle-and-inheritance) | 4 | 10 | 0 | 2 | 16 |
| [N · Randomness and heterogeneous populations](#randomness-and-heterogeneous-populations) | 0 | 7 | 0 | 2 | 9 |
| [A · Mathematical operators and solvers](#mathematical-operators-and-solvers) | 1 | 7 | 0 | 7 | 15 |
| [X · Execution, storage and scheduling](#execution-storage-and-scheduling) | 4 | 6 | 0 | 5 | 15 |
| [O · Observations, experiments and inference](#observations-experiments-and-inference) | 3 | 6 | 1 | 3 | 13 |
| **Total** | 40 | 86 | 6 | 44 | 176 |

## Identity, scope and units

Resolve on the host. A name collision must never silently create a second resource or merge distinct pools.

[model](../python/physicell/model.py) · [profile resolution](../python/physicell/study_profiles.py) · [native packing](../src/engine/setup/chemistry/reactions.cpp)

API · `Model`, `CellType`, `Phenotype`, `IntracellularSpecies`, `Substrate`

| ID | Status | Operation | State or operands | Decisive check |
| --- | --- | --- | --- | --- |
| ID01 | E | Declare a pool | Named species and amount in fmol | Unknown species fails before launch. |
| ID02 | E | Alias a membrane pool | One field and its internal amount | A second initializer must fail. Uptake appears once. |
| ID03 | E | Declare a conserved inventory | Positive weights per species | One complex carries both partners through binding and release. |
| ID04 | S | Resolve units | Declared dimensions and supported conversions | Equivalent nM and mM baths resolve equally. A rate in the wrong units fails. |
| ID05 | E | Inherit or replace a definition | Named records, parent and explicit overrides | Omission inherits. An explicit supported empty value clears. |
| ID06 | E | Resolve a named parameter | Value, units, evidence, affected paths | Changing one input reaches all declared sites and leaves its reference intact. |
| ID07 | P | Bind module ports | Typed imports and exports with explicit aliases | Two modules share one ATP pool only when the connection is declared. Reject conflicting owners. |
| ID08 | P | Qualify identity by compartment and form | Entity, location, modification and complex membership | A query for free nuclear cargo excludes bound and cytoplasmic copies. |
| ID09 | P | Check dimensions across expressions | Dimensions of arguments, results and time basis | Reject a sum of amount and concentration even if both operands are valid alone. |

## Quantities, geometry and representation

A continuous amount, an integer count and an intensive signal need distinct update and inheritance rules. Derive values when the conversion is lossless.

[volume storage](../src/simulation/population/storage/mechanics/volume.h) · [molecule events](../src/simulation/primitives/stochastic/molecule_events.h) · [reaction inputs](../src/simulation/cell/chemistry/reaction_inputs.h)

API · `Volume`, `CountedProtein`, `BufferComponent`, `BufferModel`

| ID | Status | Operation | State or operands | Decisive check |
| --- | --- | --- | --- | --- |
| Q01 | E | Hold a continuous amount | fmol per owner | Double volume at fixed amount. Amount stays constant. |
| Q02 | S | Hold an indivisible count | Integer molecules and amount conversion | A one-copy resource can be consumed or inherited exactly once. |
| Q03 | E | Convert amount to concentration | fmol, µm³ and mM | At fixed amount a doubled reference volume halves concentration. |
| Q04 | S | Track volume components | Nuclear and cytoplasmic solids and fluids in µm³ | A change of water alters volume without synthesizing solids. |
| Q05 | S | Track external capacity | Wet volume, floor area and layer depth | Equal amounts in different fills give different concentrations. |
| Q06 | P | Use a compartment-specific measure | Named volume, area or length per reaction participant | Double only nuclear volume at fixed total volume. Nuclear concentration halves. |
| Q07 | P | Track changing compartment topology | Create, split, merge or remove a bounded compartment | Two equal stores merge without loss. Removing a store requires a destination for its cargo. |
| Q08 | P | Switch count and continuum representations | Conversion threshold, residual amount and RNG policy | Repeated crossings cannot manufacture molecules, lose residuals or bias a rare event. |

## Reaction laws and stoichiometry

A rate is a request. Products, costs and diagnostics must use the extent actually committed. Work should scale with participating terms.

[rate laws](../src/simulation/cell/chemistry/reaction_inputs.h) · [allocation](../src/simulation/cell/chemistry/allocation.h) · [extracellular reactions](../src/simulation/field/chemistry/extracellular.cpp)

API · `IntracellularReaction`, `IntracellularChemistry`, `ExtracellularChemistry`, `ExtracellularConversion`, `MobileBinding`, `SurfaceBinding`

| ID | Status | Operation | State or operands | Decisive check |
| --- | --- | --- | --- | --- |
| RX01 | E | Apply a fixed source or sink | fmol/min and explicit external boundary | Zero rate changes nothing. Count material crossing the boundary once. |
| RX02 | E | Apply first-order conversion | Driver amount and rate in 1/min | Double available driver well below depletion. Initial request doubles. |
| RX03 | E | Apply bimolecular mass action | Two reactants and rate in 1/(mM min) | Dilution changes collision rate. A homodimer consumes two monomers. |
| RX04 | E | Saturate a flux | Half-saturation in mM and maximum fmol/min | At the half point request half the maximum before resource limits. |
| RX05 | E | Catalyze without consuming the catalyst | Active enzyme fmol, turnover and substrate half point | Double enzyme at excess substrate. Catalyst inventory stays fixed. |
| RX06 | E | Apply a stoichiometric update | Sparse reactant and product terms per event | Exhaust one required partner. No unmatched product can appear. |
| RX07 | C | Bind and release a complex | Forward and reverse reactions with one shared inventory | Block release while keeping association. Bound fraction changes, total stays fixed. |
| RX08 | C | Convert a modification state | Modified and unmodified forms, donor and spent products | Prevent donor supply. Modified form cannot rise through the blocked route. |
| RX09 | S | Reversibly bind a mobile ligand | Free, carrier and complex amounts per wet voxel | A complete medium exchange removes mobile complex. |
| RX10 | S | Occupy and release stationary sites | Surface capacity, bound material and explicit loss | A wash clears free ligand. Only retained sites can release it again. |
| RX11 | P | Match a rule against molecular sites | Bond identity, site occupancy and allowed transitions | Blocking one site must leave an independent second site available. |
| RX12 | P | Constrain reversible cycles | Equilibrium constants, driving reservoirs and reaction cycles | Reject an inconsistent closed passive cycle. Keep an explicitly driven cycle distinguishable. |

## Budgets, competition and constraints

The engine owns the shared debit. A module may request energy, substrate or catalytic time. It may only spend the grant it receives.

[chemical allocation](../src/simulation/cell/chemistry/allocation.h) · [biosynthesis](../src/simulation/cell/metabolism/biosynthesis.h) · [cell exchange](../src/simulation/population/transport/membrane/exchange.cpp)

API · `ATPAccounting`, `ATPCoupling`, `MaintenanceDemand`, `Biosynthesis`, `BiomassStoichiometry`, `MinimumSupply`, `MinimumBiomass`, `CarbonEntry`, `CarbonReaction`, `CarbonSpecies`, `CarbonTerm`, `Conversion`, `Glycolysis`, `Oxidation`, `Metabolism`

| ID | Status | Operation | State or operands | Decisive check |
| --- | --- | --- | --- | --- |
| B01 | E | Aggregate competing demand | Requests by pool per substep | Reversing two equal competitors preserves their allocations within precision. |
| B02 | S | Limit a coupled request by several resources | Required coefficients and available amounts | Exhaust a shared and a private input separately. Check residual supply and both products. |
| B03 | S | Reserve maintenance and expose shortfall | ATP demand and payment in fmol | At insufficient supply the unmet demand rises and downstream capacity falls. |
| B04 | S | Recharge and spend energy carriers | ATP, ADP, potential, actual turnover | No recharge without available carrier. Total carrier accounts for all external sources. |
| B05 | S | Share a finite production capacity | Residue or enzyme throughput per minute | Two simultaneous consumers cannot each receive the entire capacity. |
| B06 | S | Route metabolic conversions | Substrate consumption and product yields | Reduce actual uptake and verify the downstream product falls with it. |
| B07 | S | Couple oxidation to available oxygen | Oxygen and fuel use with ATP production | Remove either input independently. Reconcile both fields with realized output. |
| B08 | S | Compute buffer equilibrium | Acid equivalents, buffer amounts and pH | Identical acid release with different buffer capacities changes pH. A disabled response leaves behavior unchanged. |
| B09 | P | Select an allocation policy | Priorities, bounds or weights for a declared shared resource | Under scarcity a policy change redistributes grants without changing total spending. |
| B10 | P | Solve a constrained steady state | Flux bounds, stoichiometry, explicit objective and time window | Detect infeasible constraints. Report alternate optima if they affect the readout. |

## Sensing, regulation and memory

A sensed value must identify its source, unit and sampling instant. A pure expression should not require a persistent column.

[signals](../src/simulation/cell/chemistry/reaction_inputs.h) · [rules](../src/simulation/population/phenotype/interactions/rules.h) · [checkpoint](../src/simulation/cell/fate/checkpoints/entry.h)

API · `ReactionRegulator`, `HypoxiaResponse`, `PressureInhibition`, `GrowthControl`, `MolecularCheckpoint`, `ExpressionCapacity`, `TranslationActivity`

| ID | Status | Operation | State or operands | Decisive check |
| --- | --- | --- | --- | --- |
| R01 | E | Read a typed signal | Local amount, field, pressure, contact or cell state | An absent source must fail setup where required. A measured zero remains zero. |
| R02 | E | Apply activation or inhibition | Hill coefficient and half value with source units | At half input, test each direction and check limiting values. |
| R03 | E | Combine reaction regulators | Product of configured response factors | An inactive required activator blocks a second positive input. |
| R04 | E | Restrict eligibility | Phase, generation or cycling state | Change only generation. The designated reaction changes only in that generation. |
| R05 | S | Gate a transition | Measured complex or resource threshold | Block the gate while the phase clock remains eligible. Check actual exit. |
| R06 | S | Retain exposure memory | Hypoxia or energy shortfall over minutes | Equal final input after different histories produces different stored state. |
| R07 | S | Apply hysteresis | Separate entry and release conditions | At the same intermediate input, prior high and low states remain distinguishable on replay. |
| R08 | C | Construct feedback | Production or turnover reads a prior committed product | Break one feedback connection and inspect the time course at unchanged external input. |
| R09 | P | Compose typed expressions | Arithmetic, ratios, piecewise operations and explicit missing-value rules | A zero denominator produces the declared result or diagnostic. No implicit infinity. |
| R10 | P | Compose logical or multilevel transitions | AND, OR, NOT and declared update order | Enumerate the truth table and test simultaneous conflicting inputs. |
| R11 | P | Delay a particular event | Timestamp, payload, cancellation and owner | Deliver a short pulse after a fixed delay without broadening it. Replay across a checkpoint. |
| R12 | P | Integrate a rolling window | History length, units and expiration rule | Two pulses with equal total area produce distinct values once the older one expires. |

## Gene expression, turnover and growth

Keep continuous and counted options explicit. Transcription, translation, maturation and growth are separable interventions.

[chromatin](../src/simulation/cell/expression/chromatin.h) · [protein synthesis](../src/simulation/cell/expression/translation.h) · [gene expression tests](../tests/python/integration/test_gene_expression_run.py)

API · `GeneExpression`, `ChromatinLocus`, `ProteinProduction`, `ProteinSynthesis`, `SolidGrowth`

| ID | Status | Operation | State or operands | Decisive check |
| --- | --- | --- | --- | --- |
| G01 | S | Switch a promoter | ON and OFF rates in 1/min and initial state | Equal average production with different switching rates can change the distribution. |
| G02 | S | Write, lock or erase accessibility | Fractional locus occupancy and rates | Remove a writer versus add an eraser. Inspect residual accessibility and expression. |
| G03 | S | Produce and degrade messages | Transcript count, precursor cost and decay | Turning off transcription leaves existing messages available until turnover. |
| G04 | S | Translate and mature a product | Message, residue cost, energy and immature inventory | With translation present and maturation blocked, immature product accumulates without active output. |
| G05 | S | Degrade and recycle | Turnover and recovery yield of free or bound species | Recover the declared fraction once and release remaining partners. |
| G06 | S | Change production capacity over time | Activity fraction and inherited capacity | Distinguish low synthesis from rapid loss using production and abundance together. |
| G07 | S | Convert structural material to growth | Net residues and µm³ per fmol | With identical external volume settings, suppress net production and inspect actual solid growth. |
| G08 | C | Retain function after cue removal | Persistent state or type change plus a downstream conversion | Transient reporter induction alone must not yield maintained function in progeny. |
| G09 | P | Represent transcript alternatives | Template, precursor, alternative products and processing times | Route the same precursor to different products without duplicating total message. |
| G10 | P | Track processive machines | Available, engaged and released units, position and occupancy | Distinguish blocked initiation from delayed elongation at equal final protein output. |

## Template replication, damage and repair

These provide demanding examples of bounded progress, multisite occupancy and competing recovery. Their current specialized owners are reference implementations.

[replication](../src/simulation/cell/replication/forks/progress.h) · [fork response](../src/simulation/cell/replication/forks/response.h) · [repair](../src/simulation/cell/replication/repair/lesions.h)

API · `Replication`, `ReplicationForks`, `OriginLicensing`, `DormantOrigins`, `ForkRecovery`, `ForkCleavage`, `ForkTermination`, `ForkRepriming`, `ForkRemodeling`, `ForkPolymerase`, `ForkTolerance`, `DNADamage`, `LesionClass`, `LesionRepair`

| ID | Status | Operation | State or operands | Decisive check |
| --- | --- | --- | --- | --- |
| D01 | S | License a finite number of sites | Free and loaded units and physical ceiling | Increasing supply above capacity leaves excess free. |
| D02 | S | Activate or reserve sites | Available, active and dormant counts | New origin firing must be distinguishable from recovery of an existing fork. |
| D03 | S | Advance bounded progress | Copied bp, remaining template and paid amounts | A final partial step consumes exactly the remaining cost. Insufficient supply holds exit. |
| D04 | S | Choose among competing substrates | Concentrations, affinities, catalytic rates and incorporated amounts | Hold the ratio constant and change total supply. Separate composition from speed. |
| D05 | S | Block or pause a moving front | Shortage, bound obstacle and activity | Refeeding clears a shortage but cannot erase a bound obstacle by itself. |
| D06 | S | Exchange an engaged enzyme | Free and bound inventory, recruitment, handoff and return | Prevent return after bypass. A completed tract need not imply resumed motion. |
| D07 | S | Skip and revisit a region | Repriming, gaps, protection, collapse and stalled fronts | Compare the same progress with different unfilled gaps. Repair costs must survive division. |
| D08 | S | Induce distinct lesion classes | Lesions per event or unit of committed copying | Prevent actual incorporation at unchanged requested flux and observe induced damage. |
| D09 | S | Repair shared damage | Substrate, repair capacity, excised product and residual damage | Two lesions compete for one finite enzyme. Zero capacity must prevent both repairs. |
| D10 | S | Permit completion after quality checks | Remaining work, damage and checkpoint activity | Same elapsed S phase with and without residual work leads to different exit eligibility. |
| D11 | P | Track a particular site or allele | Interval or site identity and state per template | Equal lesion counts at different loci must be distinguishable when only one locus controls the readout. |

## Transport across interfaces

A signed flux is one transaction between two owners. Preserve direction, area, time and currency.

[membrane kinetics](../src/simulation/cell/metabolism/oxidation.h) · [voxel exchange](../src/simulation/population/transport/membrane/exchange.cpp) · [spatial support](../src/simulation/population/transport/membrane/support.cpp)

API · `MembraneExchange`, `ReversibleCarrier`, `MichaelisMenten`, `Secretion`, `VesselExchange`, `PerfusedVessels`

| ID | Status | Operation | State or operands | Decisive check |
| --- | --- | --- | --- | --- |
| T01 | E | Export or secrete to a field | Target concentration, secretion rate or net export | Check net field gain. Declare the source when export has no finite intracellular debit. |
| T02 | E | Consume by saturable uptake | Maximum fmol/min and half concentration | Two cells sharing a nearly depleted voxel cannot consume more than supplied. |
| T03 | E | Exchange reversibly by permeability | Inward and outward µm/min and concentration difference | Block entry or efflux separately and compare intracellular parent during washout. |
| T04 | S | Exchange through a saturable carrier | Finite throughput and half concentration | At high gradient distinguish a plateau from linear permeability. |
| T05 | S | Distribute demand over a footprint | Weighted voxel support and realized uptake | Cross a voxel boundary and reconcile the sum of field losses with received material. |
| T06 | S | Exchange with a vessel or reservoir | Permeability, exchange area and supply concentration | Remove perfused supply while retaining diffusion. Compare the nearby field. |
| T07 | C | Transfer between explicit internal pools | Opposing first-order reactions with a shared inventory | Block one direction. Total cargo remains constant. A compartment-volume change is a separate test. |
| T08 | P | Couple active transport to energy | Membrane flux and stoichiometric energy cost in one grant | Remove usable energy at unchanged gradient. A powered transfer must stop without leaking cargo. |
| T09 | P | Couple solute and charge transport | Valence, membrane voltage, conductance and capacitance | Reverse potential at fixed concentrations and reconcile transported charge. |
| T10 | P | Move solvent under pressure or osmotic gradients | Permeable area, water flux, pressure and volumes | Impermeant solute changes concentration without crossing the interface. |
| T11 | P | Traffic a membrane patch or vesicle | Membrane area, cargo and source and destination compartments | Internalization removes surface sites and cargo. Recycling and degradation have distinct returns. |

## Fields, boundaries and fluid operations

Distinguish a cell, a chemical voxel, a wet column and a whole well. Equal bulk concentrations do not imply equal local exposures.

[field solver](../src/simulation/field/diffusion/advance.cpp) · [wet mesh](../src/simulation/field/mesh/well_mesh.cpp) · [circulation](../src/simulation/field/fluid/circulation.cpp) · [fluid inputs](../python/physicell/fluid.py)

API · `Domain`, `WellGeometry`, `WellFluid`, `BoundaryChange`, `MediumChange`, `LiquidEvent`, `LiquidFlow`, `SurfaceGas`, `ConditionedMedium`, `MediumTransfer`

| ID | Status | Operation | State or operands | Decisive check |
| --- | --- | --- | --- | --- |
| F01 | E | Initialize a field | Uniform or spatial concentration and grid dimensions | Concentration times wet capacity recovers the supplied amount. |
| F02 | S | Locate a wet voxel | Position, wet mask, physical height and exact index | Two positions straddling an edge may round to the same saved coordinate. Sampling must follow the native index. |
| F03 | E | Diffuse and decay | Diffusivity in µm²/min and first-order loss | A uniform closed field stays uniform without a sink. Test a pulse and an explicit sink separately. |
| F04 | E | Apply a boundary condition | Fixed faces, closure and scheduled changes | Changing one face changes only the intended field. Account for reservoir exchange. |
| F05 | S | Transfer through a gas interface | Equilibrium concentration and transfer velocity | Compare zero transfer with top supply at fixed bottom demand. Reconcile top flux. |
| F06 | S | Resolve depth | Layer spacing, local capacity and sampling height | Same bulk dose can give different bottom signals in one and many layers. |
| F07 | S | Move a liquid mixture | Directed balanced flows in µm³/min | Reverse prescribed flow. Arrival order changes and total tracer stays fixed. |
| F08 | S | Deliver in a region over time | Wet masks, added volume, composition and duration | Center and edge pulses with equal input produce different local arrival times. |
| F09 | S | Withdraw, evaporate and refill | mL, composition and event order | Sampling and evaporation of the same volume remove different amounts of nonvolatile tracer. |
| F10 | S | Transfer conditioned medium | Withdrawn mobile amounts and recipient capacity | Recipient gain matches donor withdrawal. Cells and stationary reservoirs stay behind. |
| F11 | P | Solve a flow field from forces | Pressure, viscosity, moving boundary and velocity | Two inlet pressures produce computed velocities. Replaying prescribed velocities cannot test this prediction. |
| F12 | P | Resolve a moving or anisotropic interface | Changing region, tensor diffusivity or permeability jumps | Rotate the material axis at fixed dose. Verify directional transport and mass across the interface. |

## Motion, shape and mechanics

Search reach, force geometry, membrane exchange area and image area are distinct. An analyst can change one without silently changing all four.

[forces](../src/simulation/cell/mechanics/contact/forces.h) · [footprint](../src/simulation/cell/mechanics/plate/footprint.h) · [plate inputs](../python/physicell/plate.py) · [multilayer tests](../tests/python/integration/test_multilayer_run.py)

API · `Mechanics`, `Motility`, `Chemotaxis`, `AdvancedChemotaxis`, `FiberMatrix`, `ContactGuidance`, `PlateSurface`, `PlateAttachment`, `PlateWash`, `CellSpreading`, `BasalTraction`, `LiveExtrusion`

| ID | Status | Operation | State or operands | Decisive check |
| --- | --- | --- | --- | --- |
| M01 | E | Find spatial neighbors | Position, interaction reach and bin membership | A stationary cell that spreads across a bin boundary acquires the correct neighbor. |
| M02 | E | Apply pair forces | Adhesion, repulsion, separation and interaction range | Change one affinity at fixed overlap. Exclude self interaction. |
| M03 | S | Measure contact and compression | Intersection, type counts and pressure | A constrained cell can have nonzero pressure and zero movement. |
| M04 | E | Integrate motion | Velocity and mechanics clock | At zero force and motility a cell stays put. Refine the step for moving pairs. |
| M05 | E | Persist or bias active motion | Speed, persistence, bias and gradient | Reverse the gradient at unchanged speed and compare displacement statistics. |
| M06 | S | Align to a fiber field | Matrix orientation and response | Rotate the matrix at fixed chemical cue and compare direction. |
| M07 | S | Settle and bind to a surface | Clearance, speed, attachment and release rates | Hold arrival time fixed and vary binding. Time above the surface cannot earn adhesion. |
| M08 | S | Spread at fixed volume | Area in µm², height and relaxation time | Area changes contact, with no automatic change in pool concentration. |
| M09 | S | Compute substrate traction | Stiffness, coating and footprint | Vary stiffness at fixed coating. Test the configured downstream consumer independently. |
| M10 | S | Resolve axial contact and lift | Elevation and vertical extent | Cells with overlapping projections but disjoint heights cannot make a basal contact. |
| M11 | S | Extrude, reattach or wash away | Pressure history, stroke, plate state and retention | A live extrusion can reattach. Physical loss is neither death nor an optical exit. |
| M12 | P | Resolve polarized or deformable shape | Axes, orientation, surface geometry and stress | At fixed volume and area, rotate a cell and test contact direction. |
| M13 | P | Remodel a shared matrix | Local material amount, orientation, crosslinks and stress | Remove a depositing cell. A later cell should sense the retained track if remodeling is enabled. |

## Relations, lifecycle and inheritance

A lifetime is identified by stable cell ID and generation. A storage slot is temporary. Committed events must survive relocation and replay.

[lifecycle](../src/simulation/population/lifecycle/commit.cpp) · [attack graph](../src/simulation/population/mechanics/attacks/graph.h) · [spindle](../src/simulation/cell/fate/mitosis/progression.h) · [lineage](../python/physicell/lineage.py)

API · `InitialConditions`, `Cycle`, `PhaseDuration`, `PhaseTransition`, `DeathModel`, `DeathParameters`, `IntrinsicApoptosis`, `Caspase9Timer`, `DivisionPartition`, `Mitosis`, `MitoticSlippage`

| ID | Status | Operation | State or operands | Decisive check |
| --- | --- | --- | --- | --- |
| L01 | E | Seed or insert a population | Identity, type, position, molecular state and time | A scheduled cohort enters once even across restart. |
| L02 | E | Create, retain or remove an edge | Endpoint IDs, spring state, rates and capacity | Move one endpoint between slots. A later detachment must remove the correct link. |
| L03 | S | Select a target and resolve claims | Eligible pairs and finite per-target participation | Competing attackers cannot claim an unavailable target. Permute storage slots. |
| L04 | S | Maintain a directed interaction | Attacker, target, elapsed interaction and damage | Two equal local densities with different partners produce different interaction histories. |
| L05 | S | Ingest or fuse | Survivor identity and declared transfer fractions | Charge transferred and discarded material once. Reject unsupported state combinations. |
| L06 | E | Advance a phase clock | Elapsed time, rate or duration and transition graph | Compare a fixed duration, a stochastic transition and imported phase age. |
| L07 | S | Resolve spindle attachment | Attached, unattached and erroneous template groups | Equal M duration with distinct errors changes segregation even if the checkpoint opens. |
| L08 | S | Commit or fail division | Nuclei, template demand and cleavage outcome | Slippage and failed cleavage retain one lifetime with different nuclear state. |
| L09 | E | Create daughters | Birth IDs, ancestry, time and placement | A successful division adds one net live cell. An aborted division adds none. |
| L10 | S | Partition an extensive amount | Total, shares and conserved inventory | Mother total equals both daughters combined, including bound forms. |
| L11 | S | Transmit an intensive or discrete state | Concentration, activity, memory or inherited switch | Check inherited versus reset state after an unequal split. |
| L12 | S | Transform identity | Destination type, retained pools and new behavior | A changed label must reach a different consumer. Reject incompatible layouts. |
| L13 | S | Commit a death program | Competing hazards, cleavage state and execution flag | Blocking execution preserves upstream signal and prevents death onset. |
| L14 | S | Lyse, release and remove | Remaining cargo, release fraction and removal time | A corpse disappearing cannot cause a second death or second release. |
| L15 | P | Accumulate heritable edits | Stable variant or allele identity and affected parameters | Two daughter branches with equal initial abundance diverge only after a transmitted change. |
| L16 | P | Keep arbitrary edge-local cargo or signaling memory | Relationship identity, transfer and expiry | Swap partners while preserving contact counts. Only the original pair retains history. |

## Randomness and heterogeneous populations

Record which draws belong to the plate, a cell, a reaction or an event. Seed equality alone cannot certify equivalent experiments.

[founder sampling](../python/physicell/founders.py) · [draws](../src/simulation/cell/mechanics/motion/directions.h) · [binomial](../src/simulation/primitives/stochastic/binomial.h) · [counted events](../src/simulation/primitives/stochastic/molecule_events.h)

API · `FounderField`, `FounderMaterialization`, `FounderPlan`, `materialize_founder_csv`

| ID | Status | Operation | State or operands | Decisive check |
| --- | --- | --- | --- | --- |
| N01 | S | Draw an initial distribution | Mean, variation, zero fraction and plate seed | Check the realized plate mean and zero count. Replay the same CSV. |
| N02 | S | Preserve or break correlations | Joint empirical rows, strata and permutations | Hold marginals fixed and compare within-stratum covariance. |
| N03 | S | Key a random draw | Seed, lifetime or cell, event, purpose and stream | Changing slot order must not change an ID-keyed draw. |
| N04 | S | Draw discrete production events | Poisson mean and funded event count | Verify zero intensity, mean and variance, then impose precursor scarcity. |
| N05 | S | Partition integer copies | Binomial or grouped joint allocation | Check probabilities zero and one, sister sums and shared group covariance. |
| N06 | S | Sample dwell or transition times | Rate, Erlang stages or fixed duration | Check survival or phase-time distributions under clock refinement. |
| N07 | S | Update an inherited propensity | Capacity history and daughter variation | Separate altered post-birth synthesis from unequal amounts at birth. |
| N08 | P | Correlate stochastic forcing across a region | Correlation length, time and covariance | At fixed marginals compare nearby and distant pairs outside shared ancestry. |
| N09 | P | Couple random streams across interventions | Stable draw mapping independent of unrelated changes | Inserting a disabled reaction must not shift draws for other reactions. Record where histories can no longer be paired. |

## Mathematical operators and solvers

These are ways of evaluating a model. Keep the physical law and the accuracy contract independent of the selected numerical method.

[field sweeps](../src/simulation/field/diffusion/thomas.h) · [local chemistry](../src/simulation/population/phenotype/chemistry/advance.cpp) · [extracellular solve](../src/simulation/primitives/reactions/reversible_binding.h) · [clock order](../src/simulation/population/timestep.cpp)

API · `TimeSettings`

| ID | Status | Operation | State or operands | Decisive check |
| --- | --- | --- | --- | --- |
| A01 | S | Evaluate local scalar and vector expressions | Indexed operands, coefficients and typed dimensions | Compare zero, saturation and a nonsingular interior point with independent arithmetic. |
| A02 | S | Solve a scalar equilibrium | Residual function, bracket and stopping criterion | Check both the residual and conserved amounts. Flag impossible inputs. |
| A03 | S | Advance a bounded analytic update | State, fixed coefficients over interval and dt | Compare one step with two half steps under the same constant coefficients. |
| A04 | S | Apply a sparse stoichiometric update | Reaction extents and lists of affected species | Compare with a dense reference on a small network including repeated terms. |
| A05 | S | Solve along a grid line | Tridiagonal stencil and boundary coefficients | Compare against a small dense solve including one-voxel and no-flux limits. |
| A06 | S | Split coupled operators | Ordered field, reaction and cell updates | Refine each clock separately. Compare both total material and first state transition. |
| A07 | E | Run distinct clocks and substeps | Diffusion, phenotype, mechanics and output intervals | A finer image clock must leave the internal update sequence unchanged. |
| A08 | S | Retain finite-precision corrections | Deferred debit, precision and owner | Repeated tiny charges match a wider-precision sum. Replay at nonzero remainder. |
| A09 | P | Integrate an arbitrary continuous system | Typed derivatives, tolerances and local error estimator | Compare exponential decay and a conserved coupled pair against known solutions. |
| A10 | P | Integrate stiff or algebraically constrained systems | Jacobian structure, algebraic residual and solver policy | Separate fast equilibrium from slow turnover. Check positivity and consistent initialization. |
| A11 | P | Locate an event within a step | Continuous guard, interpolation and tie policy | Two thresholds crossed in one step fire in physical order and only once. |
| A12 | P | Sample an exact jump or approximate leap | Propensities, finite populations and available time | Compare waiting times, extinction and occupancy distributions against a small enumerated chain. |
| A13 | P | Mix discrete, continuous and delayed dynamics | Synchronization points and pending event queue | A scheduled completion survives a clock change and cancels correctly on owner loss. |
| A14 | P | Adapt time resolution per group | Error criterion, synchronization and remaining budget | A fast subgroup cannot consume a shared voxel twice while other cells wait. |
| A15 | P | Solve sparse coupled systems | Matrix structure, factorization or preconditioner and residual | Verify a small reference solution and measure cost of symbolic reuse separately. |

## Execution, storage and scheduling

These are runtime operations for engineers. Expose estimated cost and reproducibility to analysts without making them choose a device layout.

[storage](../src/simulation/population/storage/column_setup.h) · [spatial index](../src/simulation/spatial/spatial_index.cpp) · [row exchange](../src/simulation/spatial/row_exchange.h) · [device group](../src/gpu/multi_gpu/device_group.h) · [checkpoint](../src/simulation/population/output/restart/checkpoint.cpp)

| ID | Status | Operation | State or operands | Decisive check |
| --- | --- | --- | --- | --- |
| X01 | E | Pack symbolic references into indices | Host records, typed handles and immutable profiles | Rename an entity consistently. Confirm the same quantities reach the same consumers. |
| X02 | E | Allocate optional columns | Live rows, reserved slots and enabled features | Omitting a feature avoids its optional allocations. Record any unavoidable fixed cost. |
| X03 | S | Map independent updates in batches | Per-cell or per-voxel work and scratch stride | Cross the 192-scalar workspace boundary with the same last reaction and inspect results. |
| X04 | S | Build and invalidate a spatial index | Voxel keys, sorted rows or ranges | A move or insertion must invalidate exactly the stale membership before the next consumer. |
| X05 | S | Gather, reduce and scatter by owner | Voxel groups, reaction terms or peer sums | Permute storage order. Check conservation, stable decisions and roundoff bounds. |
| X06 | S | Commit competing changes | Reservations, atomic claims or ordered commit | Two writers requesting the same target must obey the declared eligibility and capacity. |
| X07 | E | Compact or relocate rows | Stable identity, slots, columns and relationships | Move a surviving row into a hole. No birth, loss or duplicate mass is emitted. |
| X08 | S | Exchange state across devices | Partition ownership, ghost data and transfer epoch | Compare one device with a case that actually uses two. Reject unsupported combinations. |
| X09 | S | Capture a consistent frame | Frozen arrays, clocks and bounded staging | Changing write speed cannot mix two times or mutate the next step. |
| X10 | E | Checkpoint and restore | Inputs, clocks, cursors, RNG state or keys and persistent columns | Restart immediately before and after a transfer. No duplicate event and no changed-input replay. |
| X11 | P | Analyze dependencies and cycles | Read and write sets, effects and valid time levels | Reject an unresolvable same-step cycle. Permit explicit delayed feedback. |
| X12 | P | Eliminate dead work or share expressions | Reachability including hidden consumers and effects | An unobserved ATP drain must survive pruning. Sharing pure conversions cannot merge stochastic draws. |
| X13 | P | Specialize work by profile width | Execution groups, gather cost and scratch budget | Mix one large profile into many small ones. Compare time and peak memory with global batching. |
| X14 | P | Plan incremental reevaluation | Dependency versions, batches and invalidation | A changed readout reuses sufficient saved data. Changed dynamics invalidate dependent histories. |
| X15 | P | Branch or intervene on live state | Compatible parent checkpoint, future actions and receipt cursor | Two unmodified branches agree. One new future input diverges only at commit. Preserve ordinary restart checks. |

## Observations, experiments and inference

Observations are computations with denominators, sampling rules and censoring. Keep them separate from native state transitions.

[snapshots](../python/physicell/snapshot.py) · [lineage](../python/physicell/lineage.py) · [reporters](../python/physicell/microscopy.py) · [study resolution](../python/physicell/study.py) · [scoring](../python/physicell/study_scoring.py)

API · `WithdrawalObservation`, `RunResult`, `Snapshot`, `SnapshotMesh`, `SnapshotSubstrate`

| ID | Status | Operation | State or operands | Decisive check |
| --- | --- | --- | --- | --- |
| O01 | E | Expand a design | Parameter values, matched wells, volumes and seeds | Check the case count and identify which inputs differ from reference. |
| O02 | E | Schedule an intervention | Absolute model time, treatment offset and dose | Distinguish pre-exchange images, the commit receipt and first downstream frame. |
| O03 | E | Read selected columns and regions | Cell IDs, field coordinates and time | Do not substitute the nearest frame for a missing requested measurement. |
| O04 | S | Project a reporter or focal plane | Molecular channels, threshold, delay and visibility | Rescore one history twice. Optical calls can change without changing native events. |
| O05 | S | Construct a cohort | Birth window, generation, eligibility and censoring | Distinguish one sister missing, both missing, division, death and field exit. |
| O06 | S | Accumulate an event history | Time, owner, event type and competing outcomes | Repeated IDs after division do not merge two lifetimes. |
| O07 | S | Reconcile physical balances | Opening, incoming, retained, outgoing and discarded amounts | Removing one receipt from a synthetic copy must break the balance. |
| O08 | S | Normalize and compare | Reference, denominator, time and matched replicate | A missing or zero denominator cannot silently become an observed zero effect. |
| O09 | S | Quantify replicate variation | Numerical seeds, independent samples and parameter variants | Do not promote repeated seeds on one plate to new biological replicates. |
| O10 | C | Estimate a local sensitivity | Paired perturbation size, metric and fixed controls | Halve the perturbation and compare the estimated slope against sampling uncertainty. |
| O11 | P | Attribute variation globally | Joint parameter distribution and interaction terms | A pure interaction must be discoverable even when single-input effects vanish. |
| O12 | P | Test identifiability | Alternative parameter sets, observables and noise assumptions | Report distinct mechanisms consistent with the endpoint and the measurement separating them. |
| O13 | P | Select a discriminating next experiment | Candidate interventions and predicted differences under uncertainty | Rank a held-out intervention that separates two explanations. Keep selection distinct from fitting. |
