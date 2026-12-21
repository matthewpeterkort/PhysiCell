# Replication, checkpoints, and cell fate implementation plan

For predictive work follow the [drug-response implementation plan](well-drug-response-plan.md).
The existing stress-dependent hazard below is a reduced numerical model.
It has no established mapping to AU565 apoptotic commitment. Use it only
within the evidence limits of a study that explicitly supports it or as a
numerical fixture.

Build a configurable per-cell mechanism that uses actual nucleotide supply
and analog incorporation to advance DNA synthesis and determine whether a
cell can progress, recover, or die. The [chemistry-to-replication handoff](chemistry-replication-handoff.md)
defines the pool interface, update order, and material accounting. The
[OHSU assay](au565-gemcitabine.md) is the first reference configuration. Keep
compound names, cell-line names, and biological coefficients in model inputs.

## 1. Define the reference equations and inputs

- Write an independent single-cell calculation with prescribed supply and
  synthetic coefficients. Establish the units and equations for the
  replication target, its remaining capacity, normal and alternative
  incorporation, stress accumulation and recovery, and checkpoint
  eligibility. Document which measured quantities could constrain each
  coefficient. Use the reference to choose the integration step before
  stabilizing the input contract.
- Define typed Python and YAML settings per cell type. Resolve the active
  replication phase and the gated transition, normal and competing pools,
  stoichiometry, initial state, and enabled recovery and death couplings.
  Validate units and references at setup. Supply initial progress
  independently of elapsed phase time where a measured starting state is
  available. Reject initial progress incompatible with the configured phase.
- For the first reference configuration, exercise nucleotide depletion and
  alternative incorporation independently, then together. A second model
  should change the pools or couplings through configuration. Use measured
  coefficients in assay configurations when available and record assumptions
  and uncertainty for the rest.

## 2. Implement replication progress and material accounting

- Add an optional replication state owner alongside existing phenotype state.
  Store per-cell progress, tracked DNA-bound amounts in fmol, and persistent
  stress with the units specified by the model. Allocate enabled state at
  setup and expose committed state through a narrow view.
- Run the cell-local update after chemistry and before phenotype. Cap
  requested synthesis by remaining replication capacity and use the shared
  bounded pool operation. Advance progress and credit bound material from
  realized incorporation. Check that zero supply cannot advance
  supply-dependent synthesis, and that a partly met demand cannot overshoot
  completion. Account separately for explicitly tracked byproducts and losses.
- Compare native updates with the reference over fresh supply, limited supply,
  competition and recovery after withdrawal of external drug. Match the
  pool debit to the actual amount incorporated. Exercise both
  membrane-backed and internal-only pools.
  [Timestep](../src/simulation/population/timestep.cpp)

## 3. Couple the checkpoint to the existing lifecycle

- Implement a progression gate on the selected live-cycle transition.
  Check eligibility before evaluating either a fixed-duration or stochastic
  link. Keep the existing transition law after the gate opens. With the
  existing elapsed-time convention, a fixed-duration link can become due
  during arrest and fire at the first eligible phenotype update. A
  stochastic link resumes sampling when eligible without replaying blocked
  updates. Preserve observed elapsed phase time during arrest. Verify both
  link types and check that death transitions are unaffected by the gate.
- Publish a stress-dependent fate input through the existing death
  evaluation. Define its composition with baseline death rates and any
  configured rules so the same effect is counted once. Prototype
  end-of-interval sampling against an integrated stress-dependent hazard
  on a short pulse that starts and ends between phenotype updates. Compare
  cumulative hazard and event timing against the reference across both
  step sizes. For a synthetic 10 min phenotype interval with an extra
  hazard of 0.2 per min from minute 2 to minute 5, endpoint sampling gives
  zero and the integrated extra hazard is 0.6. Use interval integration
  for a coupling intended to retain such pulses. Allocate a persistent
  accumulator only if its value must survive across updates.
  Keep death available to cells whose progression is blocked. The lifecycle
  owner commits the transition and emits the event.
- Test arrest, recovery, continued arrest, death while arrested, and S-phase
  entry near a phenotype boundary. Check the timing of the first eligible
  replication update after entry. Refine diffusion and phenotype clocks
  independently and compare the measured event times.
  [Lifecycle evaluation](../src/simulation/cell/phenotype_and_interactions.h) ·
  [Phenotype transitions](../src/simulation/population/phenotype/phenotype.h)

## 4. Persist and observe the state

- Implement initialization, division, relocation, and removal through the
  existing lifecycle owners. Separate partition of conserved DNA-bound
  amounts from resetting daughter replication progress. Preserve inventories
  through death, type changes, and removal with the accounting specified in
  the handoff. Test slot reuse and checkpoint compatibility and replay.
- Capture progress, stress, bound amounts, and optional realized fluxes with
  units. Emit phase and death-onset observations at the committed transition.
  Keep the mapping to reporter bins and the microscope sampling in the
  [flat-well assay plan](flat-well-assay-plan.md).
- Run native component checks, equivalent Python and YAML configurations, and
  a coupled exposure and washout on CUDA and SYCL. Verify that optional state
  and work are skipped when the mechanism is disabled. Record per-cell
  memory, runtime, and timestep sensitivity at assay scale.

## Integration acceptance

The numerical work is complete when both configured mechanisms reproduce
their independent reference trajectories, conserve the declared inventories
across the interface, and preserve event timing across restart. Set observable
error tolerances from the reference and step-size study. Report the reference,
step sizes, precision, and backend with the results.

For the biological comparison, choose the observables, acceptance criteria,
and held-out protocol before looking at its outcome. Record each parameter's
source and uncertainty and which observations were used to choose it.
Separate measurements of drug exposure and chemistry from measurements of
cycle timing and fate where possible. Compare against the published
population model and include at least one comparison with a proposed causal
coupling disabled to see what it contributes. Record pending measurements
explicitly when the published experiments cannot distinguish alternative
mechanisms.

Record whether the available measurements determine each new parameter
individually or only in combination with others. Use a small sensitivity
calculation on the reference equations to identify competing explanations
that the readouts cannot distinguish. Preserve that uncertainty when scoring
the held-out protocol.

### Distinguish S-phase synthesis from a delay after synthesis

Use the OHSU reporter to validate observed G1 and combined S/G2 occupancy
and tracked phase durations. An S-phase slowdown and a longer G2 dwell can
both increase S/G2 occupancy. Add a separate comparison with an assay
that measures DNA synthesis during a known observation window, such as a
pulse EdU readout paired with DNA content. The observation model should
aggregate simulated incorporation over the same window and use the
measured scale or normalization. Treat the observed label as a separate
quantity from the simulator's internal progress or stress state.
[Synthesis readout](https://pmc.ncbi.nlm.nih.gov/articles/PMC2268151/) ·
[Example of DNA content and EdU used together](https://www.nature.com/articles/s41556-022-00965-1)

First test a per-cell model with nucleotide supply, normal and alternative
incorporation, progress, and stress. During and after washout, compare
its predicted synthesis and time to return to cycling alongside the
reported phase and fate data. Add explicit stalled and restarting forks
or finer replication substates if the per-cell model misses a measured
trajectory that those states can explain and the data distinguish them.
Use an independently measured active metabolite or nucleotide time course
to check whether a mismatch starts in chemistry or replication. Matched
AU565 measurements for this comparison remain unverified.
