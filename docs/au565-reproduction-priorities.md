# AU565 gemcitabine: implementation priorities

This plan concerns the AU565 gemcitabine experiment in [Gross et al. (2023)](https://www.nature.com/articles/s41467-023-39122-z). Its purpose is to locate the first mismatch before introducing further biological mechanisms or fitting drug kinetics. Preserve the raw measurements, existing work, and fixed seeds. A numerical test demonstrates simulator behavior, not biological validity.

## 1. Establish a reproducible baseline

- Pin the paper's population and lineage sources, their versions and checksums, and the existing executable and resolved experiment inputs. Keep experimental observations separate from predictions. Record missing frames and the uncertainty in matching the lineage release to Figure 3.
- Reproduce the saved vehicle and 5 and 10 nM comparisons using the same geometry, replicate mapping, refresh schedule and observation times. Plot cell count and measured phase fraction by replicate, with native phase separately. Record earliest divergence and sampling uncertainty.
- AU565 comparisons require version 2 case receipts that checksum the generated observation tables. Older case receipts do not cover lineage and event tables; rerun those cases to create receipts that can verify these inputs.
- Acceptance: another researcher can regenerate the reference tables and comparisons, or the specific missing source or executable is recorded as a blocker. Do not treat simulated seeds as biological replicates.

## 2. Reconstruct the starting population

- Inventory existing founder inputs in `python/physicell/founders.py` and the flat-well study configuration. Expose phase, elapsed time, DNA replication progress and relevant inherited pools as joint, unit-labeled inputs; preserve correlations and explicit overrides. Label reconstructed values as assumptions, with provenance and uncertainty.
- Compare fixed-seed mixed-phase, all-G1 and plausible alternative age distributions at identical positions and density. Trace time to first division and first phase exit by founder state. Check that partitioned amounts are conserved, including across division and restart.
- Acceptance: the inputs can be changed without rebuilding, initialization preserves the requested joint state, and the initial fields and first-division distributions are reported. Agreement with the early vehicle curve alone does not establish that the reconstruction is correct. If measurements cannot distinguish plausible starting states, retain the alternatives.

## 3. Reconcile the measurement and event ledger

- Trace the paper's nuclear and surrounding-ring reporter procedure through the original images where available. Recover masks, thresholds and track exclusions if possible; otherwise label the missing components and vary documented plausible thresholds. Keep reporter delay, detection, segmentation and censoring separate from cell-cycle behavior.
- Compare simulated reporter classification with native phase on the same cells and times. Build a field-level ledger with stable IDs and generations: starting count, divisions, deaths, entries, exits and changes in detectability. Reconcile counts at each sampled frame and check sham exchange and known loss controls.
- Acceptance: the ledger balances and identifies the earliest discrepancy and responsible event or measurement. Report sensitivity to classification assumptions. Missing original classifier or track data remains a stated blocker to exact reconstruction, not a reason to alter observations.

## 4. Diagnose untreated kinetics

- With the starting and observation alternatives fixed, compare first and subsequent divisions, G1 and S/G2 durations, sister relationships and right-censored tracks. Check both the 12-hour and late vehicle results across biological replicates; retain replicate differences.
- Use matched interventions to test the first implicated transition or inherited state. Change one physical input at a time and inspect its intermediate output. Perform a timestep sensitivity check where event timing could affect the conclusion. Do not fit rates without a separate explicit request.
- Acceptance: provide an event-level explanation supported by a distinguishing control, or list competing explanations and the observation needed to separate them. Avoid treating a synthetic or fitted vehicle as proof of the mechanism.

## 5. Diagnose drug response after the vehicle baseline

- Hold the untreated setup fixed and compare vehicle, 5 nM and 10 nM. Trace extracellular free drug through uptake, intracellular parent, activation, competing dCTP, DNA incorporation, replication stalls, checkpoint response and death. Include refresh and washout and check drug and nucleotide balances.
- Run matched uptake-blocked, activation-blocked and execution-disabled controls. Entry and activation blocks may both remove active drug; intracellular parent distinguishes them. Use pulse and washout to distinguish persistent intracellular material from continuing extracellular exposure.
- Document AU565-specific values as measured, transferred, synthetic or unknown, with units and sources. Paired intracellular active drug and dCTP, extracellular drug, and incorporation or fork measurements would distinguish otherwise similar explanations. Do not interpret a matching endpoint as identification of a molecular route.
- Acceptance: each claimed effect reaches a downstream observable and has a relevant disabled control; unresolved biological parameters and observations remain explicit.

## Implementation and verification contract

First demonstrate the necessary distinction with existing inputs and outputs. If a feature is missing, trace direct YAML and Python inputs through validation, state ownership, update and output; give persistent state a named owner and define division, removal and checkpoint behavior. Keep biological rates, initial conditions, observation assumptions and schedules in editable configuration with units. Test two distinct settings, invalid input and the disabled case through both input paths using the same executable. For interacting mechanisms check conservation and shared budgets. Use the smallest production integration case, then the original assay scale where spatial sampling or population behavior matters. Follow the [repository guidance on skills](../AGENTS.md#working-on-physicell) before native changes and again during diff review.

## Deliverables

A reproducible comparison command and inputs, per-replicate plots and event ledger, a table of assumptions and missing measurements, and a pass/fail/blocked record for each stage. Keep the existing detailed investigation as supporting context; update its claims only when backed by newly checked results.
