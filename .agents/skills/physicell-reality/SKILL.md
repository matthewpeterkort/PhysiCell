---
name: physicell-reality
description: Full-assay audit of a PhysiCell experiment from protocol through measured outcomes. Use only when the task explicitly requests this audit. Stay inside the AGENTS.md task contract.
---

# Trace and close simulation gaps end to end

Use this skill only when the current task explicitly asks for a full assay
audit, gap-closure of a named experiment, or `$physicell-reality`. Ordinary
bug fixes, feature work, and questions about a discrepancy stay on the
[task contract](../../../AGENTS.md). Do not load this skill for those.

This skill does not raise the task goal, allowed paths, or size cap. If
closing a gap needs work outside that contract, record the dependency and
stop. A follow-up asking why, what remains, or where things stand does not
widen the task.

When this skill does apply, start from the named experiment, intended
outcome, and the current task. Use
[mechanistic-modeling](../mechanistic-modeling/SKILL.md) for biological
controls and [design-engine-features](../design-engine-features/SKILL.md)
before engine changes and during review, and only when those skills match
the current task. Read the applicable repository instructions, primary
methods, supplementary data, previous audits and saved failures. Carry
forward work already verified against the current inputs.

## Set the completion condition

- For an audit or plan, check the evidence for the named assay and write
  the plan in the GitHub issue. Update that issue record when iterating.
- For “fix”, “build”, “close the gap” or equivalent requests, implement
  and verify the requested behavior that fits the current task. The plan
  is a working record in the issue. Continue through dependent changes,
  integration, reruns and regressions that stay inside the allowed paths
  and size cap. Report remaining dependencies instead of expanding scope.
- For a study reproduction request, list the requested findings, arms,
  readouts, times, cohorts, replicate structure and comparison criteria up
  front. Retain every one through the final comparison. A reduced run can
  diagnose a failure. Only the requested design can establish reproduction.
  Compare measurements when requested. Fitting requires separate explicit
  authorization. Never tune to a held-out outcome.

Write down what would fail each claim before changing anything. Preserve
the original denominator, controls, uncertainty and scale. Identify the
smallest discriminating experiment and the final integrated experiment.
If an input is unknown, proceed with a labeled sensitivity control wherever
possible and keep the dependent biological claim open.

## Account for every causal path

Maintain one coverage table in the working audit or plan. Start a row for
each requested finding, control, intervention, negative control and material
failure discovered. Give each row a stable identifier so later passes can
reopen it. Record these fields, linking out to detailed evidence as needed.

| ID | Experiment and expected distinction | Evidence and uncertainty | Input and units | State, transition and consumer | Observable and denominator | Decisive check and result | Status and remaining work |
| --- | --- | --- | --- | --- | --- | --- | --- |

Link prerequisites by ID. Keep a row open if any required prerequisite is
failed, untested or blocked. Split software behavior, biological attribution
and agreement with data into distinct claims when their evidence differs.
Changing a profile, observation rule or implementation invalidates affected
results until the new combination passes. Preserve the earlier evidence.

Trace forward from each manipulation to the actual reported outcome. Then
work backward from each readout to every causal dependency. At each branch
ask what else can create or erase the same signal. Include parallel routes,
inhibitors, feedback, competing fates, inherited state and shared resources.
Follow dependencies that remain inside the current task until each ends in
a verified existing capability, explicit external input, testable
approximation or identified gap. Record out-of-scope dependencies and stop
rather than implementing them. A missing consumer, unsupported combination
or unobserved transition is an open dependency. Tie each proposed addition
to a specific experimental distinction. Record why excluded factors cannot
change that distinction, or how their effect will be bounded. Avoid
cataloging unrelated biology.

For every relevant row inspect these boundaries. Mark inapplicable ones
with a reason. Revisit them when a new result changes the assumptions.

1. **Protocol and starting state.** Cell identity and genotype, prior culture,
   plating, attachment, joint distributions, phase and molecular consistency,
   geometry, density, media, time zero, exchanges, measured exposures,
   spatial supply, controls, replicates and observation windows.
2. **Physical and biological constraints.** Sources and sinks, amounts versus
   concentrations, volume and growth, finite pools and replenishment, flux
   limits, competition, transport, active versus total species, stoichiometry,
   inhibition, recovery, alternative pathways and limiting cases.
3. **Execution and state ownership.** Python and direct YAML, units, validation,
   inheritance and overrides, packed inputs, update order, event eligibility,
   actual state changes and downstream consumption. Check for hidden defaults,
   hardcoded outcomes, stale values, silent caps and duplicated decisions.
4. **Time and populations.** Timestep and mesh sensitivity, phase ordering,
   stochastic streams, mother and daughter histories, cell size, partition,
   lineage identity, environmental correlations, survival selection, death,
   removal, relocation and replay. Track later generations when state persists.
5. **Measurement and inference.** Raw data, reporter dynamics and direction,
   image sampling, classification, background, exclusions, censoring, missing
   frames, normalization, units of replication and uncertainty. Preserve native
   events alongside measured proxies. Check whether different underlying
   mechanisms are distinguishable in the available observations.
6. **Integrated usability.** Reproduce through normal entry points, including
   combinations and disabled cases. Check runtime, memory, output size and
   restart at the requested scale. Keep inputs editable and results replayable.

## Explain the discrepancy before changing the model

1. Reproduce the discrepancy with the smallest matched control and
   intervention. Find the first differing state or event. Check inputs, units,
   timing, conservation, and readout definitions before proposing biology.
2. Read primary research for a perturbation that can explain that event.
   Record what was changed, what responded, the direction and timing of the
   response, and the cells and conditions where it was observed. Mark
   correlations, competing explanations, and evidence transferred from a
   different cell line explicitly.
3. Write the causal chain from intervention to physical state or reaction to
   engine transition to measured outcome. Name the configurable quantity, its
   units, and an intermediate readout that would falsify the explanation.
   An endpoint discrepancy alone does not justify adding a delay, score, or
   threshold. Keep unknown kinetics visible and use independently supported
   values or explicitly labeled synthetic test values.
4. Decide whether the first failure comes from a missing input, an existing
   mechanism wired incorrectly, an engine defect, or a missing mechanism.
   Use existing configurable mechanisms where they express the causal chain.
   For an authorized correction, use `$pstack:correct` when available.
   Enforce a general invariant when the biology supports it. For a
   profile-specific failure, write a behavior test that fails on the old
   wiring. Exercise the causal intervention and a matched control, observe
   the intermediate state and transition, and check
   reversal or a disabled mechanism when the evidence predicts it. Run the
   smallest native case first and reuse the existing executable for input edits.

## Iterate until the in-scope outcome is verified

For implementation work, repeat this loop over open rows that stay inside
the current task.

1. Preserve the failing inputs and baseline. Locate the earliest divergence
   on each affected path. Inspect code, actual resolved settings, intermediate
   values and downstream consumers. Cite repository locations and primary
   sources. If the cause is uncertain, look for a published perturbation that
   distinguishes the remaining explanations. An unknown rate alone does not
   establish a missing mechanism.
2. Make the smallest reusable correction that spans the in-scope path,
   including configuration, validation, execution, observations and tests.
   Use the same executable for input-only interventions. Budget ordinary
   reactions, growth and competing uses together. Preserve disabled and
   legacy behavior.
3. Reproduce the original failure and rerun the matched intervention. Check
   an independent numerical limit, a disabled or reversal control and the
   intermediate causal signal. Then rerun the affected combinations, untreated
   controls, later lifetimes and the original integrated scenario when those
   checks stay inside the task. Preserve seed, history and unrelated inputs.
   Identify changes in eligibility and denominators explicitly. Compare each
   outcome at its own time and scale.
4. If an endpoint improves while an intermediate, control, later generation
   or another requested outcome fails, reopen the affected rows and trace
   the new first divergence. A passing component test establishes only that
   component. For example, restored S exit alongside premature daughter
   entry leaves multigeneration cycling open. Investigate contradictory and
   negative results. Do not discard a failed arm or weaken its criterion.
5. After each pass, check the original claims and newly found in-scope
   dependencies again in both directions. Continue authorized, informative
   steps that stay inside the task contract. If progress stalls, change the
   diagnostic, check alternatives or obtain missing published evidence.
   Stop repeating indistinguishable trials. A genuine blocker must name the
   dependency, attempts made, exact missing measurement or capability, and
   which result would resolve it. If the next step would leave the allowed
   paths, goal, or size cap, stop and report it.

## Write the implementation plan

When the user provides a study or asks for a plan, write the plan in the
GitHub issue. Do not commit a Markdown plan under `docs/` or elsewhere in
the repository unless the current task explicitly asks to change a tracked
document. Include the study sources and assumptions, a traceable table from
each critical experimental control to current code and output, and the gaps
with their impact on interpretation. Include supported cases as well as
missing ones.

For each proposed change, describe the smallest reusable mechanism or input,
units, state owner and transitions, shared-resource accounting, consumers,
outputs, disabled behavior, lifecycle and restart implications where relevant.
Name likely files or seams based on inspected code. Mark design choices and
unknown rates explicitly. Sequence dependencies into independently verifiable
steps that each fit a later task contract, and define acceptance checks for
paired interventions, disabled controls, resource balance, and Python and
YAML inputs where applicable. Give a labeled synthetic example when an
unknown value is needed to exercise a mechanism. Separate implementation
correctness from biological validation. State remaining uncertainties and
measurements that could distinguish competing explanations.

## Prove completion

Run a final omission check from a fresh reading of the request, protocol,
data columns and actual outputs. Independently enumerate what was varied,
what was held fixed and what was counted. Compare that inventory with the
table. Look for an omitted arm, a changed denominator, a hidden
co-intervention, a late failure and a different cause consistent with the
same endpoint. For each credible counterexample that stays inside the
current task, add the missing row, perform the relevant check and repeat
the review. Record counterexamples that need a new task. Finish when a full
in-scope pass finds no uncovered in-scope dependencies and all required
in-scope work has an evidenced disposition.

Reconcile the coverage table against the original request, paper and latest
results. Distinguish verified, failed, untested, blocked and inapplicable
claims. For each verified claim link the exact run, test or source, its
conditions and the observed result. Preserve rerun inputs, revision, seeds,
commands and relevant output paths. Identify approximations and the
experiments they cannot represent. A synthetic test can verify software
behavior while biological validity remains unresolved.

An audit is complete when every relevant path has a disposition and every
gap has an owner, dependency, concrete intervention and acceptance check.
Implementation is complete only when every required in-scope path works
through the requested endpoint and the integrated checks pass. Reproduction
is complete only when the requested comparisons meet the declared criteria.
Report partial, blocked, or out-of-scope outcomes explicitly. Never
substitute a list of recommendations, a new configuration knob, a queued
run, a single favorable curve or a passing unit test for that evidence.
