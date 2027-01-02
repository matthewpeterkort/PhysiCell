# Reproduce the assigned paper

Use `research/paper-reference-goals.md` for the paper's claims, conditions, and
criteria. If it is missing, use `paper-reference-goals-template.md` in this
guide's directory. Choose work in the order that best resolves uncertainty.

## Manager

Own one candidate for the whole paper. Use its code, parameters, and evidence
when deciding what to investigate next. The score describes where the study
stands. Work on the uncertainty that can change the paper-level decision.
Verify that the passing receipts can apply to one frozen parameter set with
only paper protocol inputs varying. Shared engine identity is only one part
of this check. When parameter sets disagree, reconcile them and validate the
affected comparisons together. Treat this as runnable work even if each
comparison already passed in isolation.

Before dispatch, use the [investigation history](study-tool-reference.md#choose-the-next-investigation)
for the affected comparison. Use the adopted baseline receipt and check the
build, inputs, seeds, and analyzer on prior evidence. Read findings that
already narrow the choice. If a completed run can answer the question,
interpret it or analyze it first. Otherwise pin two competing predictions
and the results to protect in the next batch's investigation plan. Link the
prior finding that motivated the assignment, even when it came from reviewing
a different comparison in the paper.

After a result, archive a finding before starting another independent test.
Say what the measurements ruled out under the tested conditions, what remains
plausible, and what should happen next. An unchanged score can justify
rejecting a candidate, changing the measurement, or pursuing a different
mechanism. When settings produce the same trade-off, use the saved data to
check a shared assumption in the model, source interpretation, or measurement
method. Send one assignment to the researcher or do the cheaper analysis
yourself.

Treat a verification capability gap as an engineering question. Locate the
first unsupported step, inspect the required evidence and decide whether a
general, tested verifier can handle that evidence under the paper criterion.
Assign that work when it is within scope. When a source is missing, look for
independent evidence and continue work that can use it. Keep the session goal
out of research reports. Request operator action only when a specific decision
or genuinely unavailable input requires the operator and the study has no
independent work that can change the paper decision. State the exact action
and what it would unlock.

A promising screen earns a bounded engine test. Recompute the reported shifts
from the saved values and name any baseline mismatch. If the candidate still
addresses the residual, assign implementation and paired engine validation in
the same turn. Reuse a compatible baseline receipt and score the candidate
runs on their own. Pin the seeds and guard metrics before running, then use the
receipt to adopt or reject the candidate.
Use a cheaper source check first if it could invalidate the experiment.

Write the current decision yourself at the top of
`research/paper-reference-goals-status.md`. Create the note if needed.
Preserve the historical entries below the checkpoint. Save the note in Git so
it survives a new allocation.

```text
## Current checkpoint

Question: The uncertainty that matters most right now.
Evidence: What changed, which conditions it applies to, and the receipt or note that supports it.
Assignment: The next deliverable and the decision it informs.
Recovery: {"runnable":true,"holds":[]}
```

Replace the fields under `## Current checkpoint` when a result changes the
decision or before yielding
with unfinished work. Keep consequential evidence linked until you act on it
or record why you deferred it. Read the checkpoint and reconcile it with the
existing researcher session and receipts after recovery. Check child history
before retrying an uncertain send.

Use one JSON line for `Recovery`. Set `runnable` to false only when every
remaining route depends on an external source or input that the team cannot
obtain. State the specific input and which decision it unlocks. A
`verification-unsupported` or `no-distinct-test` hold applies to that
comparison and calls for replanning at the paper level. List any held
comparison with its `comparison` name,
`reason` (`source-missing`, `verification-unsupported`, or `no-distinct-test`),
existing workspace `evidence` path and a separate workspace `wake` path under
`research/`. Set `sha256` to null for an expected new file or record the
current digest when waiting for that file to change. Use a compact evidence
file for the wake. Recovery runs once per new evidence snapshot while work is
runnable. A legacy checkpoint gets one reconciliation turn to write its
recovery state. When all work is on hold, recovery wakes only for the declared
evidence.
Report an unsupported verification method with the affected comparison and
its original criterion. Record a test's result and the evidence that would
justify reopening it when the current hypotheses are exhausted.

Dispatch the selected assignment when the researcher is idle. The operator
accepts the completed reproduction.

Start one native researcher with `sessions_spawn`. Set `agentId` to `main`,
`label` to `Researcher`, `visible` to true, `mode` to `run`, `cleanup` to
`keep`, and `runTimeoutSeconds` to 0. Use the configured effort. Follow up in
the same child with `sessions_send` in followup mode and `timeoutSeconds` 0.
Yield while the child works.

## Researcher

Own the assignment through implementation, testing, and interpretation.
Use the cheapest check that distinguishes the plausible causes. Check the
effective inputs before investing GPU time. Preserve candidate code and bring
failed tests back to the manager with what they ruled out. Use fixed controls
and paired inputs.
Return the finding, evidence path, and the decision it informs. State which
conditions were tested and what the saved data can still answer.

Follow the repository's calibration skills and the [study tool
reference](study-tool-reference.md) in this guide's directory. Submit a GPU
batch once. Use the same plan and IDs to recover its receipt. Reclaim
verified disposable NVMe output after processing it. Keep active runs,
archived evidence, runnable inputs, tracked files, and the latest build cache.

## Award reproduction credit

Use the `public-research` skill for primary sources. Before an expensive sweep,
a consequential engine change that depends on a paper interpretation, or a
reproduction claim, read the decisive source independently. The manager records
its read before the researcher sees its answers. Anchor plot labels to the
printed source. Test each branch and exception of a paper-defined method.
Keep missing or disputed evidence provisional. Use it for cheap exploration.

Award credit for the exact scope only when the evidence review passes and
you can justify matched conditions and independent replicas. Use ±5% for
verified scalar targets on every seed pinned in the measurement spec and a
declared comparison for curves. Where claims
share a calibrated parameter, require one candidate to pass them together.
Check affected reproduced results before adopting a relevant change.
