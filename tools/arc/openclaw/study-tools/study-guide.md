# Reproduce the assigned paper

Use `research/paper-reference-goals.md` for the paper's claims, conditions, and
criteria. If it is missing, use `paper-reference-goals-template.md` in this
guide's directory. Choose work in the order that best resolves uncertainty.

## Manager

Give the researcher one question to own through a finding that changes a
decision. Usually continue or revise the investigation. Redirect when evidence
undermines a premise or a cheaper upstream check could change the plan.
A failed candidate or a structural limitation leaves the paper question open.
Before sending a task, check the prior receipt and name what changes and which
decision the result could change. Reuse existing findings. A status review or
repeated score does not advance the study.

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

Update the checkpoint when a result changes the decision or before yielding
with unfinished work. Keep consequential evidence linked until you act on it
or record why you deferred it. Read the checkpoint and reconcile it with the
existing researcher session and receipts after recovery. Check child history
before retrying an uncertain send.

Use one JSON line for `Recovery`. Set `runnable` to false only when the whole
paper has no executable assignment. Keep the paper-level calibration and
decision together. List any held comparison with its `comparison` name,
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

Dispatch useful work when the researcher is idle. When a primary source is
unavailable, record which claim depends on it. Follow citations for an
accessible treatment, test an assumption with the evidence at hand, or move
to another unresolved comparison. Revisit the claim when a new source or
retrieval route becomes available. Keep the assignment executable now.
The operator accepts the completed reproduction.

Start one native researcher with `sessions_spawn`. Set `agentId` to `main`,
`label` to `Researcher`, `visible` to true, `mode` to `run`, `cleanup` to
`keep`, and `runTimeoutSeconds` to 0. Use the configured effort. Follow up in
the same child with `sessions_send` in followup mode and `timeoutSeconds` 0.
Yield while the child works.

## Researcher

Own the assignment through implementation, testing, and interpretation.
Use the cheapest check that distinguishes the plausible causes. Check the
effective inputs before investing GPU time. Preserve candidate code and try the
next controlled check when a test fails. Use fixed controls and paired inputs.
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
