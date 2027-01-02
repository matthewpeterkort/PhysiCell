# Study tool reference

## Choose the next investigation

Query the experiment ledger using the benchmark ID from the experiment
receipt and the archived observation for the adopted baseline. A study
may use a different label on its progress scorecard.

```bash
/usr/bin/python3.12 -I /sandbox/.openclaw/research/decision_evidence.py \
  --history figure6-run-duration-distributions --baseline "$ADOPTED_BASELINE"
```

Read the prior predictions, findings, and next decisions before commissioning
another test. The adopted baseline is always included. Each observation lists
its run and analysis receipts, revision, engine and binary identity, input
hashes, seed and analyzer when recorded. A declared baseline is the manager's
reference for the comparison. Check the identities and controls before
combining results. An earlier observation with no plan is still visible and
can be interpreted retrospectively. A result that lacks a finding has
`needs_finding` set.

Add `investigation` to a new hypothesis-testing batch plan. The batch pins it
before starting; retries keep the same plan. After a prior result informs the
assignment, include its archived `prior_finding` ID. It can come from another
comparison in the same study.

```json
{
  "question": "Does observation-window censoring explain the long-duration deficit?",
  "baseline": "<archived Figure 6 observation ID>",
  "predictions": {
    "censoring": "A longer window reduces the long-duration residual across paired seeds.",
    "model-response": "A longer window leaves the long-duration residual substantially unchanged."
  },
  "decision": "Use paired seed residuals to decide whether to revise the measurement window.",
  "protect": ["table3-run-duration-means"]
}
```

After the batch, run `decision_evidence.py --record-finding finding.json`.
Pin the archived `observation`, the observed `evidence` (`path` and
`sha256`), and a `finding` that states the result and its scope. Use
`outcome` of `supports`, `inconclusive`, or `incompatible`. Supply the
matching named `hypothesis` for `supports` and null otherwise. Use
`retrospective` for a completed result with no pinned prediction. Use
`incompatible` for an incomplete batch: record what failed and the repair
needed before retrying. Set `next_decision`
to an object with `action` (`reuse`, `reanalyze`, `new-test`, `revise-model`,
`verify`, `find-source`, or `retry`), `reason` and `reopen_when`. For example, a
longer window can confirm censoring while worsening a protected point. Record
that trade-off, retain the baseline, and name the evidence that would justify
testing the window again. The finding preserves that decision in the ledger;
the scoped reproduction review still decides which targets pass.

## Submit and recover an experiment

Use `decision_evidence.py --check-spec PATH` to check a measurement spec
before planning a batch. A spec may explicitly declare `"evidence_kind":
"simulation"` (the default) or `"evidence_kind": "computation"`. A
standalone equation evaluation stays provisional until there is a verifier
for that evidence kind. A simulation batch cannot satisfy its review.

```bash
/opt/physicell-venv/bin/python /sandbox/.openclaw/research/research-batch.py "$(cat experiment.json)"
```

Required fields are `id`, `batch`, `benchmark`, `output_gib`, and one to
eight `configs` (YAML paths). Set `check_engine` for a candidate engine build.
The batch checks the first build with GoogleTest and requires the same binary
for the remaining configurations.
For background execution, set the OpenClaw exec timeout to cover the batch.
Yield for the result. Read the simulation log in the run record after a failure.
Use `analyzer` for a Python script that accepts the output directory and run ID
as arguments and emits JSON. Set `release_snapshots` to true when the analyzer
captures all needed evidence and no follow-up needs the trajectories. The command
archives the reductions before releasing those snapshots. To rerun only analysis, replace `configs` with
`records` containing the previous run receipt paths. Use a new batch name.
The command archives verified run and analysis receipts in
`refs/reproduction/evidence`. Candidate engine source is archived before the
build. After a restart, use `git ls-tree --name-only refs/reproduction/evidence`
to locate earlier experiment receipts. Put final notes and reusable inputs in Git before the backup window.

Use each attempt's run receipt to check which conditions produced its data.
`configured_conditions` records the selected model's seed, domain, timing,
substrates, field options, full-data settings, and schedule counts when present.
`experiment_inputs` identifies the selected YAML record and hashes its input
files. `config_copy` locates the full captured YAML beside the run receipt.
Read the full YAML for schedule values or factors outside the summary. On older
runs, use the recorded config and input hashes. Treat missing context as unknown.
Check which outputs remain before proposing a rescore. Rescoring changes the
measurement on a saved run. Rescore only when a corrected source or measurement
could change a decision. Changing a simulation input requires a fresh run to
measure its effect on the simulated trajectories. If the runner reports
`already-run`, use the receipt at `reused_result` and its archived measurements.
Use `fresh_reason` only when a named decision requires the released raw data.

For numerical scoring, add `target` with `value`, `unit`, `source`
(a compact cited file under `research/` or `workspace/`),
`locator`, and the source file's `sha256`. Emit `value` and `unit` from
the analyzer for each replica. The batch checks every replica against ±5%
and archives the source used for comparison. Omit the target for exploratory
runs with no scalar comparison. All batch observations start provisional.

## Review reproduction evidence

Pin the resulting spec in the batch plan with `measurement_spec` containing
`path` and `sha256`. Use a `workspace/` or `research/` path. For example:

```json
{
  "scope": "Figure 6 serine curve order",
  "locator": "PDF p. 4, upper panel and caption",
  "required_seeds": [7, 42, 123],
  "cases": [
    {"name":"middle-trace", "locator":"Printed b beside the middle trace", "expected":"down-gradient"}
  ],
  "second_read": [
    {"name":"middle-trace", "locator":"Upper panel b; caption maps b to down-gradient", "expected":"down-gradient"}
  ]
}
```

The manager reviews a scoped result through the existing evidence ledger:

```bash
/usr/bin/python3.12 -I /sandbox/.openclaw/research/decision_evidence.py --review review.json
```

Set `evidence_entry` to the batch's archived entry and `scope` to the exact
paper claim. Record `matched_conditions` for that scope. The review reads
the required seed IDs from the pinned measurement spec and checks the actual
run receipts. Missing seed IDs or a missing roster leave the result
provisional. Add these citations with `path`, `locator`, and `sha256`:

- `source_checked` passes when both reads in the pinned spec agree across
  the named source cases. Missing and conflicting cases are listed in
  `source_disagreements`.
- `method_tested` also supplies `analyzer_sha256` from the batch. Its JSON
  artifact records the test `command` and named `cases` with `expected` and
  `actual` outputs. The review checks every required case against the
  expected output in the pinned spec. Missing or conflicting cases stay
  provisional. Keep extra tests for the analyzer’s own edge cases.
- For curves or other results without scalar scoring, `criterion_checked`
  cites the measured comparison against the predeclared criterion and adds
  a boolean `passed`. Scalar reviews use the archived ±5% comparison.

The review earns `reproduced` when the checks pass for the named scope.
A batch without a pinned spec is provisional. Use retained inputs for a
new analysis-only batch when possible. Missing checks stay `provisional`
and appear in `missing`.
