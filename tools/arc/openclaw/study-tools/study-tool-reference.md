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

After the experiment is archived, propose a `finding` Activity with that work
ID in `requires`.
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

## Propose an experiment

Return proposals to the manager through the Temporal turn contract. Use a
`simulation` work item with one `configs` entry, `id`, `batch`, `benchmark`,
`output_gib`, the candidate engine identity, and exact scientific input
digests. Keep `batch` as the unique name for the archived receipt. Use the
`verified_cuda.engine_source` and `experiment_inputs` helpers inside the
workspace to inspect these identities. Set `check_engine` to require a
checked candidate build. Use one work item per replica.

Use an `analysis` work item with the simulation work IDs in `requires` and
a versioned Python `analyzer` and `analyzer_sha256`. The analyzer receives an
output directory and run label and writes a JSON result. For numerical scoring
include `target` with `value`, `unit`, `source`, `locator`, and source
`sha256`. A corrected analyzer can use the same archived simulation receipts.
An explicitly approved `release` work item can reclaim snapshots after the
analysis is archived and future work no longer needs those outputs.

Use `decision_evidence.py --check-spec PATH` to check a measurement spec
before proposing a simulation. A computation-only comparison needs its own
verifier. Use the archived run receipt to inspect the seed, configured
conditions, binary and input identities, and any prior retained output.
Keep reusable inputs and findings in Git before the allocation drains.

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

Propose a `review` Activity with the archived analysis work ID in `requires`.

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

## Adopt a candidate and verify the full paper

Propose `promote` with a rationale, the current adopted candidate ID as
`expected_parent` (null for the first adoption), and the reviewed work IDs
in `requires`. Include every protected comparison from the current
candidate. Temporal checks the archived verdicts against one binary,
selected config and set of scientific inputs before advancing the candidate
pointer.

For a canonical simulation, include a `final` payload with the adopted
candidate ID and digest-pinned `inventory` and `coverage_review` files.
The inventory lists all required claims by scope, their measurement specs,
analyzer files, passing method fixtures and any scalar targets. The coverage
review independently enumerates the required scopes against the same
article hash and cites the exact inventory digest. The worker verifies the prepared binary and scientific inputs
against the adopted candidate and pins the contract before launch.

Analyze and review each required scope using that run's outputs. A frozen
analyzer without a scalar target must produce a passing verdict in its JSON
output. Propose `accept` with the canonical run ID and the run and review
work IDs as prerequisites. Temporal checks the archived receipt and frozen
contract again and records the acceptance report in the Git evidence ledger.
