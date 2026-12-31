# Run one experiment through to a decision

The controller keeps the queue, run receipts and scores across turns and compaction. Read `research/current-work.json` for the active question, criterion and evidence. Check the paper and the repository’s calibration rules. Complete a useful step now. Use one read-only subagent for independent work when helpful.

Write `research/handoff.json` atomically, under 16 KiB. Keep the assigned ID. Use `version` 2, an `update` for the active assignment and up to eight new `proposals`. A planning turn can omit the update. Submit only new work.

```json
{"version":2,"proposals":[{"benchmark":"curve","decision":"Does the mismatch survive a smaller time step?","criterion":"Measure the error at the same point with fixed seeds.","next_action":"Prepare matching inputs."}]}
```

The controller generates proposal IDs. To link two new proposals, give the producer a short stable `id` and put that exact ID in the dependent’s `requires` list. Use registered IDs, including dependencies shown in the brief. A reversed engine change cannot satisfy a prerequisite. Correct a bad link by resubmitting the same ID, question and criterion with the right prerequisites. For a cycle, explain an independent route in `independent_because` and remove only the circular links.

## Run and measure

```json
{"version":2,"update":{"id":"assigned-id","status":"run","configs":["research/model.yaml#control","research/model.yaml#trial"],"analyzer":"research/measure.py","output_gib":3,"next_action":"Compare both estimates with the registered point."}}
```

Prepare one to eight YAML paths and estimate total output. An optional `baseline_config` adds a comparison input without running it. The controller assigns a batch name unless you supply one. Give a changed request a fresh name. Yield after submitting. The controller runs CUDA and returns the receipt to this chat. Read the actual `output_dir` and `analysis.path`. Check status and inputs before using a result.

An optional analyzer takes the output directory and run ID, reads the data and prints one compact JSON object or array. Send diagnostics to stderr. To retry an analysis on retained snapshots, replace `configs` with `records` such as `["research/RUN_ID/result.json"]`, name the analyzer and omit `output_gib`. Prefer existing reductions. Use `fresh_reason` for necessary repeats and `invariance_reason` for an intentional negative control.

If `before_run` appears, first check existing results. A baseline needs a point from `scoring_gap.unmeasured` in `update.point` and a file supporting the conditions and units in `update.artifacts`. Score the result or identify the missing evidence.

## Decide from evidence

- `decide` requires `verdict`, `action_taken` and `artifacts`. A hypothesis ruled out by evidence is a decision. Propose the next distinct test separately. The operator decides whether to accept the reproduction.
- If the brief offers `measurement`, a saved analysis can settle a model question while the paper comparison remains open. Submit `decide` with `"outcome":"provisional"`, a specific `limitation`, a verdict, the action taken and cited analysis. Keep the benchmark unchanged. Carry any `provisional_inputs` limitations into follow-up work.
- `continue` needs new `artifacts` and a changed `next_action`. Finish the current question before switching.
- `defer` requires a specific `reason` and `dependency`. Set `dependency_kind` to `experiment` for a registered producer or `file` for a missing research basename. Cite findings in `artifacts`. Pursue an independent route while waiting.
- `wait` requires a running job and a unique `wake_file` published on success or failure. For a direct diagnostic use `RUN_ID/result.json`. Controller batches already wake the chat.

Cite one to four compact files under `research/` or `workspace/` with measured values, method, sources and replay command. Keep notes unstaged. The controller records the files and verdict in a private Git ref. Exclude credentials, chat, raw snapshots and scratch files.

## Close a benchmark

Update `research/paper-benchmarks.json`. Use a stable metric name, `source`, `unit`, numeric `target`, `observations` list and `evidence` reference. For curves, use `curve_points` keyed by condition and point, with each target and its observations. Keep uncertainty explicit with `provisional: true`. Set `coverage_complete: true` only when every prespecified point is included. Preserve prior targets and replicates. Keep fitted results separate from independent validation.

Every observation must be within ±5% of its target. Zero requires an exact match. Move on when a metric closes. One new closure permits a single regression on a different metric with `regression: true`, one config and `regression_reason`. Respect skipped runs. For `benchmark-review`, close a specific evidence gap and cite the catalog and supporting analysis. For `source_check`, try an independent source with `paper_search`. If calibration is justified, specify fitting and held-out conditions first.

## Test an engine change

Trace the mismatch into the engine. If a quantitative analysis rules out the mechanism before any edit or run, submit `decide` with `"outcome":"ruled-out"`. Cite the analysis and propose a different mechanism. Keep the benchmark unchanged. This records a finding without certifying an engine change.

Otherwise test the smallest justified general change against identical inputs and controls. Add a regression test. An engine batch runs `check-kokkos`. Inspect existing `candidate_commit` values before reimplementing anything. Compare before rollback.

```json
{"version":2,"update":{"id":"assigned-id","status":"compare","artifacts":["research/baseline.json","research/candidate.json"],"path":["measurements","condition","time"]}}
```

Use the identical key path in both files. The baseline must match the registered observation. Include the actual `run_id` or `run_dir` in the candidate. The controller computes the change in absolute error. Verify controls before deciding what to retain. Use the direct runner only when custom options are necessary. Add `--check-engine` for an engine diagnostic and `--input PATH` for extra inputs.

```bash
python3 /sandbox/.openclaw/research/run-verified-cuda.py --work-id WORK_ID --metric METRIC_ID \
  --record-dir /sandbox/.openclaw/research/RUN_ID -- /absolute/model.yaml --run-dir /absolute/output
```

## Finish each turn

Reduce completed runs before another sweep. Cite a compact summary with inputs, estimator, results and run IDs. Set `release_after_analysis` to that file’s exact `research/` path in the decision’s `artifacts`, or `retain_for` to the queued analysis ID. Leave current batch cleanup to the controller.

Keep Git work, compact evidence, live inputs and the active build cache. Use `build/turn-scratch` for disposable diagnostics. Check older outputs against Git, live processes, receipts and analysis before reclaiming verified disposable files on workspace NVMe. Preserve files a later step needs. During recovery keep the existing handoff and set `disk_recovery` to `continue` while safe candidates remain, then `exhausted`. Never push or publish without operator approval.
