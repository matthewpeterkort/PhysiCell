# 4. Clonal evolution

[Plan index](README.md) · Independent of metabolic modeling.

## Configuration and state

Keep ancestry, heritable traits and reversible [stress](adaptation.md) distinct. `track_lineage=True` records ancestry without perturbing the random stream; it does not add mutation or selection.

```python
model = Model(..., track_lineage=True)
```

Use the engine's exact cell ID for identity. A division preserves the parent ID and assigns one new ID; an event records time, parent ID and daughter ID. Both cells advance one generation. A founder is a seeded or inserted cell; a clone starts at a founder or later heritable change. Two identical founders remain separate lineages.

## Ordering and lifecycle

1. Capture division pairs at the existing birth commit before compaction. Capture death at onset, removal at disappearance, type change at commitment and ingestion as removal. Fusion requires both contributor IDs and an explicit ancestry policy.
2. Emit bounded batches of typed events with integer IDs ordered by step, phase and committed event order. Save the checkpoint cursor so resume neither loses nor duplicates events; detect full buffers before dropping records.
3. Snapshot/API queries expose founder, generation, descendants and living clone sizes. Verify the surviving parent and daughter are counted once each; reject ambiguous merges until defined.
4. Heritable changes, if added later, use a typed per-division distribution keyed by division event and seed, distinct from cell-definition identity.

## Verification

Test known branching trees, IDs beyond floating-point precision, same-step removal, insertion, relocation, fusion policy, restart and multi-GPU event ordering. Runs with tracking on and off must have identical biological state at the same seed. Report event bytes, peak buffering and tracking cost; stream events with snapshots disabled when measuring overhead.
