# 4. Clonal evolution

[Plan index](README.md) · Can start independently of metabolic modeling.

**Question.** How much variation in clone size follows from founder position and stochastic growth alone?

## Configuration and state

Keep ancestry, heritable traits and reversible [stress](adaptation.md) distinct. The first delivery records ancestry without perturbing the random stream. Only a subsequent experiment should introduce mutation.

```python
model = Model(..., track_lineage=True)
```

Use the engine's exact cell ID for identity. One division preserves the parent's ID and assigns one new ID. An event therefore records time, parent ID and daughter ID. Both resulting cells advance one generation. A founder is a seeded or inserted cell. A clone starts at a founder or a heritable change. Two genetically identical founders can still be tracked independently.

## Delivery

1. Capture division pairs at the [existing birth commit](../../../src/simulation/population/lifecycle.cpp) before compaction. Capture death at onset, removal at disappearance and type change at commitment. Record ingestion as removal. Fusion requires both contributor IDs and an explicit ancestry policy.
2. Write bounded batches of typed events with integer IDs. Order by simulation step, phase and committed event order. Use the checkpoint cursor to avoid duplicated events on resume. Detect a full buffer before dropping any records. Keep the complete family tree in the analysis layer.
3. Add Python queries for founder, generation, descendants, living clone sizes and extinction. Verify the surviving parent and its daughter are counted once each. Reject ambiguous merges until supported.
4. Add a typed distribution of heritable changes per division, starting with one measured trait. Use a separate counter-based draw keyed by division event and seed. A mutation creates a new clone identity and an explicit parent-clone link. Do not create a new cell definition for every clone.

## Acceptance

- Test known branching trees, sparse IDs beyond floating-point precision, same-step removal, insertion, relocation, fusion policy, restart and multi-GPU ordering. Runs with tracking on and off must have identical biological state at the same seed.
- Compare neutral clones with the same founders rearranged in space before inferring fitness. Treat barcode collisions and sampling loss as observation effects. [Human colorectal tumor optical barcoding](https://pmc.ncbi.nlm.nih.gov/articles/PMC8833441/) motivates the readout. Use only observations from human cultures for parameter estimation and label the experimental context.
- Report bytes per event, peak buffering and the cost of tracking under rapid turnover. Add mutation effects only when neutral dynamics fail a held-out clone-size distribution.
