# GPU space optimization plan

Use the saved [90M-cell YAML](../config/scale_a100_90m.yaml) on one A100-SXM4-80GB as the first comparison. It starts with 90M live cells in 90M slots, uses five substrates and adaptive slabs with rolling force geometry, and runs with snapshots disabled. The [current allocation and timing baseline](gpu-space-decisions.md#current-slab-build) includes the measured effects of shared radix storage, coefficient profiles, optional per-cell state, compact reach bounds, and windowed force geometry. Use separate event-rich, growing, and snapshot-enabled workloads to measure their costs.

## Work order

| Step | Change to test | Expected effect and acceptance check |
|---|---|---|
| 1 | Derive the mechanics voxel from FP64 position on the compact path. Compare a separate location column with an arrangement that also reduces the stride of motion reads. | Up to **4 B per slot**, about **0.34 GiB**, for the mechanics index. Measure index build plus motion. Check voxel crossings, domain exits, and ordered-path membership. |
| 2 | Test reuse of the diffusion permutation buffer and revisit optional rupture state. | About **145 MiB** for the permutation buffer on the saved grid. Preserve scratch lifetimes through fallback and snapshot capture. Keep the exact threshold wherever a reachable transition or snapshot reads it. |
| 3 | Allocate attachment and event storage by use. Compare pooled adjacency with the current per-slot reservation and compact temporary proposals separately. | A 16-target reservation uses **68 B per slot** for counts and targets and another **64 B** with automated detachment scratch. Exercise sparse and dense graphs, attachment limits, competing events, and endpoint cleanup. |
| 4 | Reduce spare-slot cost for growing models. Compare exact reservation and chunked growth under the same configured capacity. Measure the temporary high-water mark during growth. | Savings depend on the model's active arrays. Check daughter placement, stable IDs, slot reuse, and capacity exhaustion before adopting a new allocation policy. |
| 5 | Bound import and snapshot staging. Stream cell and field data in tiles and measure graph reconstruction separately. | Measure host RSS, VRAM, storage writes, and export time with snapshots enabled. Keep the cell, field, and contact values and their timestamps intact. |

These are separate estimates. Report the measured peak for the combined layout instead of adding the estimates. A field or feature earns storage through its configured behavior and readers. Preserve the option to add new behaviors without charging every cell for unused state.

## Measure and validate each cut

1. Record which allocations scale with live cells, reserved slots, occupied voxels, or actual edges. Compare the peak allocation timeline with sampled process VRAM. Record bytes per slot and per live cell, loop and end-to-end time, and any change in host RSS.
2. Hold the YAML, seed, precision, output settings, and population capacity fixed. Run five alternating baseline and candidate pairs on the same A100 for acceptance. Profile separately. Report the range and any time or throughput tradeoff.
3. Run the CUDA suite, the pinned snapshot comparison, and a focused correctness check for the changed storage. Exercise time-of-read dependencies such as secretion order, prior contact graphs, lifecycle transitions, and row reuse. Treat any change to precision or a model rule as a separate validation task.
4. Confirm accepted changes on a second density or movement regime. Move to a larger population only after measuring headroom for fields, scratch, and configured growth. Keep the [scientific validation backlog](../TODO.md#2-check-scientific-behavior-against-the-reference) open alongside this work.

## Upstream CPU comparison

The [upstream CPU comparison](benchmarks/upstream-cpu/README.md) records the completed 90M run and preflight, with the pinned MathCancer PhysiCell release, effective settings, adapter recovery commands, hardware, and logs. Reuse that result for the current fixed workload. Rerun the CPU reference if the shared workload or adapter changes.
