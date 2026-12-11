# GPU space optimization plan

Use the saved [90M-cell configuration](../config/scale_a100_90m.xml) as the first comparison. On one A100-SXM4-80GB, the pushed compact spatial baseline uses **36.08 GiB peak VRAM**, about **430 B per reserved slot**, and takes **1.150 s in the loop** and **2.242 s end to end**. It starts with 90M live cells and 90M slots, five substrates, and snapshots disabled. Keep that fixture as changes land. Use separate event-rich, growing, and snapshot-enabled workloads to test memory savings that depend on those features. [Allocation and timing baseline](scale-benchmark.md#bytes-per-reserved-slot)

The [decision record](gpu-space-decisions.md) tracks the measured experiments and the choices made during implementation.

## Work order

| Step | Change to test | Expected effect and acceptance check |
|---|---|---|
| 1 | Share the mechanics and secretion sort row buffers. Record when each index is built, last read, or invalidated. Keep a separately owned pre-move index where snapshot replay requires it. | About **0.67 GiB** for one fewer pair of 32-bit row arrays. Verify secretion order and fields, voxel crossings, and a snapshot taken after a phenotype-only step. |
| 2 | Intern volume and damage coefficients in two independent tables. Keep per-cell profile IDs and register exact imported overrides. Map death and lysis transitions to their volume profiles and transformations to their damage profiles. | Up to **40 B per slot**, about **3.35 GiB** before table and alignment costs. Verify overrides, inheritance and row moves, transformations, death and lysis, and snapshot reconstruction. Measure phenotype time and a workload with many distinct profiles. |
| 3 | Split optional state by feature. Start with orientation, pressure, rupture thresholds, and custom state. Allocate a column or sparse records when the configuration or a reader requires the state. | Savings depend on the enabled model. Check polarized division, imported values, observability in rules and output, and absolute rupture thresholds. Compare sparse records with dense columns at high occupancy. |
| 4 | Reduce dense grid metadata. Try bounds rounded outward to 32 bits and compare sparse or tiled metadata on empty and clustered grids. | About **0.38 GiB** for halving reach-bound storage at 10 µm. Keep the exact FP64 pair test and verify contact sets against the all-pairs oracle, including wide reach and boundaries. |
| 5 | Allocate attachment and event storage by use. Compare pooled adjacency with the current per-slot reservation and compact temporary proposals separately. | A 16-target reservation uses **68 B per slot** for counts and targets and another **64 B** with automated detachment scratch. Exercise sparse and dense graphs, attachment limits, competing events, and endpoint cleanup. |
| 6 | Reduce spare-slot cost. Compare exact reservation and chunked growth under the same configured capacity. Measure the temporary high-water mark during growth. | The extra 45M slots under the default 50% reserve are estimated to cost about **17 GiB** of slot-sized arrays. Check daughter placement, stable IDs, slot reuse, and capacity exhaustion. |

These are separate estimates. Report the measured peak for the combined layout instead of adding the estimates. A field or feature earns storage through its configured behavior and readers. Preserve the option to add new behaviors without charging every cell for unused state.

## Measure and validate each cut

1. Record which allocations scale with live cells, reserved slots, occupied voxels, or actual edges. Compare the peak allocation timeline with sampled process VRAM. Record bytes per slot and per live cell, loop and end-to-end time, and any change in host RSS.
2. Hold the XML, seed, precision, output settings, and population capacity fixed. Run five alternating baseline and candidate pairs on the same A100 for acceptance. Profile separately. Report the range and any time or throughput tradeoff.
3. Run the CUDA suite, the pinned snapshot comparison, and a focused correctness check for the changed storage. Exercise time-of-read dependencies such as secretion order, prior contact graphs, lifecycle transitions, and row reuse. Treat any change to precision or a model rule as a separate validation task.
4. Confirm accepted changes on a second density or movement regime. Move to a larger population only after measuring headroom for fields, scratch, and configured growth. Keep the [scientific validation backlog](../TODO.md#2-check-scientific-behavior-against-the-reference) open alongside this work.

## Upstream CPU comparison

Run the [MathCancer PhysiCell release](https://github.com/MathCancer/PhysiCell/releases/tag/1.14.2) with the same configured workload. Pin both source revisions and publish the benchmark adapter, effective XML, commands, hardware and thread allocation, raw timing summaries, and job records. Match cell types and counts, initial geometry, domain, field grid, substrates, timestep schedule, event switches, and output. Validate the 90M CPU run after a smaller preflight. Document differences in the upstream solver and random streams when interpreting the result. Use measured results in the README.
