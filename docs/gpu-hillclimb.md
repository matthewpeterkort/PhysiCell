# Single-GPU performance hill climb

Use [the optimization backlog](../TODO.md#single-gpu-optimization-targets) for the audit and [the scale report](scale-benchmark.md) for the historical measurements. Use the latest trace and allocation breakdown to choose what to try next.

## Goal and starting point

**Drive mechanics and rebinning time and peak VRAM down on the 90M-cell benchmark on one A100-SXM4-80GB.** Use the saved XML with `PHYSICELL_GPU_CELL_CAPACITY=90000000` and snapshots disabled. Choose a larger benchmark only when measured VRAM savings cover its projected needs, including fields and scratch. Keep 90M for before-and-after comparisons.

The linked implementation took **12.862 s** in the historical trace of the [90M-cell fixture](../config/scale_a100_90m.xml) at 90M slots. The trace attributed **8.197 s** to mechanics and **3.575 s** to the combined mechanics and secretion rebin commit. Measure **index build plus mechanics plus rebinning** together so moving work between kernels cannot count as a win. Record total loop time and simulated seconds per wall second, plus end-to-end wall time, peak VRAM, and peak host RSS. The first [same-node comparison](scale-benchmark.md#historical-performance-measurements) includes the compact mechanics candidate and the contact-coverage fix.

Use the short, fixed-population workload for capacity and performance measurements. Keep separate measurements for growing and interactive populations and for snapshots. Record feature flags, event counts, and output cadence for those workloads.

## Measured memory baseline

The linked implementation used **51.71 GiB** of tracked device allocations with 90M live cells and 90M slots. Use this workload for capacity and layout comparisons. Record live cells and reserved slots alongside each memory measurement.

For each design, account for mutable cell state, shared type data, both spatial indexes, field buffers, optional features, reserved slots, and transient scratch at peak. Make each hot phase read only the columns it needs. Keep type constants shared, allocate rare state sparsely, and size temporary buffers by the tiles or events being processed where possible. When a design changes the numerical method or precision, validate its accuracy against the configured model. Hold the benchmark configuration fixed for performance comparisons.

## The design to work toward

Start each redesign with what the next phase needs to read and write. For a GPU-first implementation, the default would be dense mutable state, shared type data, and compact spatial indexes. Keep stable cell IDs separate from dense slots. Treat indexes and scratch as derived storage and budget their lifetimes. Reuse an index or traversal across phases only when their geometry, ordering, and read and write dependencies allow it.

Before tuning a costly pass, write down its inputs, outputs, and dependencies. Ask whether we can remove it, share its work with another pass, or represent its data with fewer bytes. A layout that forces extra global passes, full-capacity buffers, or serial mutation deserves a competing design. Deliver the winning design in steps that can be checked independently.

### Model requirements and validation

The model and its configuration define the requirements. Hold the initial conditions, enabled mechanisms, parameters, boundaries, and configured update intervals fixed. Justify how each candidate reproduces the equations and event rules that the experiment uses. Treat legacy output as a regression reference. Require exact replay when reproducing a historical trajectory is itself a goal.

| Area | Model requirement | Freedom and checks |
|---|---|---|
| Mechanics | Apply the configured force laws to interactions that satisfy the model's distance and state criteria. | Voxel layout, traversal, and sum order are implementation choices. On the same fixed positions, check eligible contact sets and compare forces and pressure against the equations. Test boundary cases and short trajectories within stated numerical tolerances. [PhysiCell mechanics](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1005991) |
| Secretion and uptake | Apply the configured cell source, uptake, export, and field transport terms. | Dense-row order is part of the current split-step approximation. Changing that order can affect the result even in exact arithmetic. Use field parity to check a data-layout-only change. Allow an alternative voxel update or solver when it matches analytic or converged reference cases, respects the substrate budget, and converges as the timestep is refined. Check heterogeneous rates in shared voxels and cells crossing voxel boundaries. [BioFVM transport model and method](https://academic.oup.com/bioinformatics/article/32/8/1256/1744374) |
| Cell events | Respect the configured eligibility, rates, spring limits, state changes, and timing of effects. Preserve lineage and conserved quantities where the model tracks them. | Row order, numeric daughter IDs, and the mapping of random draws to slots are implementation choices. Keep seeded runs reproducible under the documented policy. If a new target arbitration rule changes event probabilities, specify the intended stochastic law and check it with matched fixtures and multi-seed outcomes. Document it as a model decision if the configured rates alone leave the competition rule undefined. |

## Run the hill climb

### Close the review findings before timing

1. **Check contact coverage independently.** Use a tiny all-pairs oracle for contact eligibility and pressure, with at least one eligible pair whose centers are two bins apart. Compare the candidate against the oracle. A linked reference can share the same missed-contact bug. The resident search now checks beyond the adjacent bins when the current interaction extent requires it.
2. **Require the linked comparison.** Run `make check-gpu` for general coverage and `make check-gpu-parity` with a pinned, executable linked GPU reference for compact mechanics acceptance. The reference-backed run must compare snapshots and contact sets after cells cross voxel boundaries. A missing reference is a failed acceptance run.
3. **Freeze the transport reference for this hill climb.** Both the imported and current runners apply diffusion before cell secretion and uptake. Use that order for layout and performance changes. The [PhysiCell paper](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1005991) describes the reverse split. Keep a two-voxel fixture with a localized source in the suite to distinguish the two. Any change to the split belongs in a separate solver comparison against the transport equations.
4. **Pin build provenance.** Build the linked reference from `9215fa0` for new paired runs. Record the exact source revision, executable SHA-256, build flags, and compiler versions for both binaries, and retain the raw timing and allocation reports. Record a fresh baseline on the same node. The old trace measures the workload but does not supply a verified binary hash.

Run the required comparison from the candidate checkout using the reference digest recorded during the build:

```sh
PHYSICELL_LINKED_REFERENCE=/path/to/linked/project_gpu \
PHYSICELL_LINKED_REFERENCE_SHA256="recorded-digest" make check-gpu-parity
```

### Measure the candidates

1. Freeze the linked reference revision and compact candidate source. Record the XML hash, seed, hardware, CUDA version, slot count, snapshots, and scheduler allocation. Use the same node, 90M slots, and run settings for each pair. Measure startup separately from the simulation loop.
2. Establish timing noise with repeated baseline runs. Run at least five paired comparisons, alternating which binary runs first, and report median loop times, spread, and paired deltas. Run without the profiler for the acceptance timing. Use separate traces to explain how a candidate changes index build, force evaluation, or rebinning.
3. Record actual simulated time, start and end population, mechanics passes, and failed checks. For spatial changes, count moved cells, neighbor candidates, and accepted contacts in diagnostic runs. Report peak VRAM with the same tool for both binaries and label allocator totals separately from process VRAM.
4. Run `make check-gpu` and validate the candidate against the relevant model requirements before accepting it. Use parity for equivalent layout changes and the numerical or stochastic checks above when the method changes. Use empty and sparse bins, boundary crossings, dense bins, variable radii, and the appropriate event fixtures. Add an event-rich or snapshot workload when that is where the change is meant to pay off.

For storage changes, separate allocations by live cell count, slot capacity, voxel count, and edge count. Record bytes per reserved slot alongside the peak. Check scratch lifetimes through overflow fallback and snapshot capture. Recheck accepted changes on a second density or movement regime. Use the [measured CPU reference](benchmarks/upstream-cpu/README.md) for the unchanged 90M workload.

### Choose the next experiment from the results

1. **Pick the largest avoidable cost.** After each batch, rank remaining time and peak allocation costs. Record what observation points to the next experiment and which result would rule it out. Follow the new bottleneck after a win. If time and peak memory point to different work, keep both opportunities in view.
2. **Prototype two or three distinct designs for consequential changes.** Use the same inputs and scientific checks. Include the cost of building and maintaining each data structure, its temporary memory peak, and all phases it changes. Use small fixtures to find correctness failures and test the leading candidates at 90M. Straightforward deletions or verified substitutions can use a direct before-and-after test.
3. **Keep measured wins.** Prefer candidates that improve time or VRAM beyond observed noise and keep the other metric within noise. When a candidate trades time for VRAM, record both deltas, the workload that benefits, and the reason for choosing it. Require the applicable validation checks before promoting a candidate to the new baseline. Change one hypothesis at a time so the before-and-after comparison stays interpretable.
4. **Record the decision and remeasure.** Log the hypothesis, reference and candidate revisions, workload, result spread, time and VRAM deltas, checks, and keep or reject decision. Profile the accepted build again. Keep a rejected prototype available when it exposed a useful tradeoff across occupancy or movement.

## Where to go when the measurements change

The [90M mechanics profile](scale-benchmark.md#mechanics-and-motility-profile) measured 5.709 s for neighbor traversal and force evaluation and 0.037 s for motility. Their sum matched the 5.749 s fused kernel within 4 ms. Sampled traversal tested about 39 candidate distances per accepted contact. Compare the current stencil with finer sub-bins first to reduce candidate work. Compare spatial tiling for reuse of neighbor reads. Time index maintenance and traversal together, with the wide-contact oracle and cases spanning different interaction radii and occupancies. ARC denied access to GPU hardware counters, so lane utilization and memory-stall attribution remain open.

### Mechanics redesign

1. **Build a conservative spatial index from current geometry.** Give the force pass compact ranges of cell rows, bin bounds derived from the grid, and each occupied bin's maximum interaction extent. The search must cover both repulsion and adhesion. Choose the layout outside the traversal loop. Benchmark 15 µm bins first against the current 30 µm bins and a 10 µm variant. Account for index construction, scratch and empty-bin probes. Compare coarse-to-fine search if a few large cells make a global extent expensive.
2. **Filter at bin granularity, then accumulate into the owning cell.** Reject a bin before loading its cell rows when the distance to its bounds proves no force is possible. For the remaining rows, keep the exact pair test, force, and pressure accumulation in the same pass. Use one force evaluator across traversal layouts. Compare spatial tiles only after measuring how much pair traffic survives bin filtering. Keep candidate pairs transient so the design does not need a capacity-sized pair list.
3. **Keep optional work at explicit boundaries.** Motility reads the field and updates motion state. Contact arbitration and spring attachment depend on event rules and may observe traversal order. Keep the existing ordered path for those workloads until a separate comparison validates their event behavior. Position integration consumes the completed force and motility results after the read-only geometry phase.
4. **Verify before promoting a layout.** Compare contact and repulsive-neighbor sets against all pairs on fixed positions, then check forces, pressure, and short trajectories. Include sparse and clustered cells, domain boundaries, and cells whose interaction radius spans multiple bins. Measure the complete loop, index build plus traversal, and peak VRAM at 90M.

A host geometry prototype used 189,652 uniformly seeded cells at the 90M fixture's density and starting radius. It checked 2,048 cells against all pairs on that fixture and on a second fixture with clustering and mixed radii. Eligible contact and repulsive-neighbor sets matched for every width. These counts measure geometric work. GPU scheduling, memory traffic, and index-build costs still need timing.

| Mechanics bin width | Bin probes per cell, uniform | Distance tests per cell, uniform | Distance tests per cell, mixed |
|---|---:|---:|---:|
| 30 µm | 3.5 | 77.0 | 513.4 |
| 15 µm | 9.0 | 22.5 | 136.0 |
| 10 µm | 18.0 | 12.5 | 56.2 |
| 7.5 µm | 32.1 | 8.9 | 35.4 |

The mixed fixture increases the tradeoff. Its 15 µm case averaged 106 bin probes per cell and its 7.5 µm case averaged 615 because the global search bound included larger cells. Measure probe cost before committing to a finer grid everywhere.

The resident runner defaults to 10 µm bins with spatial work assignment. Set `PHYSICELL_GPU_MECHANICS_BIN_WIDTH=15` for the lower-memory fine grid or `30` for the coarse control. Models with order-sensitive interactions or automated springs that can attach use the ordered 30 µm path. The fine layouts store bin ranges and current extent bounds and derive bin boxes from grid coordinates. The setup selects the traversal implementation once for each run. All widths use the same pair force evaluator.

The 10 µm layout was fastest on both 90M fixtures. The 15 µm layout used less VRAM than the control on both. Clustered workloads and models with a wider range of cell radii remain useful for evaluating how well the default generalizes. [A100 results](scale-benchmark.md#fine-mechanics-bins)

The 10 µm tests held bin width and force evaluation fixed. Launching over already sorted rows improved both density regimes with the same peak VRAM. A subsequent layout packs compact geometry in spatial order and fuses movement into the force pass, saving 24 B per slot on the default path. Use `PHYSICELL_GPU_MECHANICS_WORK=dense` to exercise the separate dense stages. Revisit cooperative loading with tiles that group cells in three dimensions, and measure packing, force evaluation, and peak VRAM together. [Layout and fusion measurements](scale-benchmark.md#spatial-geometry-and-particle-simulation-techniques)

### Other measured targets

Stable radix rebuilt the secretion index in 0.041 s total while preserving the current ordered recurrence. Keep it as the control. Revisit affected-bin updates if a different movement or occupancy regime makes the full rebuild costly or if the incremental design can reduce buffers. Confirm the measured win under a second 90M movement or occupancy regime. Compare the remaining ordered mechanics commit separately on a workload with order-sensitive contact events enabled.

Track which columns each phase reads and which values it can derive from type defaults. The saved layout shares radix row buffers where secretion and mechanics have disjoint lifetimes. [Cell state and device allocations](gpu-space-decisions.md)

| If the evidence shows | Compare these designs | Score them on |
|---|---|---|
| The mechanics index rebuild dominates | Full stable radix rebuild, a deterministic count-and-scatter builder, or updates to affected bins | Build plus force time, scratch at peak, and sensitivity to how many cells move between voxels |
| Neighbor lookup dominates | Coarse compact ranges, finer sub-bins with geometric rejection, or a spatially tiled layout that lets a block reuse neighbor reads | Index maintenance plus force time, candidate checks per contact, bytes moved, and exact contact sets |
| Ordered secretion rebin dominates | Stable compact rebuild, merges in affected voxels, shared grouping where the grids allow it, or a voxel-level source and sink solve | Membership plus secretion time, peak scratch, and field parity or convergence for the chosen method |
| Cell or scratch storage limits scale | Remove duplicate pair and force records, split hot and cold cell state, or size scratch by tiles or events | Peak VRAM by allocation category, loop time, and snapshot behavior |
| Work appears only with births, contacts, or snapshots | Compact actual event work, compare ordered commits with independent work batches, or build snapshot offsets on-device and stage bounded output | Time and memory on the workload that enables the feature, plus lineage, event, and output checks |

Use the [backlog](../TODO.md#single-gpu-optimization-targets) for concrete candidates within each category. A fast sort earns its place only if its full timestep is faster. A smaller record earns its place only if the live allocation peak falls or another measured constraint improves.

## When a direction runs out of gains

After two tuned variants hit the same limit, test the assumption they share before tuning again. For example, if two rebuilds saturate memory traffic, test whether we can reuse membership, update only affected bins, or avoid storing an intermediate array. If fine bins reject more candidates but lose on clustered inputs, measure whether imbalanced bins or index maintenance caused the loss and try the design that addresses that cost.

Confirm major wins in a fresh allocation and test a different occupancy or movement regime at 90M. Close a direction when a simpler variant matches it or the remaining gain would require changing the model. Record the measured limit and what would justify revisiting it. Keep 90M as the benchmark while working through the remaining opportunities. Use measured headroom to choose a future population size.
