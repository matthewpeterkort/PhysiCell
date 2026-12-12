# Core design probes

The [million-cell runs](docs/benchmarks/spheroid/README.md) measure performance, population churn and differences between engines. The [rule-driven spheroid pilot](examples/spheroid/README.md#rule-driven-pilot-against-upstream-1142) is the first upstream comparison with preset margins. It covers growth, motility, and a nutrient-dependent rule on a synthetic fixture. Use the [90M capacity test](docs/scale-benchmark.md) for scale results and the [removal ledger](REMOVALS.md) for recovery paths.

## Custom user behavior

- [ ] Port one actual upstream C++ callback that reads the field and neighbors and changes cell behavior. Try a compiled device functor, a small kernel API, and a typed expression. Compare which can express the callback, what each exposes about device state, and what a model author must rebuild.
- [ ] Define when custom behavior reads state and commits changes. Test two cells proposing changes to the same target, and permute their IDs with geometry and types fixed. Check event eligibility and winner distributions against upstream before settling on the API.

## Intracellular models

- [ ] Run one small Boolean network and one small ODE in a mixed population. Give each model type its own state layout and allocate state only for cells that use it. Measure the resulting bytes per participating cell and step time. The [base resident cell record](src/cuda/population/state.cuh) is 96 B. Use the [allocation breakdown](docs/gpu-space-decisions.md) to include optional columns, geometry and scratch.
- [ ] Check each solver against a reference trajectory. Exercise inheritance at division, cleanup at death, and state transfer when a cell moves between owners.

## Multi-GPU

- [ ] Build the correctness fixture first. Compare one GPU with two on a domain split through a cluster of cells. Exercise diffusion flux across the split, cross-boundary contact and attachment, a contested interaction, and cells crossing in both directions.
- [ ] Verify stable IDs, RNG keys, and both endpoints of links through migration. Measure halo and migration bytes at each phase. Compare the one- and two-GPU field, contact sets, and population outcomes before scaling the domain.

## Real population churn

- [ ] The [growing benchmark](docs/benchmarks/spheroid/README.md) now covers births, removal and contraction. Exercise regrowth after contraction. Track live and reserved slots, stable IDs and peak VRAM through repeated reuse.
- [ ] Force capacity exhaustion and seed the next ID near the current signed 32-bit limit. Check that daughters get unique IDs, stale links disappear, snapshots remain readable, and the simulator reports exhaustion without corrupting the population.
