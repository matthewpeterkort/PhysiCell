# Core design probes

The [million-cell runs](docs/benchmarks/spheroid/README.md) measure performance, population churn and differences between engines. The [rule-driven spheroid pilot](examples/spheroid/README.md#rule-driven-pilot-against-upstream-1142) is the first upstream comparison with preset margins. It covers growth, motility, and a nutrient-dependent rule on a synthetic fixture. Use the [90M capacity test](docs/scale-benchmark.md) for scale results and the [removal ledger](REMOVALS.md) for recovery paths.

## Custom user behavior

- [ ] Port one actual upstream C++ callback that reads the field and neighbors and changes cell behavior. Try a compiled device functor, a small kernel API, and a typed expression. Compare which can express the callback, what each exposes about device state, and what a model author must rebuild.
- [ ] Define when custom behavior reads state and commits changes. Test two cells proposing changes to the same target, and permute their IDs with geometry and types fixed. Check event eligibility and winner distributions against upstream before settling on the API.

## Intracellular models

- [ ] Run one small Boolean network and one small ODE in a mixed population. Give each model type its own state layout and allocate state only for cells that use it. Measure the resulting bytes per participating cell and step time. The [base resident cell record](src/cuda/population/state.cuh) is 64 B. Mutable volume components add 32 B. Use the [allocation breakdown](docs/gpu-space-decisions.md) to include optional columns, geometry and scratch.
- [ ] Check each solver against a reference trajectory. Exercise inheritance at division, cleanup at death, and state transfer when a cell moves between owners.

## Multi-GPU

- [x] [Compare complete snapshots](tests/test_multi_gpu.py) with one and two devices. Exercise transport across a memory boundary, springs, contested ingestion, division, removal, and cells crossing in both directions.
- [x] [Scale a single simulation](docs/benchmarks/nvlink/README.md) across peer-connected GPUs on one host. Check population, field and cell fingerprints on the fixed workload.
- [ ] Profile peer traffic by phase on large, nonuniform, growing populations. Keep position, event, and graph checks when changing spatial ownership. Check whether an extra GPU saves enough elapsed time to justify its use.

### One simulation across A40 servers

ARC lists 12 eight-card A40 hosts in the GPU partition. On the [sampled host](docs/benchmarks/nvlink/README.md#a40-connectivity), every pair supported PCIe peer reads and writes. None supported native peer atomics. The current engine runs on one host and requires those atomics. Independent replicas can use separate cards today.

- [ ] Start with two PCIe peers. Give each GPU a spatial region, keep its working state local, and exchange the cells and field values needed at each boundary. Handle a dense cluster that straddles a boundary. Measure bytes exchanged, waiting time, load imbalance and VRAM per card.
- [ ] Migrate cells at phase boundaries. Preserve stable identities, random streams, division history and both ends of springs. Assign one owner to a contested event. Test simultaneous crossings, a daughter born across the boundary, removal and competing ingestion.
- [ ] Compare the distributed transport solver against a single GPU. The current diffusion solver advances complete grid lines. A neighbor exchange alone does not guarantee the same solve. Verify mass balance, boundary flux, concentrations, contact sets and population trajectories.
- [ ] Repeat across two hosts with a GPU-aware MPI implementation. Check which transfers use RDMA and measure the cost of host staging. Widen the global ID space before exceeding the current lifetime limit. Keep local row indexes compact.
- [ ] Scale to more nodes only after the two-host checks pass. Report both fixed-size speedup and capacity at fixed cells per GPU. Compare GPU-hours with running the same number of independent replicas.

## Real population churn

- [x] Verify [bursts, compaction, empty populations and a short allocation](tests/test_column_storage.py) with partial GPU backing. Run `make check-gpu-memcheck` when changing cell indexing. Check the last occupied slot, the old removal tail and the next sort after contraction.
- [ ] Test long runs close to the memory limit. Page allocation can fail during later growth. Track the peak live prefix, pinned host bytes and scratch before choosing capacity. Reclaiming pages must wait for pending contact and snapshot reads.

- [ ] The [growing benchmark](docs/benchmarks/spheroid/README.md) now covers births, removal and contraction. Exercise regrowth after contraction. Track live and reserved slots, stable IDs and peak VRAM through repeated reuse.
- [x] [Check slot and ID exhaustion](tests/test_population_limits.cpp) across the old signed limit and up to the reserved missing-ID value. Verify that capacity exhaustion leaves the allocation counters unchanged.
- [ ] Validate the [near-corner wall crossing](docs/benchmarks/nvlink/README.md#one-outside-cell-at-both-4b-and-42b) against the intended boundary condition. Reproduce the same start in an upstream control and check all faces, edges and corners before changing how cells leave the domain.
- [ ] Extend contact offsets, per-voxel indexes, snapshot dimensions and lifetime ID space independently. Test a saved run that crosses each limit. Compare ordered edges after removal and replacement of both endpoints.
