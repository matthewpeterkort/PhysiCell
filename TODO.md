# Core design probes

Track engine changes, scientific validation and the checks each stage must pass before scaling up.

## Reduce GPU memory traffic

**Goal.** Make each simulated step move fewer bytes through device memory while preserving model behavior. A lower bandwidth percentage alone can mean the GPU is stalled. Judge changes by time per step, bytes per live cell and peak memory on both card types.

1. **Identify the limiter.** Profile one A40 and one A100 separately. Use the same model, occupancy, precision, seed and phase counts. Run the compute comparison with saves off and the end-to-end comparison with the same output cadence. Use Nsight Systems for the timeline and Nsight Compute on selected steady-state kernels. Exclude profiler overhead from timings. Record DRAM read and write bytes, achieved bandwidth, cache hit rates, long-latency load stalls, register spills, FP32 and FP64 instruction counts, and candidate versus accepted pairs. Separate launch gaps and host waits.
2. **Remove wasted arithmetic first.** Check [pair reach and wall forces](src/cuda/cell/forces.cuh) for unintended FP64 operations in the FP32 build. Inspect generated instructions for both GPU targets. Compare contact decisions at the cutoff and near-wall forces against the prior build. Reprofile to distinguish the cost of arithmetic from memory stalls.
3. **Reuse geometry across nearby cells.** Start from the existing spatial order. Test warp shuffles for a shared candidate range, then cooperative shared-memory tiles with a halo. Load each candidate’s position, radius and type once per group. Accumulate directly into each owner. Include sparse bins, partial warps, crowded regions, mixed cell sizes and long-range interactions. Count synchronization, divergence, packing cost and extra scratch.
4. **Avoid unnecessary index rebuilds.** Measure the fraction of cells changing bins at each mechanics and diffusion update. Reuse ranges when membership and order are unchanged. Invalidate on crossings, births, removals, compaction and domain exits. Always refresh current positions and interaction reach. Compare a conservative neighbor list with a displacement bound against a full rebuild, including construction cost and peak bytes.
5. **Reduce remaining passes.** Measure key width separately from slot width, repeated gathers, optional column traffic, temporary lifetimes and field sweeps. Test fusing passes only where all readers see the required pre-move state. Keep deterministic voxel update order and avoid storing a full pair list unless it pays for itself.
6. **Decide and repeat.** Compare index construction plus packing, forces, integration and total loop time. Alternate runs and report spread. Retain a change only when the gain exceeds noise without an unacceptable memory cost. Check exact eligible contacts, ordered events, pressure, displacement, field mass, the [population comparison](docs/validation.md#reproduce-the-large-population-check), snapshot round trips and memory safety. Reprofile the winning version and follow the next measured bottleneck.

Keep profiling and experiments on individual cards until the single-GPU costs are understood. If hardware counters are unavailable, record that limitation and use controlled changes in bytes transferred. Treat the bandwidth hypothesis as unconfirmed until measured.

## Custom user behavior

- [ ] Port one actual upstream C++ callback that reads the field and neighbors and changes cell behavior. Try a compiled device functor, a small kernel API, and a typed expression. Compare which can express the callback, what each exposes about device state, and what a model author must rebuild.
- [ ] Define when custom behavior reads state and commits changes. Test two cells proposing changes to the same target, and permute their IDs with geometry and types fixed. Check event eligibility and winner distributions against upstream before settling on the API.

## Intracellular models

- [ ] Run one small Boolean network and one small ODE in a mixed population. Give each model type its own state layout and allocate state only for cells that use it. Measure the resulting bytes per participating cell and step time. Include [optional columns, geometry and scratch](docs/engine-architecture.md#how-storage-is-chosen) in the total.
- [ ] Check each solver against a reference trajectory. Exercise inheritance at division, cleanup at death, and state transfer when a cell moves between owners.

## Multi-GPU

- [x] [Compare complete snapshots](tests/test_multi_gpu.py) with one and two devices. Exercise transport across a memory boundary, springs, contested ingestion, division, removal, and cells crossing in both directions.
- [x] [Scale a single simulation](docs/engine-architecture.md#one-simulation-across-gpus) across peer-connected GPUs on one host. Check population, field and cell fingerprints on the fixed workload.
- [ ] Profile peer traffic by phase on large, nonuniform, growing populations. Keep position, event, and graph checks when changing spatial ownership. Check whether an extra GPU saves enough elapsed time to justify its use.

### One simulation across the cluster

Goal: run one simulation on every A100 and A40 on ARC, about 16 A100s on two hosts and 96 A40s on 12 hosts. Each GPU owns one region of the domain, and the GPUs exchange boundary data over InfiniBand: 200 Gbit/s per A100 host and 100 Gbit/s per A40 host. The current multi-GPU engine cannot do this. It shares memory across one host's cards and requires native peer atomics, which the A40s lack.

**Use a single GPU type per run initially.** Measure compute separately from snapshot capture, CPU formatting and local disk writes. Use a growing model before assigning production weights.

- Size each block using the [resident layout](docs/engine-architecture.md#how-storage-is-chosen), the peak live population, space for daughters, the field, contacts, sorting, ghosts and checkpoint buffers. Account for the CUDA context per device.
- Measure boundary bytes and wait time by phase. A first lower bound for one host is external bytes per step divided by its measured usable link bandwidth. Include field sweeps, returning migrants and ghost refreshes.
- Measure time spent waiting for the slowest rank. Rebalance only when the expected savings before the next checkpoint exceed migration cost.
- Estimate simulated hours per wall hour from measured single-host rates and scaling efficiency. Reconsider mixed GPU types when the slower pool is within about threefold on a matched compute workload.

**Stage 0: ensembles with no engine changes.**

- [ ] Wrap `physicell.run()` in a Ray task with `num_gpus=1`, one run per card. Write to node-local scratch and copy completed snapshot directories to shared storage as a unit.
- [ ] Add a resumable seed and parameter sweep driver (`scripts/ray_sweep.py`). Use Ray Tune for calibration. Report simulated hours per GPU-hour and the failure rate per node.

**Stage 1: checkpoint and a C++ stepping core.**

- [ ] Split `run_simulation` into a `Simulation` class with `advance(until)`, `checkpoint(path)` and `restore(path)`. Restoring must reproduce an uninterrupted run bit for bit. Cell RNG is already keyed by seed, epoch and stable ID, so save the epochs, next ID and phase clocks. A cluster-wide run will lose nodes, so this comes first.
- [x] [Widen stable IDs to 64 bits](src/cuda/cell.h) and store [exact integer IDs](src/output/snapshot_ids.cpp) alongside snapshot matrices.
- [x] Allow 64-bit resident slot indexes with `SLOT_BITS=64`. Test address arithmetic and validation across the unsigned 32-bit limit, then exercise both builds on GPUs.
- [ ] Validate a live population beyond the 32-bit slot range on hardware with enough memory. Check high-row movement, birth, removal, sort offsets and peer transfers.
- [ ] Widen the global voxel index beyond signed 32 bits. Preserve local indices when a subdomain fits.

**Stage 2: 3D block decomposition.** The time step stays in C++. Python and Ray never sit inside it.

- [ ] Launch one rank per GPU with `srun` (Slurm already allocates the GPUs). Communicate with NCCL, or CUDA-aware MPI, from C++. Both move GPU buffers over InfiniBand with GPUDirect RDMA and need no peer atomics. Ray can launch and supervise the job, but per-step exchanges go through NCCL or MPI.
- [ ] Partition the domain into 3D blocks, not slabs. Map each host's 8 GPUs to a 2×2×2 group of blocks so most faces stay on PCIe inside the host, and only the group's outer faces cross the network.
- [ ] Diffusion: every axis sweep can cross a block boundary. Use a partitioned Thomas solve along each axis: local elimination, an exchange of a reduced system with 2 unknowns per line per block, then back-substitution (the PaScaL_TDMA approach). It must match the single-GPU solve to round-off. Check mass balance and boundary flux.
- [ ] Mechanics: keep a persistent ghost list of cells within the maximum interaction distance of each face, rebuilt only when cells move past a skin distance, as in molecular dynamics codes. Between rebuilds, send positions and radii only (about 16–24 B per ghost). Compute interior forces while halos are in flight.
- [ ] CUDA kernels for packing and unpacking: emigrants, ghosts and field faces go into contiguous device buffers, so each neighbor gets one message per exchange.
- [ ] Phenotype: migrate cells that cross a face at the end of each phenotype step. Each rank draws new IDs from its own block. Resolve contested attack, phagocytosis and fusion on the target's owner with a deterministic key. Keep spring endpoints as global IDs and resolve them after migration.

**Stage 3: balance and heterogeneity.**

- [ ] Compare homogeneous pool throughput on a growing model before testing mixed ranks. Weight mixed blocks by measured cell work and halo cost per GPU.
- [ ] Rebalance by recursive bisection on cell counts at checkpoint intervals, and move cells between ranks in bulk. Report the idle fraction per rank.

**Gates.** Each gate must pass before the next scale-up.

- [ ] On two A40 hosts, compare a two-host run with the single-host result on a fixture that fits both: field, populations and contact sets. Report exchange time per step against compute time.
- [ ] Weak scaling at a fixed number of cells per GPU on 2, 4, 8 and 12 A40 hosts. Stop and redesign if efficiency falls below about 60%.
- [ ] Compare GPU-hours per simulated day with Stage 0 ensembles of the same total cell count.

## Real population churn

- [x] Verify [bursts, compaction, empty populations and a short allocation](tests/test_column_storage.py) with partial GPU backing. Run `make check-gpu-memcheck` when changing cell indexing. Check the last occupied slot, the old removal tail and the next sort after contraction.
- [x] Exercise growth and contraction near the memory limit. Track the maximum occupied rows, pinned host bytes and scratch. Preserve pending contact and snapshot reads when returning pages.
- [x] Exercise [regrowth after contraction](tests/test_column_storage.py) and verify that reused rows produce the same snapshots.
- [x] [Check slot and ID exhaustion](tests/test_population_limits.cpp) across the old signed limit and up to the reserved missing-ID value. Verify that capacity exhaustion leaves the allocation counters unchanged.
- [ ] Extend contact offsets, per-voxel indexes and snapshot dimensions independently. Test a saved run that crosses each limit. Compare ordered edges after removal and replacement of both endpoints.
