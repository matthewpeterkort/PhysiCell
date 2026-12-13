# Core design probes

Track engine changes, scientific validation and the checks each stage must pass before scaling up.

## Consolidate CI

- [ ] Run [CI](.github/workflows/ci.yml) once per pull request change, on default-branch pushes and on manual request. Check required job names before combining jobs.
- [ ] Run model validation against the existing CUDA build. Compare one build per precision targeting both SM 80 and SM 86 with separate builds. Keep FP32, FP64 and wide-slot coverage. Check cache keys against compiler versions and flags.
- [ ] Share Linux setup and remove duplicate Python tests. Keep macOS checks, isolated sanitizers and named lint steps. Give docs-only edits a lightweight path.
- [ ] Compare cold and warm runner minutes and time to the last required check. Confirm that broken models, links and builds still fail. Keep GPU execution in [Slurm on ARC](docs/arc.md).

## Reduce GPU memory traffic

- [ ] Compare device counts and precision on a representative growing model with realistic saves. Record peak VRAM, startup, step times, snapshot costs and run-to-run spread before publishing GPU selection guidance.
- [ ] If profiling warrants it, test sharing geometry within a warp or block and reusing unchanged voxel ranges. Include packing, invalidation and peak memory. Verify contacts, force and pressure, field mass, event order and [population observables](docs/validation.md#reproduce-the-large-population-check).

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

#### Stage 0. Independent simulations

- [ ] Wrap `physicell.run()` in a Ray task with `num_gpus=1`, one run per card. Write to node-local scratch and copy completed snapshot directories to shared storage as a unit.
- [ ] Add a resumable seed and parameter sweep driver (`scripts/ray_sweep.py`). Use Ray Tune for calibration. Report simulated hours per GPU-hour and the failure rate per node.

#### Stage 1. Checkpoint and restart

- [x] Expose [`Simulation::advance`, `checkpoint` and `restore`](src/engine/run.h). Save the phase clocks, random epochs and next ID. Compare the [frames after restart](tests/test_checkpoint.py) byte for byte with an uninterrupted run.
- [x] [Widen stable IDs to 64 bits](src/cuda/cell.h) and store [exact integer IDs](src/output/snapshot_ids.cpp) alongside snapshot matrices.
- [x] Allow 64-bit resident slot indexes with `SLOT_BITS=64`. Test address arithmetic and validation across the unsigned 32-bit limit, then exercise both builds on GPUs.
- [ ] Validate a live population beyond the 32-bit slot range on hardware with enough memory. Check high-row movement, birth, removal, sort offsets and peer transfers.
- [ ] Widen the global voxel index beyond signed 32 bits. Preserve local indices when a subdomain fits.

#### Stage 2. 3D block decomposition

C++ owns each time step. Python and Ray can schedule jobs.

- [ ] Launch one rank per GPU with `srun` (Slurm already allocates the GPUs). Communicate with NCCL, or CUDA-aware MPI, from C++. Both move GPU buffers over InfiniBand with GPUDirect RDMA and need no peer atomics. Ray can launch and supervise the job, but per-step exchanges go through NCCL or MPI.
- [ ] Partition the domain into 3D blocks, not slabs. Map each host's 8 GPUs to a 2×2×2 group of blocks so most faces stay on PCIe inside the host, and only the group's outer faces cross the network.
- [ ] Diffusion: every axis sweep can cross a block boundary. Use a partitioned Thomas solve along each axis: local elimination, an exchange of a reduced system with 2 unknowns per line per block, then back-substitution (the PaScaL_TDMA approach). It must match the single-GPU solve to round-off. Check mass balance and boundary flux.
- [ ] Mechanics: keep a persistent ghost list of cells within the maximum interaction distance of each face, rebuilt only when cells move past a skin distance, as in molecular dynamics codes. Between rebuilds, send positions and radii only (about 16–24 B per ghost). Compute interior forces while halos are in flight.
- [ ] CUDA kernels for packing and unpacking: emigrants, ghosts and field faces go into contiguous device buffers, so each neighbor gets one message per exchange.
- [ ] Phenotype: migrate cells that cross a face at the end of each phenotype step. Each rank draws new IDs from its own block. Resolve contested attack, phagocytosis and fusion on the target's owner with a deterministic key. Keep spring endpoints as global IDs and resolve them after migration.

#### Stage 3. Load balancing across GPU types

- [ ] Compare homogeneous pool throughput on a growing model before testing mixed ranks. Weight mixed blocks by measured cell work and halo cost per GPU.
- [ ] Rebalance by recursive bisection on cell counts at checkpoint intervals, and move cells between ranks in bulk. Report the idle fraction per rank.

#### Checks before scaling up

- [ ] On two A40 hosts, compare a two-host run with the single-host result on a fixture that fits both: field, populations and contact sets. Report exchange time per step against compute time.
- [ ] Weak scaling at a fixed number of cells per GPU on 2, 4, 8 and 12 A40 hosts. Stop and redesign if efficiency falls below about 60%.
- [ ] Compare GPU-hours per simulated day with Stage 0 ensembles of the same total cell count.

## Real population churn

- [x] Verify [bursts, compaction, empty populations and a short allocation](tests/test_column_storage.py) with partial GPU backing. Run `make check-gpu-memcheck` when changing cell indexing. Check the last occupied slot, the old removal tail and the next sort after contraction.
- [x] Exercise growth and contraction near the memory limit. Track the maximum occupied rows, pinned host bytes and scratch. Preserve pending contact and snapshot reads when returning pages.
- [x] Exercise [regrowth after contraction](tests/test_column_storage.py) and verify that reused rows produce the same snapshots.
- [x] [Check slot and ID exhaustion](tests/test_population_limits.cpp) across the old signed limit and up to the reserved missing-ID value. Verify that capacity exhaustion leaves the allocation counters unchanged.
- [ ] Extend contact offsets, per-voxel indexes and snapshot dimensions independently. Test a saved run that crosses each limit. Compare ordered edges after removal and replacement of both endpoints.
