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

### One simulation across the cluster

Goal: run one simulation on every A100 and A40 on ARC, about 16 A100s on two hosts and 96 A40s on 12 hosts. Each GPU owns one region of the domain, and the GPUs exchange boundary data over InfiniBand: 200 Gbit/s per A100 host and 100 Gbit/s per A40 host. The current multi-GPU engine cannot do this. It shares memory across one host's cards and requires native peer atomics, which the A40s lack.

Rough budget for the design below. Measure each figure before relying on it.

- Compute: on the fixed 90M fixture an A40 took about 4.0 s per loop and an A100 about 0.61 s, so an A40 is about 6.5× slower on this FP64 code. The whole cluster is worth about 31 A100s.
- Network: at 100M cells per A40, a diffusion step takes on the order of 300 ms. With 8 GPUs per host grouped as a 2×2×2 block, each host exchanges about 100 MB of field boundary data per substrate per diffusion step and about 150 MB of ghost positions per mechanics step. At 100 Gbit/s that is roughly 5–10% of step time before overlap. The share grows as cells per GPU fall, roughly as the inverse cube root. Below about 10M cells per GPU, latency and halo traffic dominate.
- Load balance: a growing tumor fills a sphere inside a cube. Without rebalancing, about half the regions sit idle. This, and the A40's FP64 speed, cost more than the network.
- Expected result: about 10B cells at roughly a simulated day per wall hour, if the whole cluster runs at about 70% efficiency. Models that fit on one host gain nothing from this.

**Stage 0: ensembles with no engine changes.**

- [ ] Wrap `physicell.run()` in a Ray task with `num_gpus=1`, one run per card. Write to node-local scratch and copy completed snapshot directories to shared storage as a unit.
- [ ] Add a resumable seed and parameter sweep driver (`scripts/ray_sweep.py`). Use Ray Tune for calibration. Report simulated hours per GPU-hour and the failure rate per node.

**Stage 1: checkpoint and a C++ stepping core.**

- [ ] Split `run_simulation` into a `Simulation` class with `advance(until)`, `checkpoint(path)` and `restore(path)`. Restoring must reproduce an uninterrupted run bit for bit. Cell RNG is already keyed by seed, epoch and stable ID, so save the epochs, next ID and phase clocks. A cluster-wide run will lose nodes, so this comes first.
- [x] [Widen stable cell IDs to 64 bits](src/cuda/cell.h) and keep slots and contact targets as 32-bit row indexes.
- [ ] Widen the global voxel index beyond signed 32 bits. Snapshots with saves store IDs in FP64 matrices, so they reject IDs above 2⁵³. Give IDs an integer column before IDs grow that large.

**Stage 2: 3D block decomposition.** The time step stays in C++. Python and Ray never sit inside it.

- [ ] Launch one rank per GPU with `srun` (Slurm already allocates the GPUs). Communicate with NCCL, or CUDA-aware MPI, from C++. Both move GPU buffers over InfiniBand with GPUDirect RDMA and need no peer atomics. Ray can launch and supervise the job, but per-step exchanges go through NCCL or MPI.
- [ ] Partition the domain into 3D blocks, not slabs. Map each host's 8 GPUs to a 2×2×2 group of blocks so most faces stay on PCIe inside the host, and only the group's outer faces cross the network.
- [ ] Diffusion: every axis sweep can cross a block boundary. Use a partitioned Thomas solve along each axis: local elimination, an exchange of a reduced system with 2 unknowns per line per block, then back-substitution (the PaScaL_TDMA approach). It must match the single-GPU solve to round-off. Check mass balance and boundary flux.
- [ ] Mechanics: keep a persistent ghost list of cells within the maximum interaction distance of each face, rebuilt only when cells move past a skin distance, as in molecular dynamics codes. Between rebuilds, send positions and radii only (about 16–24 B per ghost). Compute interior forces while halos are in flight.
- [ ] CUDA kernels for packing and unpacking: emigrants, ghosts and field faces go into contiguous device buffers, so each neighbor gets one message per exchange.
- [ ] Phenotype: migrate cells that cross a face at the end of each phenotype step. Each rank draws new IDs from its own block. Resolve contested attack, phagocytosis and fusion on the target's owner with a deterministic key. Keep spring endpoints as global IDs and resolve them after migration.

**Stage 3: balance and heterogeneity.**

- [ ] Weight block sizes by measured throughput per GPU type: an A40 gets about 1/6.5 of an A100's cells. Each A40 can then hold far less than its memory allows. The alternative is to run A100-only and A40-only simulations separately. Measure both.
- [ ] Rebalance by recursive bisection on cell counts at checkpoint intervals, and move cells between ranks in bulk. Report the idle fraction per rank.

**Gates.** Each gate must pass before the next scale-up.

- [ ] On two A40 hosts, compare a two-host run with the single-host result on a fixture that fits both: field, populations and contact sets. Report exchange time per step against compute time.
- [ ] Weak scaling at a fixed number of cells per GPU on 2, 4, 8 and 12 A40 hosts. Stop and redesign if efficiency falls below about 60%.
- [ ] Compare GPU-hours per simulated day with Stage 0 ensembles of the same total cell count.

## Real population churn

- [x] Verify [bursts, compaction, empty populations and a short allocation](tests/test_column_storage.py) with partial GPU backing. Run `make check-gpu-memcheck` when changing cell indexing. Check the last occupied slot, the old removal tail and the next sort after contraction.
- [ ] Test long runs close to the memory limit. Page allocation can fail during later growth. Track the peak live prefix, pinned host bytes and scratch before choosing capacity. Reclaiming pages must wait for pending contact and snapshot reads.

- [ ] The [growing benchmark](docs/benchmarks/spheroid/README.md) now covers births, removal and contraction. Exercise regrowth after contraction. Track live and reserved slots, stable IDs and peak VRAM through repeated reuse.
- [x] [Check slot and ID exhaustion](tests/test_population_limits.cpp) across the old signed limit and up to the reserved missing-ID value. Verify that capacity exhaustion leaves the allocation counters unchanged.
- [ ] Validate the [near-corner wall crossing](docs/benchmarks/nvlink/README.md#one-outside-cell-at-both-4b-and-42b) against the intended boundary condition. Reproduce the same start in an upstream control and check all faces, edges and corners before changing how cells leave the domain.
- [ ] Extend contact offsets, per-voxel indexes, snapshot dimensions and lifetime ID space independently. Test a saved run that crosses each limit. Compare ordered edges after removal and replacement of both endpoints.
