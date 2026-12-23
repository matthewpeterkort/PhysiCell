# Core design probes

Track engine changes, scientific validation and the checks each stage must pass before scaling up.

## CI follow-ups

- [ ] Compare cold and warm runner minutes and time to the last required check after consolidation.
- [ ] Evaluate a lightweight path for docs-only edits that still checks broken links and Markdown.

## Reduce GPU memory traffic

- [ ] Compare device counts and precision on a representative growing model with realistic saves. Record peak VRAM, startup, step times, snapshot costs and run-to-run spread before publishing GPU selection guidance.
- [ ] If profiling warrants it, test sharing geometry within a warp or block and reusing unchanged voxel ranges. Include packing, invalidation and peak memory. Verify contacts, force and pressure, field mass, event order and [population observables](validation.md#reproduce-the-large-population-check).
- [ ] Reduce GPU memory for automatic adhesion. With 32-bit slot indices and a spring budget of 12, one billion allocated cell slots reserve 52 GB for spring counts and neighbors, plus 48 GB for detachment candidates. Allocate detachment scratch only when a configured type can detach. Evaluate a more compact spring layout if the resident table limits capacity. [Current spring allocation](../src/simulation/population/setup.cpp)

  Both Figure 4 models skip automatic adhesion because all attachment rates are zero. Defer this work until a representative adhesion workload shows memory pressure or a bottleneck in the serial spring commit. Compare peak GPU memory and mechanics step time. Check that spring edits preserve attachment limits, event order, and checkpoint replay. Gathering attachment proposals during mechanics could trade a second neighbor walk for more scratch storage. Evaluate that tradeoff on the same workload. [Figure 4 reproduction](../examples/tumor_immune_extended/README.md) · [Spring commit](../src/simulation/population/mechanics/springs/links.h)

## Glioblastoma validation

- [x] Implement fixed field boundaries, scheduled doses, and the [compiled glioblastoma extension](engine-architecture.md#compiled-model-extensions). Check dosing, restart with attachments, and peer execution.
- [x] [Reconstruct the PBT025 marker layout](../examples/glioblastoma/README.md#reconstruct-the-mixed-tissue). Compare simultaneous and sequential dosing and a spatial control across [ten seeds](../examples/glioblastoma/results/pbt025.csv). Check early CPU and CUDA behavior on identical inputs.
- [ ] Obtain the original continuous marker levels, tissue coordinates, and injection positions and order for PBT025. Record input hashes. Verify the detachment cutoff used in the published run. PBT018 and PBT030 need their own inputs and schedules.
- [ ] Before a full 21-day matched CPU and CUDA comparison, define seed counts and acceptable differences using CPU variability and the resolution needed for each endpoint. Compare marker-specific survival, viable counts, infiltration, attachment, and killing over time. Investigate the [early difference in death counts](glioblastoma-validation.md#cpu-and-cuda-checks).
- [ ] Before scaling treatment runs, measure growth headroom on a separate model with division enabled. Track peak device and pinned host memory, bytes per cell and link, insertion and reindexing costs, transfers, and output waits. Profile field boundaries and peer traffic separately.
- [ ] Measure the cost of disabled features on the [large fixed fixture](validation.md#reproduce-the-large-population-check) and [growth cases](../tests/python/storage_cases.py). Compare allocations and kernel launches. Alternate at least five matched runs per build with the same save settings. Investigate median regressions over 2% in the loop or 3% in process time.

## Custom user behavior

- [ ] Use a second model to evaluate which compiled behaviors should become shared rules. Compare authoring and build requirements before expanding the API.
- [ ] Test competing claims with the same geometry and cell types while permuting IDs and slots independently. Compare event eligibility and winner distributions with upstream for each proposed extension.

## Flat-well cancer assays

- [ ] [Complete cellular variation, damage tolerance, fork protection, senescence and inherited expression](flat-well-stress-response-plan.md) with matched controls and a stopping rule for further engine work.
- [x] [Resolve replicate inputs, medium recipes, protein turnover and field-specific observations for the AU565 well](au565-gemcitabine-audit.md#implementation-order-and-acceptance-checks).
- [ ] [Separate the untreated G1 discrepancy from the response to gemcitabine](au565-daughter-state-audit.md#remaining-mechanisms-and-how-to-distinguish-them).
- [ ] [Connect the well protocol, independently sourced cell and drug inputs, and mechanistic cell fate](well-drug-response-plan.md).
- [ ] [Build configurable flat-well cancer assays](au565-gemcitabine.md) with
  reusable exposure schedules, intracellular kinetics, replication, and
  observation inputs. Use the OHSU AU565 gemcitabine experiment as the first
  reference, then verify reuse with a different cell profile and compound.
- [ ] [Close the well mechanism gaps](flat-well-assay-plan.md#execution-order).
  Start with untreated counts, exchange losses and material balances (W0).
  Track plate mechanics, exposure, cellular response and reuse in W1–W12.

## Intracellular models

- [x] [Support larger chemistry profiles with bounded scratch storage](protein-synthesis-plan.md#p0-fit-the-combined-chemistry-profile).
- [x] [Balance ATP recharge, maintenance and competing demands under multiple shortages](protein-synthesis-plan.md#p1a-let-metabolism-power-the-cell).
- [x] [Regulate shared translation capacity, mature proteins and recycle residues](protein-synthesis-plan.md#p1b-allocate-cell-wide-translation-capacity-and-material).
- [x] [Connect structural protein to cell growth and maintenance deficits to recovery](protein-synthesis-plan.md#p1c-connect-protein-production-to-growth-and-recovery).
- [x] [Expose the controls and material balances in Python and study files](protein-synthesis-plan.md#p2-expose-the-same-model-through-python-and-study-files).
- [x] [Charge regulated protein production to shared resources](protein-synthesis-plan.md#p3a-charge-regulated-protein-production-to-the-shared-budget).
- [x] [Replenish nucleotide precursors and energy carriers](protein-synthesis-plan.md#p3b-replenish-precursors-and-energy-carriers).
- [x] [Verify replenishment across generations](protein-study.md#follow-daughters-through-replication) with a G1 founder, matched depletion and a restart before daughter division.
- [ ] [Generalize intracellular chemistry](intracellular-chemistry-plan.md)
  with internal-only pools, configurable reaction kinetics, and verified
  coupling to existing membrane exchange.
- [ ] [Implement replication, checkpoints, and cell fate](replication-implementation-plan.md)
  with verified coupling to intracellular pools, cell transitions, and
  experimental observations.
- [ ] Run one small Boolean network and one small ODE in a mixed population. Give each model type its own state layout and allocate state only for cells that use it. Measure the resulting bytes per participating cell and step time. Include [optional columns, geometry and scratch](engine-architecture.md#how-storage-is-chosen) in the total.
- [ ] Check each solver against a reference trajectory. Exercise inheritance at division, cleanup at death, and state transfer when a cell moves between owners.

## Multi-GPU

- [x] [Compare complete snapshots](../tests/python/integration/test_multi_gpu.py) with one and two devices. Exercise transport across a memory boundary, springs, contested ingestion, division, removal, and cells crossing in both directions.
- [x] [Scale a single simulation](engine-architecture.md#one-simulation-across-gpus) across peer-connected GPUs on one host. Check population, field and cell fingerprints on the fixed workload.
- [ ] Profile peer traffic by phase on large, nonuniform, growing populations. Keep position, event, and graph checks when changing spatial ownership. Check whether an extra GPU saves enough elapsed time to justify its use.
- [ ] Profile the ordered commit on a large tumor–immune run that combines attacks and ingestion. Attack-only models batch damage by target. Extending that path to mixed interactions requires preserving the order in which ingestion and fusion remove cells and invalidate attacks.

### One simulation across the cluster

The goal is to split a single simulation across ARC hosts. Each GPU would own a region and exchange boundary data over InfiniBand. The current [multi-GPU engine](engine-architecture.md#one-simulation-across-gpus) shares memory on one host and requires native peer atomics between every selected pair.

The planning scenario assumes 16 A100s on two hosts at 200 Gbit/s per host and 96 A40s on 12 hosts at 100 Gbit/s per host. Confirm the available nodes, GPU topology, and sustained bandwidth before sizing a run.

**Use a single GPU type per run initially.** Measure compute separately from snapshot capture, CPU formatting and local disk writes. Use a growing model before assigning production weights.

- Size each block using the [resident layout](engine-architecture.md#how-storage-is-chosen), the peak live population, space for daughters, the field, contacts, sorting, ghosts and checkpoint buffers. Account for the CUDA context per device.
- Measure boundary bytes and wait time by phase. A first lower bound for one host is external bytes per step divided by its measured usable link bandwidth. Include field sweeps, returning migrants and ghost refreshes.
- Measure time spent waiting for the slowest rank. Rebalance only when the expected savings before the next checkpoint exceed migration cost.
- Estimate simulated hours per wall hour from measured single-host rates and scaling efficiency. Reconsider mixed GPU types when the slower pool is within about threefold on a matched compute workload.

#### Stage 0. Independent simulations

- [ ] Wrap `Model.simulate()` in a Ray task with `num_gpus=1`, one run per card. Write to node-local scratch and copy completed snapshot directories to shared storage as a unit.
- [ ] Add a resumable seed and parameter sweep driver (`scripts/ray_sweep.py`). Use Ray Tune for calibration. Report simulated hours per GPU-hour and the failure rate per node.

#### Stage 1. Checkpoint and restart

- [x] Expose [`Simulation::advance`, `checkpoint` and `restore`](../src/engine/run.h). Save the phase clocks, random epochs and next ID. Compare the [frames after restart](../tests/python/integration/test_checkpoint.py) byte for byte with an uninterrupted run.
- [x] [Widen stable IDs to 64 bits](../src/simulation/cell.h) and store [exact integer IDs](../src/output/snapshot_ids.cpp) alongside snapshot matrices.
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

- [x] Verify [bursts, compaction, empty populations and a short allocation](../tests/python/integration/test_column_storage.py) with partial GPU backing. Run `make check-gpu-memcheck` when changing cell indexing. Check the last occupied slot, the old removal tail and the next sort after contraction.
- [x] Exercise growth and contraction near the memory limit. Track the maximum occupied rows, pinned host bytes and scratch. Preserve pending contact and snapshot reads when returning pages.
- [x] Exercise [regrowth after contraction](../tests/python/integration/test_column_storage.py) and verify that reused rows produce the same snapshots.
- [x] [Check slot and ID exhaustion](../tests/cpp/test_population_limits.cpp) across the old signed limit and up to the reserved missing-ID value. Verify that capacity exhaustion leaves the allocation counters unchanged.
- [ ] Extend contact offsets, per-voxel indexes and snapshot dimensions independently. Test a saved run that crosses each limit. Compare ordered edges after removal and replacement of both endpoints.
