# Engineering TODO

Open engine and validation work.

## CI

- [ ] Measure cold and warm CI time after consolidating the build jobs. Evaluate a docs-only path that still checks links and Markdown.

## GPU performance and capacity

- [ ] Benchmark representative growing populations across device counts and precisions with realistic snapshot schedules. Record peak GPU and pinned host memory, startup and step times, snapshot costs, peer traffic, and run-to-run variation.
- [ ] Use profiling to decide whether sharing geometry across threads or reusing voxel ranges reduces memory traffic. Verify contacts, force, pressure, field mass, and event order.
- [ ] Reduce automatic adhesion memory use when a representative workload shows pressure. Skip detachment scratch when no configured type can detach. Evaluate a more compact spring layout if the resident table limits capacity. [Spring allocation](../src/simulation/population/setup.cpp)
- [ ] Profile mixed attack and ingestion workloads before extending the batched attack path. Preserve the order in which ingestion and fusion remove cells and invalidate attacks.
- [ ] Validate live populations beyond the 32-bit slot range on hardware with enough memory. Check movement, division, removal, sorting, and peer transfers. Extend voxel indices, contact offsets, and snapshot dimensions where they limit scale.

## Model extensions

- [ ] Use a second model to identify which compiled behaviors belong in shared rules. Compare competing contact claims with upstream while varying IDs and storage order independently.
- [ ] Evaluate a Boolean network and an ODE solver in a mixed population. Compare reference trajectories, state size, and behavior across division and death.

## Distributed GPUs

- [ ] Run a single simulation across GPUs on multiple hosts.
