# PhysiCell task contract

This Kokkos/GPU PhysiCell fork reproduces wet-lab experiments. Follow this contract on every task. A later user instruction can change the goal, paths, or size cap for that task.

## Task rules

1. Do one goal: the goal in the current issue, pull request, or user request.
2. Edit only the paths that task lists. If it lists none, choose the smallest set that can finish the goal and name those paths before editing.
3. Keep the change within about 400 lines and 15 files unless the task raises that cap.
4. If the work needs another goal, extra paths, or a larger diff, stop and report the extra work. Do not follow that dependency in this task.
5. Put plans, audits, progress notes, and design write-ups in the GitHub issue. Do not commit them.
6. Read a project skill only when this task matches it. Do not load every skill up front.

A status question such as why, what remains, or where things stand does not widen the task.

## Skills on demand

- [mechanistic-modeling](.agents/skills/mechanistic-modeling/SKILL.md): biological model choices and study inputs
- [design-engine-features](.agents/skills/design-engine-features/SKILL.md): engine changes to inputs, kernels, resident state, lifecycle, snapshots, or restart
- [modern-cpp](.agents/skills/modern-cpp/SKILL.md): C++ implementation or review
- [nsight-port-cpu-to-gpu](.agents/skills/nsight-port-cpu-to-gpu/SKILL.md): GPU porting or Nsight profiling
- [eda-simulation](.agents/skills/eda-simulation/SKILL.md): an explicit request to compare a simulation with measurements
- [physicell-reality](.agents/skills/physicell-reality/SKILL.md): only when the task explicitly asks for a full assay audit

Ordinary fixes stay inside this contract. After a clone or branch switch, run `git submodule update --init --recursive` before using the upstream C++ or Nsight skills.

## Repo facts

- Build the simulator with `make -j4` (CUDA) or `make -j4 BACKEND=sycl`. Install Python with `python -m pip install -e '.[test]'`.
- `src/simulation` owns cell, field, and timestep behavior. `src/io` owns readers and file formats. `src/gpu` owns backend operations and compiles without simulation headers. `python/` is the package, `tests/` holds checks and fixtures, and `examples/` holds models. See [where to change the code](docs/engine-architecture.md#where-to-change-the-code).
- Use minutes, microns, and concentrations in mM, µM, or nM. Keep rates, thresholds, and couplings in editable inputs with units. Keep example values out of engine defaults.
- Compare with study measurements or fit parameters only when the task asks.

## Fast iteration

Explore in ignored `build/` directories. Reuse compiled binaries for input-only changes. Keep useful Python APIs, data preparation, measurements, and independent checks. Move proven simulation behavior into C++. Remove obsolete probes and generated runs before shipping.

## Done

The task is done when the goal is met inside the allowed paths and the checks that cover the change have passed:

```sh
make lint
make check-boundaries
make -j4 check
python -m pytest -m 'not gpu' --ignore=tests/python/integration/test_validation.py
```

Run the smallest subset that covers the change. GPU tests (`make check-gpu`, `sbatch scripts/arc/check_gpu.sbatch`) run separately on the owner's cluster. A missing GPU is not a reason to expand the task.

Report what changed, which checks ran, and any out-of-scope dependency you stopped on.
