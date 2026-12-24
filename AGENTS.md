# Working on PhysiCell

This Kokkos/GPU PhysiCell fork reproduces wet-lab experiments. Read a project skill only when the task calls for it, instead of loading every skill up front. After a clone or branch switch, run `git submodule update --init --recursive` for the pinned upstream skills.

- [mechanistic-modeling](.agents/skills/mechanistic-modeling/SKILL.md): study design and inputs. Keep units, uncertainty and provenance with editable inputs. Compare with study measurements or fit parameters only when requested.
- [design-engine-features](.agents/skills/design-engine-features/SKILL.md): simulator work and review. Reusable C++ types own state changes, conserved quantities and shared budgets. Schedulers order the work. Use [modern C++](.agents/skills/modern-cpp/SKILL.md) for C++ and [Nsight](.agents/skills/nsight-port-cpu-to-gpu/SKILL.md) for porting and profiling.
- [physicell-reality](.agents/skills/physicell-reality/SKILL.md): only when the task explicitly asks for a full assay audit.

## Repo facts

- Build the simulator with `make -j4` (CUDA) or `make -j4 BACKEND=sycl`. Install Python with `python -m pip install -e '.[test]'`.
- `src/simulation` owns cell, field, and timestep behavior. `src/io` owns readers and file formats. `src/gpu` owns backend operations and compiles without simulation headers. `python/` is the package, `tests/` holds checks and fixtures, and `examples/` holds models. See [where to change the code](docs/engine-architecture.md#where-to-change-the-code).
- Use minutes, microns, and concentrations in mM, µM, or nM. Keep rates, thresholds, and couplings in editable inputs with units. Keep example values out of engine defaults.

## Fast iteration

Explore freely in ignored `build/` directories. Batch coupled changes and reuse compiled binaries for input changes. Keep useful Python APIs, data preparation, measurements and independent checks. Move proven simulation behavior into C++. Remove obsolete probes and generated runs before shipping. Use Git for old versions.

## Checks

Run `make lint` with the test dependencies installed. Choose the smallest behavioral check that covers the change. Host C++ tests are `make -j4 check`. Boundary checks are `make check-boundaries`. Non-GPU Python tests are `python -m pytest -m 'not gpu' --ignore=tests/python/integration/test_validation.py`. GPU tests run separately on the owner's cluster.

| Rule | Enforcement |
| --- | --- |
| Use one config per experiment, share test inputs under `tests/fixtures/` and keep kinetics editable. | [Experiment lint](scripts/check_experiments.py) and [override tests](tests/python/tools/test_study_config.py) |
| Share accepted settings between Python and C++ and reject unknown controls. | [Schema checks](tests/python/tools/test_config_schema.py), [generated fields](scripts/generate_config_fields.py) and [CLI validation](tests/python/integration/test_validation.py) |
| Keep mechanisms independent of orchestration and GPU vendor code. | [Include checks](scripts/check_boundaries.py) and [GPU boundaries](tests/python/tools/test_gpu_boundaries.py) |
