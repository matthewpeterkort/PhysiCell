# Working on PhysiCell

Read [engine ownership](docs/engine-architecture.md#where-to-change-the-code) and the relevant project skills before editing. After a clone or branch switch, run `git submodule update --init --recursive` for the pinned upstream skills.

- Use [mechanistic modeling](.agents/skills/mechanistic-modeling/SKILL.md) for study design and inputs. Keep units, uncertainty and provenance with editable inputs. Compare with study measurements or fit parameters only when requested.
- Use [engine design](.agents/skills/design-engine-features/SKILL.md) before simulator work and again during review. Reusable C++ types own state changes, conserved quantities and shared budgets. Schedulers order the work. Use [modern C++](.agents/skills/modern-cpp/SKILL.md) for C++ and [Nsight](.agents/skills/nsight-port-cpu-to-gpu/SKILL.md) for porting and profiling.
- For simulation fixes, use [physicell-reality](.agents/skills/physicell-reality/SKILL.md). Trace the first divergence in saved outputs. Check units, balances and observation methods. Test the fix in the original scenario with matched controls. Label missing evidence and unresolved differences.

## Fast iteration

Explore freely in ignored `build/` directories. Batch coupled changes and reuse compiled binaries for input changes. Keep useful Python APIs, data preparation, measurements and independent checks. Move proven simulation behavior into C++. Remove obsolete probes and generated runs before shipping. Use Git for old versions.

## Checks

Run `make lint` with the test dependencies installed. Choose the smallest behavioral check that covers the change. A file move can be verified by comparing resolved settings. For a changed mechanism, check both input paths, two settings, invalid and disabled cases, and downstream effects. Include lifecycle and numerical checks where relevant.

| Rule | Enforcement |
| --- | --- |
| Use one config per experiment, share test inputs under `tests/fixtures/` and keep kinetics editable. | [Experiment lint](scripts/check_experiments.py) and [override tests](tests/python/tools/test_study_config.py) |
| Share accepted settings between Python and C++ and reject unknown controls. | [Schema checks](tests/python/tools/test_config_schema.py), [generated fields](scripts/generate_config_fields.py) and [CLI validation](tests/python/integration/test_validation.py) |
| Keep mechanisms independent of orchestration and GPU vendor code. | [Include checks](scripts/check_boundaries.py) and [GPU boundaries](tests/python/tools/test_gpu_boundaries.py) |
