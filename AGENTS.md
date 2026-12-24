# Repository skills

Use [mechanistic-modeling](.agents/skills/mechanistic-modeling/SKILL.md) for biological model design and study inputs. Treat a paper as a source of interventions, mechanisms, and readouts. Verify that researchers can vary each critical input and observe its effect. An unknown rate can stay unknown in the study while a labeled numerical example exercises the mechanism.

For any simulator feature or engine review, read [design-engine-features](.agents/skills/design-engine-features/SKILL.md) before editing model inputs, resident state, kernels, lifecycle or output. Follow it again when reviewing the diff. Give each stateful feature a named type that owns its transitions. Keep shared phases focused on ordering. After a resume or compaction, read the file directly if its guidance is missing from context.

The engine enforces conservation and shared resource budgets. Model authors choose the mechanisms and supply explicit fields, rates, thresholds, yields, and couplings with units. Keep example values out of engine defaults. A numerical test shows that the simulator follows its inputs. It cannot establish biological validity.

For a requested simulation fix, follow [physicell-reality](.agents/skills/physicell-reality/SKILL.md) through implementation and verification in the original scenario. Check every requested outcome, its controls and affected downstream behavior. Reopen failures exposed by integration and continue until the checks pass or a specific blocker remains. Keep plan-only requests scoped to the plan. Compare with study measurements only when the user asks. Fitting parameters requires a separate explicit request.

When a simulation disagrees with an experiment, locate the first divergence and estimate how large a correction the result needs. Check the observation method, units and material balances. Use primary research to connect the intervention to the mechanism and measurable outcomes. If the current model cannot span the gap, replace the inadequate assumptions together. Trace the new mechanism through its downstream measurements. Use matched controls to separate its effects from parameter changes.

## Model configuration

Researchers must be able to change biology and assay assumptions without editing source or rebuilding. Give each mechanism an explicit configuration path in direct YAML and the Python API. Keep rates, initial pools, capacities, thresholds, couplings, schedules and readout assumptions in editable model or study inputs with units and provenance. This includes synthetic examples and values borrowed from other systems. Never hide these choices in a kernel, parser fallback, setup routine or study builder. Keep mathematical identities, unit conversions, numerical algorithms and conservation checks in code.

| Rule | Enforcement |
| --- | --- |
| Study builders read biological values from configuration and preserve explicit overrides. | [Host CI](.github/workflows/ci.yml) runs the [kinetic input and override checks](tests/python/tools/test_study_config.py) and [plating tests](tests/python/tools/test_gross_plating.py). Extend the check for new input families. |
| Each new control reaches the actual update through both input paths. | Exercise two distinct settings with the same executable. Check a downstream observable, an invalid input and the disabled case. Use [native YAML checks](tests/python/integration/test_validation.py) and [production behavior tests](tests/python/integration/test_intracellular_chemistry_run.py) as examples. |

## Experiment cleanup

- Use Python to explore mechanisms and tune inputs. Keep temporary scripts, sweeps and generated runs in an ignored work directory. Delete them when the investigation is done.
- Move validated simulation behavior into reusable C++ types and test it through the engine. Keep Python for reusable tooling, measurement and independent checks. Remove the prototype once the engine passes the same checks.
- Keep one complete, editable experiment config per study. Put shared inputs, named controls and variants together. Use Git history for earlier versions. Apply the same rule to test fixtures.
- Before handoff, rerun the documented experiment from the tracked files and its declared data sources. Remove obsolete configs, scripts and generated output from the change. Preserve the evidence needed to verify the result.

## Upstream skills

Project skills live under [`.agents/skills`](.agents/skills).

Run `git submodule update --init --recursive` after cloning or switching branches to check out the revisions pinned under `.agents/upstream`.

- For C++ implementation, modernization, and review, read [modern-cpp](.agents/skills/modern-cpp/SKILL.md). [Upstream revision](https://github.com/trailofbits/skills/tree/c8b882174a4a67ef0ff56ea9eb1f02fd62e764e5/plugins/modern-cpp/skills/modern-cpp)
- For application-wide GPU porting and Nsight Systems profiling, read [nsight-port-cpu-to-gpu](.agents/skills/nsight-port-cpu-to-gpu/SKILL.md). [Upstream revision](https://github.com/NVIDIA/skills/tree/626c9593352f068759a77201ac3f3ea8c31a8098/skills/nsight-port-cpu-to-gpu)

## Source layout

Use [Where to change the code](docs/engine-architecture.md#where-to-change-the-code) to locate model configuration, cell behavior, field updates, CUDA scheduling, and extension hooks.

## Fast iteration

- Start an assay investigation with the saved outputs and plots. Identify the first divergence in time and the intermediate event or pool that could explain it. Share the updated comparison as soon as it is available.
- For a large discrepancy, use saved outputs, dimensional analysis, and independent calculations to rule out explanations that cannot account for its size or direction. Make the complete change across interacting mechanisms, inputs, and readouts before spending a cluster allocation on it. A small test can verify a large change.
- Choose the smallest representative experiment that can change the next decision. Batch the candidate and its controls with the same seeds and unrelated inputs. A single batch can remove each component in turn to identify what matters. Never edit observations or predictions to make a comparison agree.
- Reserve full ensembles, refinement sweeps, and broad regressions for a credible candidate or a specific question that needs that scale. Check numerical convergence before claiming reproduction. If fitting is authorized, separate calibration from evaluation and preserve the original comparison.
- Reuse the built CLI or native Python extension for Python, YAML, and input data edits. Run the relevant check directly. These changes do not require a native rebuild.
- When a native change needs verification, build incrementally in the existing directory for that backend and precision. Keep compiler flags stable and reuse the installed Kokkos libraries and local SYCL kernel cache. Build the CLI or Python extension required by the check.
- Batch related native edits in one build. Reuse that executable for parameter search and controls. Check additional supported backends at handoff when relevant and available within the user's compute constraints.

## Verification

Choose the smallest test that reaches the behavior in question.

| Question | Verification |
| --- | --- |
| Does a molecular equation or event work in isolation? | Run `make check-molecular` locally for intracellular chemistry, replication, and apoptosis. The host `make check` suite runs the same binary in CI. |
| Does the engine consume the event and update cell fate? | Run the smallest existing integration case that exercises the transition, including a disabled control. Use a CPU backend when it exercises the same path. |
| Does an effect depend on population scale, spatial coupling, or a specific device? | Use a representative run at the scale or on the backend the question requires. |

Check the affected inputs through Python and direct YAML. For interacting mechanisms, trace one change through the cell and the shared field, check the resource balance and confirm the disabled case. Report what was tested, any gaps, and any input migration that changes older runs.
