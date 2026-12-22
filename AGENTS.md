# Repository skills

Use [mechanistic-modeling](.agents/skills/mechanistic-modeling/SKILL.md) for biological model design and study inputs. Treat a paper as a source of interventions, mechanisms, and readouts. Verify that researchers can vary each critical input and observe its effect. An unknown rate can stay unknown in the study while a labeled numerical example exercises the mechanism.

For any simulator feature or engine review, read [design-engine-features](.agents/skills/design-engine-features/SKILL.md) before editing model inputs, resident state, kernels, lifecycle or output. Follow it again when reviewing the diff. Give each stateful feature a named type that owns its transitions. Keep shared phases focused on ordering. After a resume or compaction, read the file directly if its guidance is missing from context.

The engine enforces conservation and shared resource budgets. Model authors choose the mechanisms and supply explicit fields, rates, thresholds, yields, and couplings with units. Keep example values out of engine defaults. A numerical test shows that the simulator follows its inputs. It cannot establish biological validity.

For a requested simulation fix, follow [physicell-reality](.agents/skills/physicell-reality/SKILL.md) through implementation and verification in the original scenario. Check every requested outcome, its controls and affected downstream behavior. Reopen failures exposed by integration and continue until the checks pass or a specific blocker remains. Keep plan-only requests scoped to the plan. Compare with study measurements only when the user asks. Fitting parameters requires a separate explicit request.

When a simulation disagrees with an experiment, ask why before changing any rates. Use [physicell-reality](.agents/skills/physicell-reality/SKILL.md) to trace the first differing event. Check the observation method, numerical convergence and material balances. Use primary research to connect a causal intervention to a measurable intermediate, the engine transition and the outcome. Test competing explanations with matched controls at fixed kinetics. Distinguish a simulator defect, a mechanism the engine cannot express, a missing connection in the study profile and a missing measurement. State what evidence would separate the remaining explanations.

## Model configuration

Researchers must be able to change biology and assay assumptions without editing source or rebuilding. Give each mechanism an explicit configuration path in direct YAML and the Python API. Keep rates, initial pools, capacities, thresholds, couplings, schedules and readout assumptions in editable model or study inputs with units and provenance. This includes synthetic examples and values borrowed from other systems. Never hide these choices in a kernel, parser fallback, setup routine or study builder. Keep mathematical identities, unit conversions, numerical algorithms and conservation checks in code.

| Rule | Enforcement |
| --- | --- |
| Study builders read biological values from configuration and preserve explicit overrides. | [Host CI](.github/workflows/ci.yml) runs the [kinetic input and override checks](tests/python/tools/test_study_config.py) and [plating tests](tests/python/tools/test_gross_plating.py). Extend the check for new input families. |
| Each new control reaches the actual update through both input paths. | Exercise two distinct settings with the same executable. Check a downstream observable, an invalid input and the disabled case. Use [native YAML checks](tests/python/integration/test_validation.py) and [production behavior tests](tests/python/integration/test_intracellular_chemistry_run.py) as examples. |

## Upstream skills

To make the following upstream skills available after cloning or switching branches, run `git submodule update --init --recursive`. Each submodule checks out the revision pinned by PhysiCell.

- For C++ implementation, modernization, and review, read [Trail of Bits' modern-cpp skill](.claude/skills/modern-cpp/plugins/modern-cpp/skills/modern-cpp/SKILL.md). [Upstream revision](https://github.com/trailofbits/skills/tree/c8b882174a4a67ef0ff56ea9eb1f02fd62e764e5/plugins/modern-cpp/skills/modern-cpp)
- For application-wide GPU porting and Nsight Systems profiling, read [NVIDIA's nsight-port-cpu-to-gpu skill](.claude/skills/nsight-port-cpu-to-gpu/skills/nsight-port-cpu-to-gpu/SKILL.md). [Upstream revision](https://github.com/NVIDIA/skills/tree/626c9593352f068759a77201ac3f3ea8c31a8098/skills/nsight-port-cpu-to-gpu)

## Source layout

Use [Where to change the code](docs/engine-architecture.md#where-to-change-the-code) to locate model configuration, cell behavior, field updates, CUDA scheduling, and extension hooks.

## Fast iteration

- Start an assay investigation with the saved outputs and plots. Identify the first divergence in time and the intermediate event or pool that could explain it. Share the updated comparison as soon as it is available.
- Use small temporary Python scripts to construct and run matched input variants on the existing executable. Keep the seed and unrelated inputs fixed. Disable or restore a mechanism, change the timing of a physical intervention, or compare a published alternative. Plot the result against the reference and inspect the intermediate signal before choosing the next control. Never edit measured observations or predictions to make a comparison agree.
- Escalate from a lifetime or a reduced well to larger runs when the discrepancy depends on scale. When a pair of distinct physical interventions yields the same result because the engine cannot express one of them, implement the missing distinction and reproduce that pair before widening the run. Use numerical tests to verify the mechanism and return promptly to the assay-level diagnostic.
- Use a small independent Python calculation to check changes to equations.
- Reuse the built CLI or native Python extension for Python, YAML, and input data edits. Run the relevant check directly. These changes do not require a native rebuild.
- When a native change needs verification, build incrementally in the existing directory for that backend and precision. Keep compiler flags stable and reuse the installed Kokkos libraries and local SYCL kernel cache. Build the CLI or Python extension required by the check.
- Batch related native edits and run the targeted check on one backend first. Build the second backend and run broader regressions before handing off the native changes for review.

## Verification

Choose the smallest test that reaches the behavior in question.

| Question | Verification |
| --- | --- |
| Does a molecular equation or event work in isolation? | Run `make check-molecular` locally for intracellular chemistry, replication, and apoptosis. The host `make check` suite runs the same binary in CI. |
| Does the engine consume the event and update cell fate? | Run the smallest existing integration case that exercises the transition, including a disabled control. Use a CPU backend when it exercises the same path. |
| Does an effect depend on population scale, spatial coupling, or a specific device? | Use a representative run at the scale or on the backend the question requires. |

Check the affected inputs through Python and direct YAML. For interacting mechanisms, trace one change through the cell and the shared field, check the resource balance and confirm the disabled case. Report what was tested, any gaps, and any input migration that changes older runs.
