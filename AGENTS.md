# Repository skills

For any simulator feature or engine review, read [design-engine-features](.agents/skills/design-engine-features/SKILL.md) before editing model inputs, resident state, kernels, lifecycle or output. Follow it again when reviewing the diff. Give each stateful feature a named type that owns its transitions. Keep shared phases focused on ordering. After a resume or compaction, read the file directly if its guidance is missing from context.

For biological mechanisms, fits and disagreements with experiments, use [calibrate-biology](.agents/skills/calibrate-biology/SKILL.md). Resume from the current feature-map row, latest result and active goal. Prefer implementing established processes and testing them together. Track implementation, calibration and predictive validation separately. A failed rate transfer limits the parameter claim. It does not invalidate a published equation. Keep uncertain rates explicit and preserve failed forecasts.

Before moving to another feature, run the coupled benchmark with all compatible mechanisms in the same system enabled, then isolate consequential interactions. Compare a standalone Python reference and the native simulator on the same inputs. Report changes to other readouts, budgets and restart behavior. Keep the integrated run reproducible and expand it as mechanisms are added.

For paper downloads and temporary analysis, use a project-relative directory under `output/tumor-biology/` so unattended OpenCode runs stay inside the workspace. Set connection and total timeouts, verify the file type, and move to a different source or test if retrieval fails.

To make the following upstream skills available after cloning or switching branches, run `git submodule update --init --recursive`. Each submodule checks out the revision pinned by PhysiCell.

- For C++ implementation, modernization, and review, read [Trail of Bits' modern-cpp skill](.claude/skills/modern-cpp/plugins/modern-cpp/skills/modern-cpp/SKILL.md). [Upstream revision](https://github.com/trailofbits/skills/tree/c8b882174a4a67ef0ff56ea9eb1f02fd62e764e5/plugins/modern-cpp/skills/modern-cpp)
- For application-wide GPU porting and Nsight Systems profiling, read [NVIDIA's nsight-port-cpu-to-gpu skill](.claude/skills/nsight-port-cpu-to-gpu/skills/nsight-port-cpu-to-gpu/SKILL.md). [Upstream revision](https://github.com/NVIDIA/skills/tree/626c9593352f068759a77201ac3f3ea8c31a8098/skills/nsight-port-cpu-to-gpu)

## Source layout

Use [Where to change the code](docs/engine-architecture.md#where-to-change-the-code) to locate model configuration, cell behavior, field updates, CUDA scheduling, and extension hooks.

## Fast iteration

- Prototype biological equations and fit parameters in standalone Python. Run the smallest assay comparison that can inform the next change.
- Reuse the built CLI or native Python extension for Python, YAML, and input data edits. Run the relevant check directly. These changes do not require a native rebuild.
- When a native change needs verification, build incrementally in the existing directory for that backend and precision. Keep compiler flags stable and reuse the installed Kokkos libraries and local SYCL kernel cache. Build the CLI or Python extension required by the check.
- Batch related native edits and run the targeted check on one backend first. Build the second backend and run broader regressions before handing off the native changes for review.

## Evidence for biological models

- Cite sources when choosing a biological mechanism, equation, parameter, or validation target. Record the decision and the relevant figure, table, or dataset beside the implementation or example so future changes can be traced.
- Seek independent quantitative studies before adding or calibrating a mechanism. Record the human tissue or cell line, assay conditions, units, and whether each parameter was measured, fitted, or assumed. Use other systems as evidence for mechanisms and label any parameter transferred across systems.
- Identify which parameters the available observables can constrain. Use the simplest established mechanism that accounts for those observations and state the assumptions for quantities the data cannot resolve.
- Identify calibration and validation data before fitting. Prefer an independent experiment and label a held-out condition from the same study as such. Report numerical and restart tests separately from comparisons with biological measurements.
