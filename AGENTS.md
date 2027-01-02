# PhysiCell development

- [Documentation index](README.md#documentation) for model authoring and examples.
- [Engine map](docs/engine-architecture.md#where-to-change-the-code) and [extension contracts](docs/engine-architecture.md#extending-the-contracts) for owners, lifecycle, snapshots and PC diagnostics.
- [Configuration schemas](src/schema/README.md) for input changes and binding generation.
- [Contributing](docs/CONTRIBUTING.md#development-setup) and [validation](docs/validation.md) for builds and checks. Run `make lint` for repository checks.

## Skills

- Use [design-engine-features](.agents/skills/design-engine-features/SKILL.md) before editing or reviewing the simulator and again when reviewing the diff.
- Use [modern-cpp](.agents/skills/modern-cpp/plugins/modern-cpp/skills/modern-cpp/SKILL.md) for C++ changes and review.
- Use [nsight-port-cpu-to-gpu](.agents/skills/nsight-port-cpu-to-gpu/skills/nsight-port-cpu-to-gpu/SKILL.md) for application-wide GPU porting and Nsight Systems profiling.

Initialize missing skill submodules with `git submodule update --init --recursive`.

Model authors decide the biological inputs and where they apply. Fit parameters or compare with studies only on request. Numerical checks verify simulator behavior. Biological validity requires separate evidence. Preserve complete imported rows during shared seeding.

## Fast iteration

Reuse the built CLI or extension for input-only changes. For native changes, build incrementally with the existing backend, precision and caches. Run targeted checks on one backend, then check the second backend and broader regressions before review. Report verification gaps and input migrations that change older runs.

## ARC study tooling

| Rule | Enforcement |
| --- | --- |
| Wake the paper manager once per evidence snapshot. A paper-wide wait requires external evidence. Unsupported verification and exhausted hypotheses leave replanning open. | [Idle recovery](tools/arc/openclaw/study-tools/resume-goal.py) and [ARC recovery regressions](tests/python/tools/test_arc_checkpoint.py) |
| Reject computation-only evidence at simulation admission and review. Keep its original paper criterion. | [Simulation spec gate](tools/arc/openclaw/study-tools/decision_evidence.py) and [Table 2 regression](tests/python/tools/test_arc_evidence.py) |
