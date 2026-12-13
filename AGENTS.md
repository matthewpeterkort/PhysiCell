# Repository skills

To make the repository skills available after cloning or switching branches, run `git submodule update --init --recursive`. Each submodule checks out an upstream repository at the revision pinned by PhysiCell.

- For C++ implementation, modernization, and review, read [Trail of Bits' modern-cpp skill](.claude/skills/modern-cpp/plugins/modern-cpp/skills/modern-cpp/SKILL.md). [Upstream revision](https://github.com/trailofbits/skills/tree/c8b882174a4a67ef0ff56ea9eb1f02fd62e764e5/plugins/modern-cpp/skills/modern-cpp)
- For application-wide GPU porting and Nsight Systems profiling, read [NVIDIA's nsight-port-cpu-to-gpu skill](.claude/skills/nsight-port-cpu-to-gpu/skills/nsight-port-cpu-to-gpu/SKILL.md). [Upstream revision](https://github.com/NVIDIA/skills/tree/626c9593352f068759a77201ac3f3ea8c31a8098/skills/nsight-port-cpu-to-gpu)

## Source layout

Use [Where to change the code](docs/engine-architecture.md#where-to-change-the-code) to locate model configuration, cell behavior, field updates, CUDA scheduling, and extension hooks.
