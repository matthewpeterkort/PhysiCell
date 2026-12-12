# A100 space benchmark evidence

These archived [paired run rows](rolling-11669699.jsonl) cover the 184 B layout with rolling force geometry. See the [current layout and A100 results](../../gpu-space-decisions.md#current-slab-build) for the fixture, medians, and build hash. The remaining evidence below comes from the earlier 232 B cell layout.

ARC job `11668517` used one A100-SXM4-80GB and CUDA 13.0.2. The control is the pushed fused-mechanics build at `3e6ad130615a8030db90efe723afe25092eeae7f`. The candidate is that checkout plus the source files identified by the build hashes below. The CUDA suite and pinned snapshot comparison ran before timing. [Checks and GPU details](checks.txt) · [Build hashes](sha256.txt)

The paired timing rows use `control` for the pushed code and `release` for the candidate. Each row stores the loop time from the simulator, wall time measured around its process, peak Linux RSS from `wait4`, and the largest NVML sample for the process at 100 ms intervals. Start sequence alternates across pairs. [All 28 profiler-free run rows](runs.jsonl)

| Fixture | XML and device capacity |
|---|---|
| Saved | Historical 90M XML, `PHYSICELL_GPU_CELL_CAPACITY=90000000` |
| Dense | Saved XML with each upper domain bound set to `3900` µm, `PHYSICELL_GPU_CELL_CAPACITY=90000000` |
| Default | Saved XML with capacity unset |
| Dormant | Saved XML with each upper domain bound set to `1500` µm, 1M cells per type, and `disable_automated_spring_adhesions` set to `false`. Each type's attachment rate is zero. Capacity is `3000000`. |

The measured revisions load XML. Recover the exact recorded XML with `git show 87edfc2:config/scale_a100_90m.xml`. Build the binaries with the same compiler and architecture flags, then run them on the same GPU with their recorded defaults. The current simulator loads the equivalent [YAML fixture](../../../config/scale_a100_90m.yaml). To compare current code with the full spatial view used in these measurements, set the work-mode override explicitly.

```sh
make -j4 NVCC_FLAGS="-O3 -std=c++20 -arch=sm_80" project_gpu
PHYSICELL_GPU_CELL_CAPACITY=90000000 PHYSICELL_GPU_MECHANICS_WORK=spatial \
  /usr/bin/time -v ./project_gpu config/scale_a100_90m.yaml
```

Run `nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits --loop-ms=100` concurrently and filter to the simulation PID. Alternate the control and candidate five times each on the saved XML and three times each on the other fixtures. The [decision record](../../gpu-space-decisions.md) reports the medians and why each layout was selected.

The separate resource replay captured [GNU time for the candidate](candidate-90m.time) and [GNU time for the control](control-90m.time). Archived command lines shorten the home-directory prefix to `~/`.
