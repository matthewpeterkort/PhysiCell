# PhysiCell CUDA cleanup list (2026-12-12, branch feature/legibility)

Policy:
- The repo advertises nothing it hasn't measured on a representative model. Earlier experiments (the synthetic
  spheroid, static capacity runs, layout studies, upstream comparisons) are removed, not archived. Git keeps them.
- Performance claims return only with the new benchmarks in plan.md (FP32 vs FP64, GPU choice).
- No benchmark data file without a maintained page that cites it.

Coordinate first: another session is working on freeing device pages when whole page batches of cells die out
(uncommitted edits across src/cuda/, tests/ and scripts/, including scripts/benchmark_multi_gpu.py). Let it land
before touching those files. It is also still adding benchmark material to docs/benchmarks/nvlink/. Give it
the policy above first.

## 1. Move test fixtures out of the way, then delete

Tests depend on three files under examples/spheroid/. Move them first, then update the tests:
- examples/spheroid/model.yaml and cells.csv → tests/fixtures/growing/model.yaml and cells.csv.
  Update tests/test_resident_model.py (around line 640) and tests/test_python_bindings.py (around lines 131,
  230 and 257).
- examples/spheroid/lattice.py → scripts/generate_lattice.py. The GPU-choice sweep in plan.md needs it to build
  large growing inputs. Update the import in tests/test_lattice.py and keep its pinned SHA-256 check.
- config/scale_a100_90m.yaml → tests/fixtures/fixed-90m.yaml. Update tests/test_column_storage.py,
  tests/test_multi_gpu.py and tests/test_resident_model.py. It stays a test input, not a published benchmark.

Then delete outright:
- examples/spheroid/ (whole directory: README, notebook, experiment and benchmark drivers, upstream reference
  adapter, validation protocol, recorded results and pilot JSON). examples/ disappears until a representative
  example exists.
- docs/benchmarks/ (whole tree: spheroid/, nvlink/, upstream-cpu/, gpu-space/, including every CSV, JSON, log,
  SVG, patch and script in them).
- docs/scale-benchmark.md, docs/gpu-hillclimb.md, docs/gpu-space-decisions.md.
- REMOVALS.md. Add one sentence to CONTRIBUTING or the architecture page: "Code removed before <commit> can be
  recovered with `git show 3e222d2:<path>`."
- tests/test_resident_model.py:261: the `PHYSICELL_GPU_RESIDENT` pop. Nothing reads it.

Check before deleting: run `git grep -n` for each path to be removed and fix every remaining reference, in docs,
tests, scripts, the Makefile and pyproject.toml.

## 2. Rewrite what remains

After section 1, the docs are README.md, TODO.md, docs/engine-architecture.md and docs/python-bindings.md.
None of them may link to removed material or quote its numbers.

- README.md:
  - Delete "One simulated day", the 82 and 170x figures, and the whole footer link row.
  - Keep: what it is, model support, build and run, how to choose GPUs (`--gpus`, peer access and atomics), and
    links to the user guide and architecture.
  - Replace "See NVLink setup and scaling" and "move selected columns into system RAM" with short statements of
    what the options do. No measurements.
  - Drop "The spheroid example shows a complete model and analysis notebook".
- docs/engine-architecture.md:
  - Remove links to benchmarks/nvlink, benchmarks/spheroid and gpu-space-decisions.
  - Remove job IDs and measured numbers (e.g. the 90M fixture, the A40 diagnostic job 11678270). Keep
    mechanisms and limits.
  - Fold in a short "How storage is chosen" section from gpu-space-decisions.md "Memory placement": the placement
    rules only, no timings.
  - Describe PHYSICELL_REPORT_PHASE_TIMES once.
  - Rewrite "Validation" to list the real suites: test_multi_gpu.py, test_column_storage.py,
    test_population_limits.cpp, `make check-gpu-memcheck`, `make check-multi-gpu`.
- docs/python-bindings.md: remove links to benchmarks/nvlink and the spheroid. Keep the API and file formats.
  This becomes the base of docs/user-guide.md (plan.md section 3).
- TODO.md:
  - Remove the near-corner wall-crossing item (it came from the static 4.2B run) and every link into
    docs/benchmarks/ or examples/spheroid.
  - The intro paragraph ("million-cell runs", "rule-driven spheroid pilot") goes. Replace it with one line on
    what the backlog is for.
  - Fix the stray blank line splitting "Real population churn".
- One settings table (in the user guide) for every option, and one consistent route for each kind:
  - Today GPU count is CLI + env + Python; capacity is env + Python with no CLI flag; host options are CLI +
    Python; bin width and spring degree are env only; mechanics work is YAML + env.
  - Suggested rule: model-affecting settings in YAML; placement (gpus, capacity, host options) on CLI and Python;
    env only for diagnostics (REPORT_*). Add a --capacity flag.

## 3. Code that only serves static populations (decide, then delete)

Each of these exists to shrink or speed the fixed-population fixture. Before deleting, confirm that no growing
model takes the path: log the selected path on tests/fixtures/growing at a large size.
- Exact volume-equilibrium sharing (src/cuda/population/volume_equilibrium.h and the shared branch in columns.cuh
  prepare_volumes). Division or death disables it. It also blocks FP32 (plan.md 1.4).
- Omitting zero motility for fixed, nonmotile type groups (902057b). It requires immutable membership.
- Rolling-slab geometry windows and the multi-GPU force windows (slab_plan.cuh, slab_motion.cuh, slab_layout.h).
  Keep them only if a growing run near the memory limit selects them.
- The `dense` mechanics work mode, if it survives only as a comparison control.
- scripts/benchmark_multi_gpu.py (the static-fixture scale driver) and the generated fixed-type seeding, once the
  above are decided.

## 4. Smaller code tidy-ups

- Rate storage is split: one mutable rate goes through column_storage (paged, host-capable), two or more go to a
  full-capacity rate_table. Allocate each rate column through column_storage instead.
- Finish with a link and anchor check over every tracked .md (scripts/check_links.py from plan.md, CI docs job).
