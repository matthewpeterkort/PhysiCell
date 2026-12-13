# Plan: FP32 engine, GPU-choice guidance, docs and CI

See [current progress](#5-order-of-work) and the [cleanup checklist](cleanup.md).
The multi-host design is in TODO.md ("One simulation across the cluster").
A realistic published reference model is deferred and is not part of this plan.
Runs are single large simulations, not seed ensembles. Validation below is designed for that.

## 0. State of the branch (updated 2026-12-12, after e24a62b, d3b3ecb, 4aa094a)

What the other agent landed since this plan was first written:
- 4aa094a: cell IDs are unsigned 64-bit, slots and contact targets stay 32-bit, and the base record is still 64 B.
  TODO.md marks this done. Still open: the global voxel index is signed 32-bit, and saved IDs above 2^53 are
  rejected because snapshots store IDs in FP64 matrices.
- e24a62b: the fused multi-GPU movement fallback is gone. The slab planner (src/cuda/population/slab_layout.h)
  checks every window before moving cells and rejects capacity runs that can't fit.
- d3b3ecb: five-day loop accounting, plus a replay of the 4.2B static run with the new guard.
- In progress (uncommitted, 26 files): freeing device pages when whole page batches of cells die out, plus new
  benchmark CSVs (scheduling*, pressure-phases).

Conflict to resolve with the other agent: it is still adding static-capacity material to
docs/benchmarks/nvlink/ (now 164 lines and 48 files, including the 4.2B replay). The cleanup list deletes that
material. Tell it the doc policy before it commits more:
- The repo advertises nothing it hasn't measured on a representative model. Earlier experiments (synthetic
  spheroid, static capacity runs, layout studies, upstream comparisons) are removed, not archived; git keeps them.
- No new benchmark files unless a maintained doc page cites them.
- examples/spheroid/ and docs/benchmarks/ are being deleted (cleanup-list.md section 1).

## 1. FP32 engine

Goal: FP32 wherever precision allows, FP64 only where error accumulates. Expected gains:
- About 40% fewer bytes per cell.
- Less memory traffic on both card types.
- A40s become usable: they currently run this FP64 code about 6.5x slower than an A100 (4.0 s vs 0.61 s on the
  90M fixture). An A40 has about 1/64 the FP64 rate of its FP32 rate.

### 1.1 One codebase, two builds

- Add `using real = float` or `double`, selected by `make PRECISION=fp32|fp64`. Decided: fp32 is the default
  build. fp64 stays as the reference build that the validation in 1.5 compares against. Merge the fp32 default
  only after 1.5 passes; until then the default stays fp64 on the branch.
- The CUDA tree has about 251 `double` tokens in 31 files. Convert them all to `real`, except the FP64 items
  listed below. Host setup and model loading (about 414 tokens) stay FP64 and convert when packing for the GPU.
- Static-assert every record size for both builds.
- Snapshot files: keep the current FP64 matrices so the format and the Python reader don't change. Promote
  values on write. Write IDs as an integer column (see section 0).

### 1.2 What changes, by state

| State | Today (bytes per slot) | FP32 plan |
|---|---|---|
| Core record `resident_cell_state` (population.h, state.cuh) | 64: id 8, radius 8, flags 8, total_volume 8, previous_velocity 24, elapsed 8 | 40: id 8 (stays u64), radius, total_volume, previous_velocity, elapsed in FP32 |
| Position `gpu_cell_location` (cell.h) | 32: 3 doubles + 2 voxel ints | 20: 3 × int32 fixed-point coordinates plus the 2 voxel ints (see 1.3) |
| Volumes `volume_components` | 32 | 16 |
| Motility, orientation, bias `resident_direction` | 24 each | 12 each |
| Mechanics scratch `spatial_xyz`, `resident_velocity`, `resident_pair_cell` | 24, 24, 16 | 12, 12, 8 to 12 |
| Optional columns (pressure, damage, rates, migration speed, targets) | 8 each | 4 each |
| Field: concentrations and Thomas coefficients (field/storage.cuh) | FP64 | FP32 |
| Profiles and type tables | FP64 | FP32 (small; matches the cell data) |
| Growing spheroid, total with saves off | about 200 B | about 116 B |

Keep FP64 (or integer) for:
- Global simulation time and the phase schedule.
- Mass-balance and observation totals: use FP64 accumulators in reductions.
- Per-substrate totals used for any conservation report.
- Stable IDs (u64) and all slot and voxel indexes (integers).

### 1.3 Positions (decided: 32-bit fixed point)

Absolute FP32 can't hold small moves. At 10 mm from the origin its resolution is about 0.001 um, and cells
near force balance move about 1e-4 um per step, so they would freeze.

Decision: store each coordinate as an int32 count of a run-wide quantum `q`. At setup, set `q` to the domain
extent divided by 2^32. A 20 mm domain gives about 5e-6 um; the 34 mm cube for 10B cells gives about 8e-6 um.
Setup rejects a domain whose `q` would exceed 1e-5 um (domains over about 43 mm per axis).
- Neighbor offsets are exact integer differences, converted to FP32 for the force math. The conversion is
  exact for differences under 2^24 quanta (about 80 um), which covers every interaction distance.
- Movement: compute the displacement in FP32, round to the nearest quantum, and add as an integer. Integer
  addition is exact and associative, so results don't depend on summation or launch order.
- Voxel lookup, wall distance and snapshot output read the integer directly: an integer division per axis, and
  an exact conversion to FP64 on write.
- The cluster plan (TODO.md Stage 2) gets exact handoff for free. Every rank shares one integer frame, so a
  migrating cell or ghost needs no re-basing.
- Fallback: if the frozen-tissue test (1.5, item 4) shows near-balance moves being lost, widen to int64. That is
  24 B per cell, the same as today's three doubles.

Rejected: FP32 offsets from the mechanics voxel origin. They tie the position format to the bin width, need a
re-basing step (with its own rounding) at every rebin, make every reader rebuild absolute positions, and still
need a global frame for the cluster handoff.

### 1.4 Other numerical care

- Event probabilities: draw a 32-bit integer and compare it with `p * 2^32` (resolves about 2e-10), instead of
  a uniform FP32 draw (about 6e-8). cell_random in cell/random.cuh currently returns double.
- Hill functions: evaluate as `exp(n * (log x - log h))` with clamping. Upstream rules use Hill powers up to 100,
  and `x^100` overflows FP32.
- Elapsed time in a phase: FP32 is fine because it resets each phase. Test fixed-duration transitions against
  FP64; they should differ by no more than one phenotype step.
- Volume ODE and division: halving is exact; relaxation toward a target is fine in FP32.
- Volume-equilibrium sharing (volume_equilibrium.h) depends on an exact FP64 fixed point. Re-derive it for FP32
  or delete it; it only helps static models (cleanup list, section 4).
- Diffusion: the LOD Thomas solve is diagonally dominant and damps errors. Keep the existing line order.
- Secretion: keep the dense-row order, so FP32 sums stay deterministic from run to run. Don't introduce float
  atomics.

### 1.5 Validation for single large runs (no seed ensembles)

1. Deterministic kernels, FP32 against the FP64 build on identical inputs, each with a stated tolerance:
   - diffusion with no cells (relative L2 and L-infinity, and mass balance over 10^4 steps);
   - forces and pressure on frozen positions (including dense, wall and voxel-edge cases);
   - one mechanics step of displacements;
   - the volume ODE;
   - the Hill and rule evaluator over a grid of inputs.
   These run in the GPU suite. The host backend in tests/cuda can run the diffusion and math checks in CI.
2. One large run each in FP32 and FP64 (same model and seed, at least 10^7 cells). Compare population-level
   observables over time:
   - live, dead and total counts;
   - necrotic fraction;
   - radial density and concentration profiles;
   - total substrate mass;
   - pressure and contact-count histograms.
   With 10^7+ cells these averages carry stochastic noise of about 1/sqrt(N). Event-level trajectories diverge
   after the first differing draw, so don't compare cells one by one.
3. The bar: two FP64 runs with different seeds on the same model. FP32 against FP64 must differ by no more than
   FP64 against FP64 on every observable.
4. Positions: a frozen-tissue test where net forces are about 0. FP32 cells must still move by the same tiny
   displacements as FP64. This catches the absolute-position failure.

### 1.6 Measure and decide

- Time FP32 and FP64 on one A100 and one A40, on the 90M fixture and the growing spheroid. Record loop time,
  bytes per slot and peak VRAM.
- Decision rule for mixing card types: if FP32 brings the A40 within about 3x of an A100, TODO.md Stage 3
  (mixed A100 and A40 runs) is worth building. Otherwise plan A100-only and A40-only runs.
- Update the TODO.md cluster budget (6.5x, bytes per cell, network share) with the measured FP32 numbers.

## 2. GPU-choice figure: one GPU or several?

Question it answers: for this model at this size, how many GPUs should I ask for? Run it after FP32 lands. The
crossover point depends on precision, so plot both builds.

Data (new sweep; growing model only):
- The growing test model (tests/fixtures/growing/model.yaml, moved from examples/spheroid by the cleanup) at
  starting sizes chosen to peak at about 1e5, 1e6, 1e7, 5e7, 1e8 and 3e8 cells. Generate inputs with
  scripts/generate_lattice.py. Replace it with the representative model once one exists; the figure is
  regenerated from the CSV.
- 1, 2, 4 and 7 A100s on one host, plus 1 A40 for reference, wherever the run fits. Hide unused cards
  (CUDA_VISIBLE_DEVICES), since visible-but-unused cards add about 1 s of startup.
- Three repeats each. Record: simulated hours per wall hour, startup, peak VRAM per card, out-of-memory
  failures, and the step-time breakdown (diffusion, mechanics, phenotype, snapshot).
- Files: scripts/arc/gpu_choice.sbatch (sweep), docs/benchmarks/gpu-choice/runs.csv (one row per run, with the
  build hash and precision), scripts/plot_gpu_choice.py (reads the CSV and writes the SVG).

Figure (read the dataviz skill before writing the plot code):
- Panel A: x = peak population (log), y = simulated hours per wall hour (log), one line per GPU count. Use solid
  lines for FP32 and dashed for FP64. Shade the region where one A100 runs out of memory. Mark the crossover
  where 2 GPUs overtake 1.
- Panel B: speedup over 1 GPU, with a reference line at 1.0. Below the line, extra GPUs are wasted. The existing
  five-day result (7 GPUs at half the speed of 1 on a small, shrinking population) is the left-hand anchor.
- Caption with the rule of thumb, filled in from the data.
- Later, add a third panel from the TODO.md gates: the cross-host break-even step time.

## 3. Docs rewrite (after cleanup-list.md)

- README.md: what it is (one paragraph), quick start, precision (FP32 default, FP64 reference build, what
  matches what), "Choosing GPUs" (figure plus rule of thumb), model-support table, how to cite, links. No
  performance numbers except those from the new benchmarks below.
- docs/user-guide.md (new): YAML reference, every setting in one table with its CLI, Python and env route
  (cleanup C1), the PRECISION build option, outputs and how to read them (fold in python-bindings.md).
- docs/engine-architecture.md: keep it for contributors. Add a "Numerics and precision" section (sections
  1.2-1.4 above, as built) and a "How storage is chosen" section folded in from gpu-space-decisions.md.
  Keep the new "Cell identity and limits" section from 4aa094a.
- docs/benchmarks/ starts empty after the cleanup. It gets one page per new benchmark: FP32 vs FP64, and GPU
  choice. Each has a results table, method, and a reproduce section with exact commands, build hash and data
  files.
- docs/validation.md (new): what is tested where (CI, GPU suite, FP32 vs FP64) and what
  "matches" means at each level (bitwise, tolerance, population statistics).

## 4. CI and repo hygiene

### GitHub Actions: .github/workflows/ci.yml (every push and PR)

| Job | Runner | Runs |
|-----|--------|------|
| host-linux | ubuntu-latest | install libyaml and g++, then `make check`, `make check-analysis` |
| cuda-build | ubuntu-latest in an nvidia/cuda devel container (pin the CUDA 13.0.x tag) | `make project_gpu` for sm_80 and sm_86, as a matrix over PRECISION=fp32 and fp64. No GPU needed; catches device compile errors and record-size asserts. |
| host-macos | macos-latest | `make check`, `make check-analysis` (the README promises macOS host checks) |
| precision | ubuntu-latest | host-backend FP32 against FP64 checks: diffusion, Hill and rule math, volume ODE (section 1.5, item 1) |
| python | ubuntu-latest | ruff, then pytest for tests that need no GPU (lattice, snapshot reader, converter) |
| models | ubuntu-latest | `project_gpu --validate` on every YAML in config/ and examples/ (new flag: parse, pack and check limits without touching CUDA) |
| docs | ubuntu-latest | link and anchor check (scratchpad links.py becomes scripts/check_links.py), markdown lint, and a check that every file under docs/benchmarks/ is cited by a page |
| sanitizers | ubuntu-latest | host build with ASan and UBSan, then `make check` |
| tidy | ubuntu-latest | `make tidy-unused` |

Needed for this:
- Convert tests/*.py from scripts to pytest. Mark GPU tests `@pytest.mark.gpu` and skip them without a device.
- A host-only model validation path (`--validate`).
- Cache the CUDA container and the build/ directory.

### Consolidate CI after the A40 investigation

The [workflow](../.github/workflows/ci.yml) currently schedules 13 jobs per event. Six run the [CUDA build action](../.github/actions/cuda/action.yml). Both push and pull request events can run for the same change.

- [ ] Run PR checks once per change. Keep pushes to the default branch and a manual trigger. Check required status names before combining jobs.
- [ ] Fold model validation into the CUDA jobs. Run `--validate` with the just-built executable. Remove the duplicate FP32 build for 32-bit slots on SM 80.
- [ ] Compare two precision jobs that each compile for SM 80 and SM 86 in one build against separate architecture jobs. Retain coverage of both FP32 and FP64 with standard slots and the wide FP64 model check. Isolate caches by toolchain and flags. Measure actual compiler invocations and cache hits.
- [ ] Share Linux setup for host, precision, Python and docs checks. Avoid running the same Python tests twice on Linux. Keep macOS coverage, sanitizer isolation and named lint steps. Use a lightweight path for docs-only edits.
- [ ] Compare job count, cold and warm runner minutes, and time to the last required check. Verify that a failed build, invalid model or broken link still fails CI. Keep GPU execution in Slurm on ARC.

### GPU checks on ARC (no GitHub runner on the cluster)

- scripts/arc/check_gpu.sbatch runs `make check-gpu`, `check-gpu-memcheck`, `check-multi-gpu` and the FP32
  against FP64 kernel checks in both precisions. It writes a summary with the job ID and build hash.
- The PR template requires pasting that summary for changes under src/cuda/. A docs check can verify the build
  hash in the summary matches the PR head.
- Optional later: GitHub-hosted GPU runners, if the account plan offers them. They are single-GPU only, so they
  can't replace check-multi-gpu.

### Repo files

- LICENSE: missing at the repo root. Add BSD-3-Clause, matching upstream PhysiCell.
- CITATION.cff: cite this repo and the PhysiCell paper (Ghaffarizadeh et al., PLoS Comput Biol 2018).
- CONTRIBUTING.md: build options (including PRECISION), test levels, running the GPU suite on ARC, the doc
  policy from section 0, commit style.
- CHANGELOG.md and tagged releases. VERSION.txt already exists.
- .github/: PR template (GPU-check checkbox), issue templates, dependabot for actions.
- .editorconfig, .clang-format, pre-commit (clang-format, ruff, link check).
- README badges: CI, license, release.

## 5. Order of work

**Current priority** — [Identify what limits the A40](../TODO.md#reduce-gpu-memory-traffic) before adding cluster work. Then [consolidate CI](#consolidate-ci-after-the-a40-investigation).

Steps 1–4 are complete for the agreed simple model. FP32 is the default and FP64 is the reference. Step 5 and its figure are deferred. The remaining step 6 docs and checks are in place. The step 7 tag is local. Step 8 is at [stage 1](../TODO.md#stage-1-checkpoint-and-restart). Checkpoint and restart work on one host. Wider voxel indexing and multi-host execution remain open.

1. Tell the other agent the doc policy (section 0). Run the cleanup (cleanup-list.md): move the test fixtures,
   delete examples/spheroid/ and docs/benchmarks/, strip old numbers from the remaining docs. Add LICENSE and
   CITATION.cff.
2. CI ci.yml: host, CUDA build (FP64 only at first), python, docs, sanitizers, tidy, the pytest conversion,
   `--validate` and the models job.
3. FP32: the `real` switch and record changes (1.1, 1.2), positions (1.3), numerical care (1.4). Add the fp32
   leg to the CI build matrix and the precision job as they land.
4. FP32 validation (1.5) on ARC, then measure and decide (1.6). Update the TODO.md cluster budget.
5. GPU-choice sweep in both precisions, then the figure.
6. Docs rewrite around 1, 4 and 5, and scripts/arc/check_gpu.sbatch with the PR template.
7. Tag v0.1.0.
8. Follow the [cluster stages in TODO.md](../TODO.md#one-simulation-across-the-cluster), starting with [checkpoint and restart](../TODO.md#stage-1-checkpoint-and-restart).

### Device memory traffic before cluster scaling

Follow the [GPU memory traffic plan](../TODO.md#reduce-gpu-memory-traffic) before choosing multi-host partition weights. Measure bytes per useful update, separate bandwidth from latency and residual FP64 work, and compare shared neighbor tiles, spatial-index reuse and fewer intermediate passes. Check scientific behavior and total memory as well as kernel time. Keep the crossover sweep deferred and the timing campaign within the agreed run budget. Leave cluster-scale execution for a separate decision.

## 6. Open decisions for the owner

- The license, if not BSD-3 like upstream.
