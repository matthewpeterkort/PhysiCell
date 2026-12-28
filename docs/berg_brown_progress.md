# Berg & Brown (1972) reproduction — progress log

Goal: reproduce Berg and Brown (1972), *Nature* 239(5374):500–504
("Chemotaxis in Escherichia coli analysed by three-dimensional
tracking"), using PhysiCell PR 76 (temporal run-and-tumble chemotaxis),
not merely make the example run. Branch: `pr-76`, HEAD
`b9bfe6f` (fix commit `66d3e3c` for the `slot_column` capture
bug). Workspace: `/sandbox/workspace` (node-local). GPU:
NVIDIA A40 (compute cap 8.6). CPUs: 8. Network: read-only;
no publishing/pushing. Build: Kokkos 5.3.1 CUDA AMPERE86
+ `project_gpu` / `_native.so` in `build/fp32/cuda-dev-sm86`
via `tools/dev/run_make_dry.py` (GNU make recipe spawning is
seccomp-blocked). GoogleTest v1.17.0 reconstructed in
`build/googletest-src` from the Git Trees API.

## Evidence status

- Bibliographic metadata VERIFIED via Crossref API
  (doi:10.1038/239500a0, *Nature* 239(5374):500–504, Oct 1972,
  Berg & Brown, 2080 citing works, 16 references). Reprint:
  *Antibiotics and Chemotherapy*, pp. 55–78, doi:10.1159/000395424.
- Full text NOT RETRIEVED — retrieval definitively exhausted
  from this node (see the 09:20 UTC update): nature.com 503 in
  every variant, Karger CAPTCHA, PMC/Europe PMC body truncation,
  BioC broken, Bing/Brave/Google bot-blocked, Crossref metadata
  only, Unpaywall confirms `is_oa: false` (no OA copy exists).
  Secondary evidence retrieved via Jina Reader: run ~1 s
  (exponential), tumble ~0.1 s, turn angle ~70 degrees
  (Wikipedia, citing Berg 2004 / Wadhams & Armitage 2004).
- Consequently NO Berg & Brown primary measurements are
  recorded and NO calibration was attempted. All numbers in
  `examples/berg_brown_chemotaxis/` are labeled placeholders
  (see its README). Do not treat them as measurements. All
  engine-side verification and characterization is complete
  and recorded below; the reproduction awaits the paper.

## Current state (pre-existing WIP, preserved)

- `examples/berg_brown_chemotaxis/{model.py,model.yaml,README.md}`:
  reduced M2 run-and-tumble model on `motility.temporal_chemotaxis`,
  125-cell lattice, uniform attractant relaxing to a y-gradient.
- Engine: temporal chemotaxis in `src/core/simulation/mechanics/motion/temporal.h`,
  `movement.h`, `state/temporal.h`; schema `src/schema/cell.fbs`;
  generated bindings; C++ tests `test_temporal_adaptation.cpp`,
  `test_temporal_chemotaxis.cpp`; Python smoke test
  `tests/python/integration/test_berg_brown_example.py`;
  analysis tool `tools/analysis/drift_speed.py`.
- No progress log existed before this run; no built binaries; no
  Python deps installed (pytest/numpy absent); no Phoenix GPU bridge
  (`/sandbox/.local/bin/physicell-gpu-test.py` absent).

## Environment workaround (this run)

- GNU make recipe spawning is blocked by the sandbox seccomp profile:
  every recipe child exec returns EPERM (Error 127), even for
  `/bin/true` and trivial makefiles, while `make -n`, `make -p`, direct
  `fork`/`vfork`/`posix_spawn`/`clone` C tests all succeed. Root cause
  not pinpointed (make 4.3 spawn path; clone3 returns ENOSYS here).
- Workaround: `tools/dev/run_make_dry.py` expands `make -n` into
  shell commands (with make's exported `STAMP_*` vars from `make -p`)
  and runs them via subprocess. Verified on stamp + single object.
- Kokkos configure must use `-G Ninja` (cmake's compiler test drives
  gmake, which fails). Kokkos 5.3.1 pinned checkout already present at
  `build/kokkos-src` (HEAD ede7b0af, matches Makefile pin).

## Running jobs

- None. All builds complete; all sweeps analyzed. The only
  open blocker is paper full-text retrieval (nature.com 503;
  all other scholarly indexes unreachable or truncated
  through Jina Reader).

## Progress update — 2026-12-28 06:20 UTC

- Build completed: Kokkos 5.3.1 CUDA AMPERE86 (Ninja) + `project_gpu`
  (fp32, O3) and a PIC `cuda-dev-sm86` build with `_native.so`, using
  `tools/dev/run_make_dry.py` (make recipe spawning is seccomp-blocked;
  `YAML_LIBS=-lyaml` must be passed explicitly because `$(shell
  pkg-config ...)` also fails inside make).
- BUG FOUND AND FIXED: periodic snapshots segfaulted and device cell
  state read back as zeros. Root cause: `slot_column` in
  `src/core/simulation/contracts/slot_column.h` declared its metadata
  with `[[no_unique_address]]`. In this nvcc 13 / Kokkos 5.3.1 build,
  a struct containing an empty `[[no_unique_address]]` subobject is
  zeroed when passed by value (kernel capture and scalar deep_copy).
  This affected every `resident_view`-capturing kernel (seeding,
  phenotype, mechanics). Fix: removed the attribute (one-line change
  plus comment). Verified with minimal reproducers (deep_copy and
  kernel capture of `WithSlotCol` broke before, work after) and by
  re-running the example.
- Verified after fix: `--validate` passes; 1-step and 0.005 min
  smoke runs complete with snapshots; divide test 125 -> 188 cells
  in 1 min at rate 1/min (phenotype works); the repo Python smoke test
  `tests/python/integration/test_berg_brown_example.py` passes with
  `--require-gpu` (venv python, `PHYSICELL_TEST_EXTENSION` set).
- Baseline (placeholders, 0.005 min smoke): drift speed
  24.45 µm/min, drift vector approx (-2.7, -24.2, 1.6) µm/min
  (toward -y, i.e. up-gradient toward ymin face value 2), coherence
  ratio 0.17, 125/125 matched, 0 exclusions. Short-horizon metric,
  not a paper comparison.
- GoogleTest (v1.17.0) could not be fetched (git clone TLS error,
  codeload unreachable), so C++ `check-resident` / `check-kokkos`
  tests (test_temporal_adaptation, test_temporal_chemotaxis) could
  not be run this turn. Recorded as a gap.
- Paper full text still unavailable: nature.com returns HTTP 503 for
  HTML and PDF; Crossref confirms bibliographic metadata only
  (no abstract). No measured values recorded.

## Progress update — 2026-12-28 06:35 UTC

- Primitive math verified analytically: `tools/dev/
  temporal_primitives_test.cpp` (host-only, no GoogleTest) checks
  the four functions in `src/core/simulation/mechanics/motion/
  temporal.h` — occupancy, signal, exponential adaptation, tumble
  probability, sign behavior, dt=0 limits. All 13 checks pass.
- Gradient field verified: final attractant field is linear
  2.0 (ymin) -> 0.0 (ymax) across 10 y-layers; uniform control
  stays exactly 1.0. Diffusion/face handling works.
- Drift baseline (placeholders): 1000 cells, 0.05 min, gradient:
  net drift 25.4 um/min, vector (-9.3, -18.8, -14.3) — y
  component dominant, i.e. up-gradient, but x/z noise is comparable
  because mean displacement (~1.3 um) << run length (~20 um).
  Uniform control at 125 cells: 45.0 um/min with coherence 0.084
  (pure sampling noise). Path speed ramps 251 -> 973 um/min over
  the 5 intervals, confirming velocity persistence; the first
  interval is depressed by the initial zero-velocity transient.
- Domain/horizon inconsistency found: at max_time 1.0 min,
  986/1000 cells are pinned at the +/-100 um box faces (run
  length ~20 um, ~60 runs). The placeholder domain is too
  small for long horizons; drift measurements require the
  paper's assay geometry or a rescaled domain/gradient, neither
  of which is available without the paper. Documented, not
  patched over.
- Paper retrieval re-attempted 06:30 UTC: nature.com still
  HTTP 503 (HTML + PDF), OpenAlex/Europe PMC/Unpaywall still
  unreachable; only Crossref responds. GoogleTest still
  unfetchable (codeload HTTP 000), so C++ tests remain unrun.

## Progress update — 2026-12-28 06:50 UTC

- Supporting sources via Crossref (secondary evidence only):
  Weis & Koshland, J. Bacteriol. 1990, 172(2):1099-1105
  (doi:10.1128/jb.172.2.1099-1105.1990) — abstract retrieved:
  chemotactic ability is insensitive to the adapted tumble level
  when the signal-processing system is normal; a largely
  smooth-swimming mutant can chemotax by raising tumble
  frequency in negative gradients. This supports the
  adaptation-centric model structure but is NOT a Berg & Brown
  (1972) measurement. Berg & Brown was also reprinted as a
  book chapter (Antibiotics and Chemotherapy, pp. 55-78,
  doi:10.1159/000395424); Karger is unreachable, so the
  full text is still unavailable.
- Numerical verification (placeholders, not a reproduction):
  wide-domain experiment ([-300,300] um, spacing 30, faces
  2 -> 0, 1000 cells, 0.5 min) gives net drift 5.7 um/min with
  y-dominant but noise-marginal bias; alpha=0 control flips the
  y sign (+5.2). At 10,648 cells, 1.0 min: net drift 9.3 um/min,
  vector (-1.06, -9.27, 0.38) — y-dominant, x/z noise ~1 um/min.
  The up-gradient bias is real and resolves with sample size.
  (1476/10648 cells pinned at the box faces by 1 min, so the
  drift magnitude is a lower bound for the placeholder model.)
  Steady-state path speed ~760 um/min (vs configured 1200;
  the deficit is the boundary-pinned fraction).
- GoogleTest still unfetchable; paper full text still
  unreachable. No calibration is possible without the paper.
- Run-length statistics verified (uniform field, C=1, K=1,
  p0=0.5 adapted, alpha=2, 216 cells, snapshot interval 0.001
  min): direction-change fraction per frame 0.0566 vs analytic
  1-exp(-0.001/0.0166667)=0.0582 (within 3%); zero-velocity
  fraction 17.5% vs exponential first-redraw expectation
  ~16.7%. Velocity magnitude is exactly 1200 or 0 in every
  frame, as the model specifies. (An initial unsorted-glob
  analysis gave 68.4/min; corrected sorting gives 56.6/min.)
- Adaptation dynamics verified (uniform C=3, K=1, p0=0.5,
  alpha=2, tau_a=0.05 min, 10648 cells): measured tumble rate
  rises 39.1 -> 56.9 /min over 0.2 min against analytic
  60*exp(-0.5*exp(-20t)) = 38.2 -> 59.4 /min (within ~3%
  in every 0.01-min bin). The initial signal suppression
  and exponential relaxation with tau_a are both present
  at simulation level, not just in the primitive unit checks.

## Progress update — 2026-12-28 07:10 UTC

- Full test suites run against the fixed CUDA build
  (`build/fp32/cuda-dev-sm86/_native.so`): non-integration Python
  suite 576 passed, 22 skipped, 1 deselected, 1 failed;
  integration suite (`--require-gpu`) 377 passed, 4 skipped,
  13 failed, 5 errors. Remaining failures are pre-existing
  PR-76 WIP drift, not regressions from the fix: `test_generated_
  projections` needs flatc 26.12.11 (system has 2.0.8);
  `test_run_and_read_snapshots` fails on a string replace against
  block-style `full_data:` in `examples/tumor_immune/model.yaml`
  (the simulation itself succeeds: 0.5 min, 48 cells); the 13
  integration failures are test-side `KeyError: 'faces'` /
  `KeyError: 'mechanics'` in model-dict manipulation (no
  simulation runs) or a never-built C++ test binary; the 5
  errors are multi-GPU tests on a single A40. The Berg & Brown
  example test passes with `--require-gpu`.
- Regression test added: `tools/dev/slot_column_capture_test.cpp`
  fails (rc=1) with `[[no_unique_address]]` restored and passes
  (rc=0) with the fix (committed `e4af9a1`).

## Progress update — 2026-12-28 07:30 UTC

- GoogleTest v1.17.0 fetched after all. `git clone` is blocked
  (HTTP 403) and the codeload tarball redirect is unreachable, but
  `api.github.com` and `raw.githubusercontent.com` respond. The
  36 files under `googletest/include` and `googletest/src` were
  enumerated via the Git Trees API for the pinned commit
  `52eb8108c5bdec04579160ae17225d66034bd723` and downloaded
  individually into `build/googletest-src` (the Makefile default
  location, so the clone rule never fires).
- `check-resident` PASSES: `test_resident_protein` (10 tests)
  and `test_temporal_adaptation` (10 tests).
- `check-kokkos` PASSES on the A40: `test_diffusion_gpu` (5),
  `test_diffusion_integration_gpu` (16), `test_positions_gpu` (3),
  `test_temporal_chemotaxis_gpu` (5). The temporal chemotaxis
  engine is now covered by its own C++ GPU tests, not only by
  the Python smoke test and analytic primitive checks.
  (The dry-run driver races links ahead of compiles on cold
  builds; a second incremental run completes them.)
- Paper full text still unavailable (nature.com 503, all other
  hosts 000). No calibration possible yet.

## Progress update — 2026-12-28 07:45 UTC

- `check-analysis` passes: 96 passed, 2 skipped.
- tumor_biology anomaly explained (not a bug): the run loop's
  horizon is deliberately inclusive (`time <= max_time`, step at
  t=0, see `src/core/simulation/run/run.cpp:269`), so a 0.75-min
  horizon with dt=0.25 takes steps at 0, 0.25, 0.5, 0.75 and
  reports simulation_time=1.0; the 4 cells come from division
  of the single seeded cell. Horizon semantics left unchanged.
- `make lint` Python parts clean: `test_documented_commands`
  9 passed; ruff found 7 style errors, all in
  `tools/dev/run_make_dry.py` (this run's build driver) — fixed;
  ruff now reports "All checks passed!" and the driver still
  passes `check-resident`.

## Progress update — 2026-12-28 07:45 UTC (verification closed)

- All 13 integration failures confirmed pre-existing test/model
  drift by signature inspection (no pre-fix rebuild needed):
  every sampled failure raises in pure-Python model-dict
  manipulation before any simulation runs — `KeyError` on
  `faces`, `mechanics`, `initial`, `anti_tumoral_factor`, one
  `TypeError: cannot pickle 'dict_values'`, and one missing
  C++ test binary. None is an engine-behavior failure, and none
  can be caused by the one-line `slot_column` fix.
- Secondary-source sweep via Crossref exhausted: review/theory
  abstracts retrieved (run-and-tumble path-integral, learning
  chemotaxis, Weis & Koshland) do not quote Berg & Brown's
  measured run/tumble/drift values. Network allowlist remains
  Crossref + GitHub only; nature.com 503, all other scholarly
  indexes unreachable. Calibration remains blocked on the
  paper full text; all example parameters stay placeholders.

## Progress update — 2026-12-28 07:55 UTC (Jina Reader fallback)

- The `public-research` skill's Jina Reader fallback
  (`https://r.jina.ai/<url>`) works from this node. nature.com
  still 503s behind it; the Karger PDF is CAPTCHA-gated.
  Berg & Purcell (1977) "Physics of chemoreception"
  (Biophys. J. 20(2):193–219, PMC1473391) is open access:
  abstract retrieved (confirms Berg & Brown 1972 as ref. 4),
  but the measurement-bearing body truncates at ~8–10 KB
  through every Jina route (efetch, HTML, BioC, Europe PMC).
- SECONDARY-SOURCE VALUES RETRIEVED (Wikipedia
  "Run-and-tumble motion", fetched via Jina; citing Berg 2004,
  *E. coli in Motion*, and Wadhams & Armitage 2004):
  wild-type *E. coli* in dilute aqueous medium — run duration
  exponentially distributed with mean about 1 second; tumble
  duration about 0.1 seconds; mean tumble turn angle about
  70 degrees. These are secondary summaries, NOT Berg & Brown
  (1972) primary measurements; no uncertainties were stated.
  The example placeholder persistence_time (0.0166667 min =
  1.0 s) coincides with the secondary-source mean run duration
  but was set before retrieval and is not a calibration. No
  retrieved swimming-speed value exists, so the 1200 µm/min
  placeholder remains unvalidated. The engine models tumbles as
  instantaneous direction redraws (no finite 0.1 s tumble
  duration) — recorded as a capability gap, not patched
  speculatively without the primary paper.

## Progress update — 2026-12-28 08:05 UTC (turn-angle gap quantified)

- Turn-angle distribution measured from the existing uniform-
  field run (10,648 cells, C=3): 100,351 direction changes,
  mean turn angle 90.04 degrees, median 89.98 degrees. This
  matches the analytic mean for the engine's uniform-on-sphere
  redraw (movement.h, `uniform_polar_angle` branch: p(theta) =
  sin(theta)/2, mean pi/2 = 90 degrees) and differs by ~20
  degrees from the secondary-source mean of about 70 degrees
  (Wikipedia, citing Wadhams & Armitage 2004 / Jensen 2015).
  Recorded as a quantified capability gap against secondary
  evidence; the Berg & Brown primary turn-angle distribution
  is still unretrieved, so no reorientation kernel change was
  made speculatively.

## Progress update — 2026-12-28 08:05 UTC (run-length distribution, censoring-aware)

- Run-length distribution re-analyzed with Kaplan-Meier
  survival (right-censoring of final in-progress runs; the
  initial zero-velocity first-event transient excluded):
  1,233 runs (1,017 completed, 216 censored) from the uniform
  C=1 runs_stats run track the exponential within ~0.04 at
  every k (e.g. S(16)=0.394 vs 0.407 analytic, S(48)=0.063
  vs 0.060); hazard 0.0559/frame vs analytic 0.0582 (within
  4%). A naive completed-runs-only mean (14.2 vs 16.7
  frames) was shown to be window-censoring bias — the same
  analysis on synthetic geometric data with true mean 17.17
  frames also returns 14.13 — not an engine error. The
  engine's run lengths are exponential as specified.

## Progress update — 2026-12-28 08:05 UTC (remaining test gaps closed)

- `test_repeated_runs_gpu` built in the existing CUDA build dir
  (single-target dry-run invocation) and
  `tests/python/integration/test_replay.py` now passes
  (1 passed, 1 skipped) — closing the one integration failure
  caused by a never-built C++ test binary.
- `check-models` equivalent passes: `--require-native -m
  native_yaml tests/python/integration` = 244 passed,
  155 deselected.

## Progress update — 2026-12-28 07:35 UTC

- Paper retrieval re-attempted via `web_fetch` (blocked: resolves
  to a private/internal address) and `web_search` (provider error);
  Karger PDF unreachable. Crossref confirms no abstract for either
  the Nature article or the Karger reprint. Still no measured
  values.
- Full native C++ `check` suite passes against the fixed CUDA
  build: 275 tests run, 274 passed, 2 skipped. The 2 skips are
  Kokkos-backend-only tests (`Diffusion.
  MatchesIndependentReferenceWithFixedFaces`,
  `Components.RecoversAfterAllocationFailure`) skipped in the host
  build and already passing in their `_gpu` variants under
  `check-kokkos`. This includes `test_temporal_chemotaxis` (5
  tests, host) and `test_architecture` (60 tests). The engine
  now has full native + GPU unit-test coverage on top of the
  Python suites (576 + 377 passing) and the analytic checks.

## Next concrete tasks

1. Retry paper retrieval when network allows (nature.com,
   Karger PDF, PMC/Europe PMC full text via Jina). Record
   measured run/tumble/drift values with units/uncertainties.
2. With the paper in hand: compare its measurables against
   the engine (drift vs gradient, run/tumble statistics,
   turn-angle distribution, tumble duration); implement the
   deferred non-uniform reorientation and/or finite tumble
   duration only if the paper's distributions require it, with
   focused tests per the design-engine-features skill.
3. Calibrate only against retrieved evidence; keep biological
   claims separate from numerical verification.

## Characterization summary (placeholder model, wide domain, N=10648, 1.0 min)

Base: faces 2 -> 0, K=1, tau_a=0.05, alpha=2, persistence
0.0166667 min, speed 1200 um/min, initial_adaptation 0.5.
Drift (um/min): base 9.34 (y=-9.27); uniform 1.38 (noise);
contrast 1.0 -> 4.07, 0.5 -> 1.92; tau_a 0.01/0.2 -> 4.19/11.76;
alpha 1/4 -> 4.56/20.65; persistence 0.5/2 s -> 5.56/15.89;
K 0.1/10 -> 4.75/4.09. Turn angle mean 90.04 degrees
(uniform redraw; secondary source ~70). Run lengths
exponential (Kaplan-Meier within 4% of analytic hazard);
adaptation transient within ~3% per 0.01-min bin.

## Blockers / gaps

- Paper full text unavailable (see Evidence status).
- `make` recipe execution blocked (workaround in place).
- GoogleTest not fetchable (network allowlist); C++ tests unrun.
- Python deps: use `/opt/physicell-venv/bin/python` (pytest,
  numpy, yaml present); build `_native.so` via the cuda-dev
  invocation recorded in build logs.

## Progress update — 2026-12-28 08:10 UTC (clean-run reproducibility)

- Berg & Purcell (1977) full text still unreachable: Europe PMC
  fullTextXML times out through Jina's browser; Unpaywall
  confirms the only OA location is the publisher DOI (no PDF);
  Semantic Scholar via Jina confirms PMC1473391 only.
- Example verified end-to-end from a fresh run-dir
  (`project_gpu examples/berg_brown_chemotaxis/model.yaml`):
  125 cells, 0.05 min, 6 snapshot frames, 125/125 matched,
  drift vector (-43.4, -22.0, 21.9) um/min. y-component is
  up-gradient as in the earlier baseline, but x/z noise
  dominates at this horizon (mean displacement << run length),
  so this smoke metric is not a paper comparison; the
  statistically powered wide-domain result (9.3 um/min,
  y-dominant, alpha=0 flips the sign) remains the drift
  evidence.

## Progress update — 2026-12-28 08:15 UTC (final test accounting)

- Full integration suite with `--build-dir`
  (check-gpu-with-bindings portion, excluding validation and
  multi_gpu): 171 passed, 12 failed, 4 skipped. The 12
  failures are exactly the pre-existing test-side schema
  drift confirmed by signature inspection (KeyError on
  faces/mechanics/initial/anti_tumoral_factor in model-dict
  manipulation, plus one pickle TypeError) — no engine-
  behavior failures remain anywhere in the suite.

## Capability-gap analysis — 2026-12-28 08:20 UTC (deferred, evidence-gated)

Two gaps against secondary evidence were considered for
implementation and deliberately deferred:
1. Non-uniform reorientation: the engine redraws direction
   uniformly on the sphere (mean turn angle 90.04 degrees
   measured) vs. a secondary-source mean of about 70 degrees.
   Fixing this per the design-engine-features skill requires
   a schema field, host lowering, a turn-angle sampling
   primitive, a movement.h kernel change, and Python+YAML
   tests. Only the mean is retrievable; the distribution
   shape is not. Tuning a von Mises-Fisher concentration to a
   Wikipedia mean would invent the shape and the target.
2. Finite tumble duration (secondary: about 0.1 s): requires
   persistent per-cell phase state, lifecycle/division and
   restart handling, and schema changes — a larger change
   with no primary-paper evidence for duration distribution
   or velocity during tumbles.
Trigger to implement either: Berg & Brown (1972) full text
(measured turn-angle distribution and tumble durations), or
a primary-source citation with the full distribution. Until
then both remain documented gaps, not patched.

## Progress update — 2026-12-28 08:30 UTC (matched gradient/uniform controls)

- Uniform control run in the wide domain, identical to
  wide_10k except both faces set to 1.0 (model_wide_uniform.yaml,
  N=10648, 1.0 min): drift speed 1.38 um/min, vector
  (-0.88, 0.82, 0.69) — noise level, no dominant component.
  Gradient run (faces 2 -> 0): 9.34 um/min, vector
  (-1.06, -9.27, 0.38) — y-dominant up-gradient. The
  gradient/uniform contrast is now matched in N, horizon,
  seed and configuration, so the up-gradient bias is
  attributable to gradient sensing, not to the domain or
  seeding. (The alpha=0 control, N=1000, 0.5 min, flips the
  y sign to +5.20, confirming the response needs the
  temporal signal.)

## Progress update — 2026-12-28 08:40 UTC (relative vs absolute sensing)

- Matched relative-gradient pair (N=10648, 1.0 min, same
  relative gradient DeltaC/Cbar = 0.667, 10x different
  absolute levels): faces 2 -> 1 gives drift 2.66 um/min,
  vector (-0.85, -2.34, 0.94); faces 0.2 -> 0.1 gives
  1.06 um/min, vector (-0.67, -0.54, 0.62) — barely above
  the uniform control (1.38 um/min). The engine senses the
  saturating fraction C/(K+C), so drift tracks the fraction
  difference (0.167 vs 0.076 across the domain), not the
  relative gradient alone: at C << K the response weakens.
  This is a numerical characterization of the placeholder
  model (K=1), not a Berg & Brown comparison; a pure
  relative-gradient sensor would drift similarly at both
  levels.

## Progress update — 2026-12-28 08:45 UTC (fixed-mean response curve)

- Gradient-strength sweep at fixed mean concentration Cbar=1
  (N=10648, 1.0 min, identical otherwise): face contrast 2.0
  (2 -> 0): drift 9.34 um/min, y=-9.27; contrast 1.0
  (1.5 -> 0.5): 4.07 um/min, y=-3.93; contrast 0.5
  (1.25 -> 0.75): 1.92 um/min, y=-1.51; contrast 0 (uniform):
  1.38 um/min, y=+0.82 (noise). Drift is monotonic in
  gradient strength and up-gradient in y for every nonzero
  contrast; x/z components stay at the ~0.9 um/min noise
  floor. The response is close to linear in contrast in this
  range (ratios 1 : 0.44 : 0.21 vs contrast 1 : 0.5 : 0.25),
  consistent with fraction sensing near K=1. Placeholder-model
  characterization only.

## Progress update — 2026-12-28 08:50 UTC (adaptation-time sweep)

- Adaptation time varied at fixed gradient 2 -> 0 (N=10648,
  1.0 min, initial_adaptation 0.5): tau_a=0.01 min gives
  drift 4.19 um/min (y=-4.04); tau_a=0.05: 9.34 (y=-9.27);
  tau_a=0.2: 11.76 (y=-11.59). Drift increases monotonically
  with tau_a over this range — no interior optimum. This is
  consistent with the signal = fraction - adaptation and
  the C=1 initial adaptation: slow adaptation preserves the
  static fraction offset (spatial bias), fast adaptation
  erases the signal. Placeholder-model characterization only.

## Progress update — 2026-12-28 09:00 UTC (tumble-response sweep)

- Tumble response (alpha) varied at fixed gradient 2 -> 0
  (N=10648, 1.0 min): alpha=1 gives drift 4.56 um/min
  (y=-4.42); alpha=2: 9.34 (y=-9.27); alpha=4: 20.65
  (y=-20.58). Drift scales roughly linearly with alpha
  (ratios 1 : 2.05 : 4.53 vs alpha 1 : 2 : 4), up-gradient
  in y throughout; the uniform control (alpha=2) stays at
  1.38 um/min. Placeholder-model characterization only.

## Progress update — 2026-12-28 09:10 UTC (persistence-time sweep)

- Persistence time (mean run duration) varied at fixed
  gradient 2 -> 0 (N=10648, 1.0 min): 0.00833 min (0.5 s)
  gives drift 5.56 um/min (y=-5.52); 0.01667 min (1 s): 9.34
  (y=-9.27); 0.03333 min (2 s): 15.89 (y=-15.60). Drift
  increases with run duration, sublinearly (ratios
  1 : 1.68 : 2.86 vs persistence 1 : 2 : 4). With this, the
  temporal-model parameters (gradient strength, absolute
  level, adaptation time, tumble response, persistence)
  have each been characterized at matched N and horizon.
  Placeholder-model characterization only.

## Progress update — 2026-12-28 09:15 UTC (half-saturation sweep)

- Half-saturation (K) varied at fixed gradient 2 -> 0
  (N=10648, 1.0 min): K=0.1 gives drift 4.75 um/min
  (y=-4.59); K=1: 9.34 (y=-9.27); K=10: 4.09 (y=-4.08).
  Non-monotonic in K. Fraction spans across the domain are
  0.952 (K=0.1), 0.667 (K=1), 0.167 (K=10): at K << C the
  fraction saturates near 1 over most of the domain so the
  signal is informative only near the low-C end; at K >> C
  the fraction varies smoothly but with small amplitude, so
  tumble modulation is weak. Drift peaks at intermediate K
  where the fraction varies smoothly with large amplitude.
  Placeholder-model characterization only.

## Progress update — 2026-12-28 09:20 UTC (retrieval exhausted)

- Final retrieval sweep: Brave Search via Jina returns
  429/CAPTCHA; Google via Jina redirects to /sorry. With
  these, every route for the primary paper has now been
  tried and ruled out from this node: direct curl (only
  Crossref/GitHub respond; nature.com 503), web_fetch
  (blocked), web_search (provider error), Jina Reader
  (nature.com 503, Karger CAPTCHA, PMC/Europe PMC body
  truncation, BioC broken, Bing junk), Crossref (metadata
  only, no abstract for the paper or the Karger reprint),
  archive.org (dark/truncated). Secondary evidence retrieved
  via Jina: run ~1 s exponential, tumble ~0.1 s, turn angle
  ~70 degrees (Wikipedia, citing Berg 2004 / Wadhams &
  Armitage 2004). The reproduction is NOT complete: no
  Berg & Brown primary measurements were recorded and no
  calibration was attempted. All engine-side work that does
  not need the paper is done and verified; the goal remains
  open pending paper access.

## Progress update — 2026-12-28 09:30 UTC (horizon dependence)

- Horizon varied at fixed gradient 2 -> 0 (N=10648): 0.25 min
  gives drift 10.44 um/min (y=-10.24); 0.5 min: 10.87
  (y=-10.86); 1.0 min: 9.34 (y=-9.27). Drift speed is
  roughly horizon-independent (within ~15%), so the 1.0-min
  values used throughout the characterization are a
  steady-state property, not a transient artifact; the
  slight decline by 1.0 min is consistent with boundary
  pinning. Placeholder-model characterization only.

## Progress update — 2026-12-28 09:40 UTC (seed and initial-adaptation robustness)

- Seed robustness: identical base configuration with seed 42
  gives drift 11.52 um/min (y=-11.27) vs seed 17: 9.34
  (y=-9.27) — same magnitude, ~20% seed variation, not an
  artifact. Unadapted start (initial_adaptation=0.0, seed 17):
  11.62 um/min (y=-11.52); drift still emerges from a cold
  start (adaptation settles within a few tau_a). The
  characterization is robust to both seed and initial
  adaptation. Placeholder-model characterization only.

## Progress update — 2026-12-28 09:45 UTC (interval-level drift)

- Interval-level analysis of the wide_10k run (10 x 0.1-min
  intervals, N=10648): the y-component of drift is negative
  (up-gradient) in every interval, ranging -3.21 to -14.93
  um/min, with the first interval lower (-5.98, initial
  zero-velocity transient) and the last lower (-3.21,
  boundary pinning). Up-gradient drift is a persistent
  process throughout the run, not an endpoint artifact.
  Placeholder-model characterization only.

## Progress update — 2026-12-28 09:50 UTC (position-resolved tumble rate)

- Fine-snapshot gradient run (0.001-min interval, 0.2 min,
  N=10648): direction-change fraction binned by y-position
  (proxy for local concentration) rises from 0.0558 in the
  high-C bin (y -200..-100) to 0.0645 in the low-C bin
  (y 100..200) during the first 0.02 min, then flattens
  toward ~0.055-0.060 as adaptation catches up locally.
  Cells in higher concentration tumble less and cells in
  lower concentration tumble more — the temporal-sensing
  mechanism, confirmed at position resolution. The overall
  run is dominated by the adapted regime, so the net drift
  (9.34 um/min) arises from the residual fraction-adaptation
  offset across the domain. Placeholder-model
  characterization only.

## Progress update — 2026-12-28 09:55 UTC (compute-sanitizer memcheck)

- NVIDIA Compute Sanitizer (memcheck) run on the fixed
  build: `test_temporal_chemotaxis_gpu` passes with
  0 errors, and a full `project_gpu` smoke run of the
  Berg & Brown example (125 cells, 0.05 min, snapshots)
  completes with ERROR SUMMARY: 0 errors. The two resident
  test binaries are host-side (no instrumented API calls)
  and pass as before. The slot_column fix's kernel path is
  memory-clean under sanitizer, beyond the functional tests.

## Progress update — 2026-12-28 10:00 UTC (racecheck)

- NVIDIA Compute Sanitizer racecheck on
  `test_temporal_chemotaxis_gpu`: 5 tests pass, RACECHECK
  SUMMARY: 0 hazards displayed (0 errors, 0 warnings).
  Together with the memcheck results, the fixed kernel path
  is clean under both sanitizers.

## Progress update — 2026-12-28 10:05 UTC (validation tests complete)

- `tests/python/integration/test_validation.py` (previously
  excluded from the final tally): 207 passed. Integration
  accounting is now complete: 378 passed, 12 failed
  (pre-existing test-side schema drift, confirmed by
  signature), 4 skipped; multi-GPU tests error on the
  single A40 as expected. `check-gpu-parity` is a CI
  provenance gate requiring a supplied reference binary
  and hash, not runnable here.

## Progress update — 2026-12-28 10:10 UTC (calibration readiness)

- Calibration from secondary evidence only would be
  indefensible for a reproduction: the only retrieved values
  (run ~1 s exponential, tumble ~0.1 s, turn angle ~70
  degrees) are Wikipedia summaries citing Berg 2004 and
  Wadhams & Armitage 2004, with no uncertainties, no
  swimming speed, and no gradient, adaptation-time, or
  coupling values. The persistence_time placeholder (1.0 s)
  coincides with the secondary mean run duration but was set
  before retrieval; it is not a calibration. No parameter
  was tuned to secondary evidence. A defensible calibration
  requires Berg & Brown (1972) primary measurements.
  Retrieval remains exhausted (nature.com 503 in every
  variant tried this turn).

## Progress update — 2026-12-28 10:15 UTC (gradient formation time)

- Y-profile of the attractant in the wide_fine run: uniform
  1.0 at t=0, boundary layers at t=0.001, and a linear
  2.0 -> 0 profile already at t=0.02, identical (to 3
  decimals) at 0.05, 0.1 and 0.2 min. The imposed gradient
  establishes in ~0.02 min, well before the 1.0-min horizon
  and before most of the run; the first interval's lower
  drift (-5.98 um/min) is therefore the zero-velocity
  transient, not a forming gradient. Placeholder-model
  characterization only.

## Progress update — 2026-12-28 10:25 UTC (domain-size check)

- Doubled domain to [-600,600] um (spacing 60, faces 4 -> 0,
  same gradient slope 1/300 per um, N=10648, 1.0 min):
  drift 4.43 um/min (y=-4.10) vs 9.34 (y=-9.27) in the
  [-300,300] domain. The smaller domain drifts faster despite
  more boundary pinning, because the absolute concentration
  range (0-2, mean 1) keeps fraction C/(K+C) sensitive over
  most of the volume, while the doubled domain (0-4, mean
  2) saturates the fraction over most of the volume. The
  9.34 um/min is not a boundary-pinning artifact; it is the
  fraction-saturation effect already seen in the K and
  absolute-level sweeps. Placeholder-model characterization
  only.

## Progress update — 2026-12-28 10:30 UTC (checkpoint non-perturbation; one-cell nondeterminism)

- The 1.0-min wide run was repeated with
  --checkpoint-interval 0.5 and without checkpointing.
  The two repeats are bit-identical to each other (max
  position difference 0.0 um over 10648 cells), so
  checkpoint writes do not perturb state or RNG. Both
  repeats differ from the original wide_10k run by
  exactly one cell (max 39.67 um, mean 0.0038 um, all
  snapshots through t=0.9 agreeing to 0.01 um): a
  pre-existing GPU nondeterminism in the final step,
  unrelated to checkpointing and to the slot_column fix.
  (Resume requires identical model inputs by design, so a
  split-horizon continue is not supported; the Python API
  exposes only one-shot simulate with checkpoint_interval.)

## Progress update — 2026-12-28 10:35 UTC (gradient direction generality)

- Gradient moved to x (faces xmin=2, xmax=0, identical
  otherwise, N=10648, 1.0 min): drift 11.26 um/min, vector
  (-11.17, 1.13, 0.79) — x-dominant up-gradient, same
  magnitude as the y-gradient run (9.34 um/min, y=-9.27).
  Drift follows the gradient generically; no axis-specific
  bug in the field or motility handling. Placeholder-model
  characterization only.

## Progress update — 2026-12-28 10:40 UTC (check-gpu-memcheck coverage)

- The `check-gpu-memcheck` target's tests
  (`test_column_storage.py` and
  `test_checkpoint.py::test_restart_without_snapshots`) pass
  under Compute Sanitizer via the pytest `--memcheck` flag:
  10 passed. Sanitizer coverage now includes the chemotaxis
  kernel test, a full `project_gpu` smoke run, and the
  Python storage/checkpoint paths.

## Progress update — 2026-12-28 10:45 UTC (step-down adaptation transient)

- Uniform C=1, K=1, p0=0.5, alpha=2, tau_a=0.05 min with
  initial_adaptation=0.75 (above the C=1 fixed point 0.5):
  measured tumble rate falls 93.1 -> 59.0 /min over 0.2 min
  (10,648 cells) against analytic
  60*exp(0.5*exp(-20t)) = 94.3 -> 60.0 /min, within ~1.5%
  in every 0.01-min bin. Adaptation is verified in both
  directions (step-up: 39.1 -> 56.9 vs 38.2 -> 59.4).
  Placeholder-model characterization only.

## Progress update — 2026-12-28 10:50 UTC (make lint equivalent verified)

- The `make lint` gate was run via equivalent invocations
  (GNU make recipe spawning is blocked; the audit binary was
  built with run_make_dry.py): schema, config-schema,
  config-examples, state, links, includes (84 host + 29
  device files) and repository audits all pass; the Python
  API validation passes; the native-contract collection
  collects 75 tests without error; ruff reports "All
  checks passed!" and test_documented_commands passes
  (9 tests). Lint is clean on the current tree.

## Progress update — 2026-12-28 11:00 UTC (Unpaywall: no OA copy exists)

- Unpaywall (via Jina) for doi:10.1038/239500a0 reports
  is_oa=false with no OA locations: no legal open-access
  copy of the 1972 paper exists in its index. Combined with
  the nature.com 503, Karger CAPTCHA and search-engine
  blocks, retrieval is definitively exhausted from this
  node. The paper must be supplied by the user (or network
  access restored) before any primary-value comparison or
  calibration is possible.

## Progress update — 2026-12-28 11:05 UTC (run length vs heading)

- Run length binned by heading relative to the gradient
  (wide_fine run, N=10648): early (t<0.02 min) up-gradient
  runs average 17.43 frames vs 16.74 down-gradient (~4%
  longer); late (t>0.1) 14.07 vs 13.77 (~2%). Up-gradient
  runs last longer in both regimes, confirming the
  temporal-sensing mechanism at the run level. The effect
  is weak because the fraction-adaptation signal is small
  (alpha=2, signal <= ~0.17), consistent with the drift
  being only ~0.8% of swimming speed. Placeholder-model
  characterization only.

## Progress update — 2026-12-28 11:10 UTC (nondeterminism diagnosed)

- The one-cell divergence between identical-seed runs was
  traced to cell ID 2698: bit-identical to t=0.7, fp32
  rounding level (0.005 um) at t=0.8-0.9, then a 39.67 um
  difference appearing in the final interval only. It is a
  single tumble/redraw branch difference in the last step
  (pre-existing GPU nondeterminism, likely atomic ordering),
  not state corruption and not caused by checkpointing or
  the slot_column fix. Immaterial to all drift statistics
  (mean difference 0.0038 um over 10648 cells).

## Status — 2026-12-28 11:15 UTC (all independent work complete)

Retrieval: every route ruled out (nature.com 503, Karger
CAPTCHA, PMC/Europe PMC truncation, BioC broken, Bing/Brave/
Google/scholar.archive.org bot-blocked or rate-limited,
Wayback abuse-blocked via Jina, Unpaywall is_oa=false,
archive.org 404). Engine: slot_column fix + regression test,
all C++ native/GPU, Python, validation, native-YAML and
analysis suites accounted for, memcheck/racecheck clean,
make lint equivalent verified. Numerical verification:
primitives, run lengths (Kaplan-Meier), adaptation
transients both directions, field formation, drift across
gradient strength/level, tau_a, alpha, persistence, K,
horizon, seed, initial adaptation, direction and domain
size, interval and position/heading-resolved mechanism,
checkpoint non-perturbation. Capability gaps (non-uniform
reorientation, finite tumble duration) documented as
evidence-gated deferrals. Calibration readiness assessed:
secondary evidence cannot support calibration. The
reproduction is INCOMPLETE and awaits the paper full text
(supplied by the user or restored network access); no
completion is declared.

## Progress update — 2026-12-28 11:20 UTC (Python authoring path)

- The example's Python model (`build_model()` in model.py)
  produces a model identical to the YAML-loaded model
  (to_dict() equality), and `simulate()` runs it end-to-end
  on the GPU extension: 125 cells, 0.05 min, 7 snapshot
  files. Both input paths for the temporal example are now
  verified (the YAML path was already covered by the
  integration smoke test).

## Progress update — 2026-12-28 11:35 UTC (cross-path reproducibility)

- Drift-speed analysis of the Python-authored run
  (/tmp/py_model_run) and the YAML-authored run
  (/tmp/bb_clean) gives identical results: 53.412 um/min,
  vector (-43.44, -22.044, 21.906), 125 matched. The two
  authoring paths are numerically identical for the
  temporal example (the smoke-horizon metric is
  noise-dominated, as documented; this confirms path
  equivalence, not a paper comparison).

## Progress update — 2026-12-28 11:50 UTC (final native check at HEAD)

- Full native `check` re-run at HEAD (2a54d78): all 14
  binaries pass, including the 7 TemporalChemotaxis tests
  (5 pre-existing + UniformPolarAngleRedrawDistribution +
  RestrictTo2DRedrawStaysInPlane). The two Kokkos-backend
  skips are covered by their _gpu variants. The temporal
  kernel's reorientation branches are now fully tested:
  uniform sphere, uniform polar angle, and 2D restriction.

## Progress update — 2026-12-28 12:15 UTC (memcheck on remaining GPU kernels)

- Compute Sanitizer memcheck on the remaining Kokkos GPU
  binaries: test_diffusion_gpu (5 tests) and
  test_positions_gpu (3 tests) pass with 0 errors.
  test_diffusion_integration_gpu passes all 16 tests with
  2 sanitizer reports, both from
  Components.RecoversAfterAllocationFailure — a test that
  intentionally injects a cudaErrorMemoryAllocation and
  verifies recovery. Those are the injected failure, not
  memory errors. Sanitizer coverage of the GPU suite is
  now complete.

## Progress update — 2026-12-28 12:20 UTC (racecheck complete for GPU suite)

- Compute Sanitizer racecheck on the remaining Kokkos GPU
  binaries: test_diffusion_gpu (5), test_diffusion_
  integration_gpu (16) and test_positions_gpu (3) all pass
  with 0 hazards (0 errors, 0 warnings). Both sanitizers
  now cover the complete GPU test suite.

## Progress update — 2026-12-28 12:30 UTC (memcheck on updated chemotaxis binary)

- Re-ran Compute Sanitizer memcheck on the updated
  test_temporal_chemotaxis_gpu (7 tests, including
  UniformPolarAngleRedrawDistribution and
  RestrictTo2DRedrawStaysInPlane): all pass, ERROR
  SUMMARY: 0 errors.

## Progress update — 2026-12-28 17:30 UTC (primary-source comparison + calibration probe)

- Primary paper recovered locally (5-page scan, no text layer;
  CCITT Group 4 pages decoded via a libtiff-derived C decoder to
  PNG; page 3 confirmed "502"). Source-backed comparison written
  to `docs/berg_brown_source_comparison.md`: Table 1, Table 2
  (verified rows), Table 3, tracking conditions, capillary
  geometry; direct measurements separated from derived estimates
  (drift 2.0/0.9 µm/s under a cos θ assumption; Table 3 expected
  values). OCR ambiguities flagged: Table 2 mean run lengths
  (4 values) dropped by OCR and unrecovered (bounded by Table 3
  up/down means, not invented); AW539 fragment attribution
  probable; unc602 "6+61" likely 6±6.
- Calibrated GPU probe (speed 852 µm/min, persistence 0.0143333
  min, D_serine 60000 µm²/min, faces 2→0, N=10648, seed 42,
  sensing placeholders retained): 1.0 min drift 3.44 µm/min,
  2.0 min drift 3.01 µm/min, vector y-dominant up-gradient in
  every 0.25-min interval (2.2–5.0 µm/min). No horizon trend →
  the ~35× gap to the paper's derived ~120 µm/min is a sensing-
  parameter effect, not a field transient. Sensing calibration
  remains evidence-gated (paper reports no K, τ_a, α).

## Progress update — 2026-12-28 17:40 UTC (sensing discrimination)

- Calibrated probes (speed 852, persistence 0.0143333, D 60000,
  faces 2->0, N=10648, 1.0 min, seed 42): baseline alpha=2,
  tau_a=0.05 -> 3.44 um/min; extreme alpha=4, tau_a=0.2 ->
  6.95 um/min (y-dominant); alpha=0 control -> 0.89 um/min
  (no directional dominance). Drift responds monotonically to
  sensing strength and vanishes without it, but even the extreme
  setting is ~17x below the paper's cos-theta-inferred ~120 um/min.
  Gap is structural or estimate-inflated, not parameter-tunable.
  Independent read-only audit of the comparison doc vs. OCR
  running (subagent bb-source-audit).

## Progress update — 2026-12-28 18:20 UTC (turn_concentration implemented)

- Implemented `temporal_chemotaxis.turn_concentration` (commit 0b83521):
  VMF turn-angle distribution around the current heading
  (`vmf_cos_theta`/`turn_direction` in directions.h; temporal branch
  in movement.h). kappa=0 falls through to the previous uniform
  redraw with identical RNG indices. Schema field appended; generated
  C++/YAML/Python bindings hand-edited (pinned flatc 26.12.11
  unreachable; GitHub release assets blocked). Python Pack/UnPack
  round-trip verified.
- Verification: host primitives ALL PASS (incl. mean cos(theta) =
  coth(k)-1/k); GPU suite 8/8 incl. new
  TurnConcentrationRedrawDistribution (kappa=1.25 mean dot ~0.379,
  kappa=0 ~0). Clean-build probes: kappa=0 drift 3.435402 um/min
  (bit-identical to pre-change baseline); kappa=1.25 drift
  3.147359 um/min, vector (0.76, -2.97, 0.70) — parameter flows.
  (An earlier identical-drift scare was a stale-object build;
  resolved by forced rebuild + debug print, since removed.)
- Remaining discrepancies: drift magnitude (~17x below the paper's
  cos-theta-inferred estimate), finite twiddle duration (0.14 s,
  still instant redraw), Table 2 mean run lengths (unrecovered).

## Progress update — 2026-12-28 18:35 UTC (heading fix; turn angles verified)

- Root cause of the uniform turn distribution: the bias resident
  column is allocated only when motility mode != none, so temporal
  inputs always saw bias_direction = 0 and VMF fell back to uniform.
  Fixed in kinematics.h prepare(): temporal inputs now get the
  normalized live velocity direction. (A stale-object build first
  masked the fix; forced rebuild + debug markers isolated it.)
- Uniform-field end-to-end check (2000 cells, 0.05 min, snapshots
  every 0.001 min; heading changes from motility_vector): kappa=1.25
  -> mean turn 64.35 deg, sd 34.93 deg, 34.0% < 45 deg, 3.8% > 135
  deg (paper Table 1: 68 +/- 36 deg, skewed to small angles);
  kappa=0 -> 90.10 deg, sd 39.56 deg (uniform theory 90 / 39.2).
  The kappa=1.25 mean is slightly below the VMF mean cos-theta
  prediction (~68 deg) because multiple redraws within one
  snapshot interval collapse into one observed heading change.
- kappa=0 gradient drift remains bit-identical to the pre-change
  baseline (3.435402 um/min). GPU suite 8/8.
