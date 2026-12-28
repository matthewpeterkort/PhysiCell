# Design: non-uniform turn-angle distribution for temporal chemotaxis

Status: **design only — no engine code changed.** Written under the
`design-engine-features` skill. Awaits user authorization before
implementation. Target: Berg and Brown (1972), Nature 239:500–504,
Table 1 / Fig. 3 — wild-type mean change in direction from run to run
68 ± 36°, distribution skewed toward small angles (random
reorientation would give mean 90°, SD 39.2°). The engine currently
redraws uniformly on the sphere (`random_unit_direction`), measured
mean turn angle 90.04°.

## First capability that cannot express the hypothesis

`compute_motility`'s temporal branch (`src/core/simulation/mechanics/
motion/movement.h`, lines 42–99) redraws via
`random_unit_direction(uniform(1), uniform(2), ...)`: a new direction
uniform on the sphere, **independent of the current heading**. Any
turn-angle distribution (skewed toward small angles) is therefore
inexpressible. The non-temporal random branch has the same form;
the hypothesis is scoped to the temporal-chemotaxis branch first.

## Owner and boundary

- **Quantity**: turn concentration κ (dimensionless, ≥ 0) — a
  per-cell-type coefficient of the temporal-chemotaxis equation,
  like `half_saturation`. Units: none. Lifetime: model input only
  (no persistent state, no division/relocation concerns).
- **Writer**: input lowering (FlatBuffers schema → shared model
  preparation → `gpu_motility_input`). **Consumers**: the temporal
  redraw in `compute_motility`.
- **Invariant a test protects**: κ = 0 reproduces the current
  uniform-sphere redraw exactly (disabled case); κ > 0 samples the
  new heading from a von Mises–Fisher (VMF) distribution centred
  on the current heading, with mean cos θ = L(κ) = coth κ − 1/κ.

## Mechanism (smallest design)

1. **Primitive** — new `PC_HOST_DEVICE` function in
   `directions.h`, e.g. `turn_direction_from_heading(current, u1, u2,
   kappa, restrict_to_2D, out)`:
   - κ = 0: fall through to `random_unit_direction` (bit-compatible
     with today, including the 2D case).
   - κ > 0 (3D): sample `t = cos θ` by exact inversion of the VMF
     marginal, `t = (1/κ) ln(e^{−κ} + u1 (e^{κ} − e^{−κ}))`
     (numerically stable form via `expm1`); azimuth uniform in
     [0, 2π). Build an orthonormal basis `(e1, e2)` around the
     current heading and place the new direction at polar angle
     arccos(t), azimuth 2π·u2.
   - Planar (`restrict_to_2D`): defer — von Mises on a circle
     needs rejection sampling; keep uniform until separately
     scoped. Documented limitation, not a silent fallback.
2. **Parameters** — `turn_concentration` under
   `temporal_chemotaxis` in the FlatBuffers schema, YAML, and
   Python model; default 0 (uniform, backward compatible).
   Reject negative values at preparation. Both native input paths
   (Python `build_model()` and direct YAML) exercised.
3. **No new state, no kernel change**: κ rides the existing
   `gpu_motility_input` parameter block; the temporal branch
   already receives the current heading via `input.bias_direction`
   (verify at implementation time — if the current heading is not
   in the input struct, add it; it is already used by the bias
   branches below the temporal branch).
4. **Calibration**: κ fit to the paper's mean turn angle only:
   mean cos θ = 0.375 (68°) ⇒ κ ≈ 1.25. The SD is then a check,
   not a fit target: VMF(κ=1.25) predicts SD(θ) ≈ 31° vs. the
   paper's 36° — close, imperfect; record honestly. Do not add
   a second parameter (e.g. Beta) without a distribution shape
   beyond mean/SD in the source.

## Verification (skill table)

- **Primitive**: κ = 0 → uniform (mean cos θ ≈ 0, mean θ ≈ 90°);
  κ = 1.25 → Monte-Carlo mean cos θ ≈ 0.38 ± sampling error;
  κ large → θ → 0; precision: fp32/fp64 agreement.
- **Coefficient**: disabled case (κ = 0) numerically identical to
  current drift probe (3.44 µm/min baseline, same seed); enabled
  case shifts the measured turn-angle mean toward 68° in a focused
  uniform-field run (N large, short horizon).
- **Regulator**: units (dimensionless), sampling time (per redraw,
  same RNG purpose index as today), invalid input (κ < 0) rejected.
- **Backend**: CUDA GPU suite (`test_temporal_chemotaxis_gpu`)
  plus CPU build check; no snapshot format change (κ is input,
  not state) — checkpoint compatibility unaffected.

## Out of scope (unchanged deferrals)

- Finite twiddle duration (0.14 s) — still instant redraw.
- Sensing-law change (drift magnitude gap) — separate decision.
- Planar von Mises turn distribution.
