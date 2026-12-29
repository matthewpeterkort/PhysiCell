# Berg and Brown run-and-tumble configuration

This example configures the M2 reduced run-and-tumble experiment with
`motility.temporal_chemotaxis`. The [YAML model](model.yaml) and the
[Python model](model.py) describe the same inputs.

Reference: Berg HC, Brown DA. Chemotaxis in *Escherichia coli* analysed
by three-dimensional tracking. *Nature*. 1972;239(5374):500–504.
doi:10.1038/239500a0. The five-page scan is available locally for this
reproduction; Table 1, Table 3, and the Fig. 5 caption values are verified
against it (Fig. 5 marker values remain visual-only digitization). The
numbers in the example below are still placeholders; paper-measured values
and calibrated probe parameters are recorded in the section
"Calibrated sensing-law probes" at the end of this file.

## Modeling placeholders

All numerical values are placeholders or numerical conventions chosen to make
the experiment runnable and are expected to be replaced when evidence is
supplied.

- **Domain and geometry:** 3D box `x, y, z ∈ [-100, 100] µm` with 20 µm voxel
  spacing. This is a computational box assumption, not an assay chamber
  dimension from the paper.
- **Attractant gradient:** declared substrate `attractant` (dimensionless
  concentration placeholder). The initial field is uniform at `1`, with fixed
  faces `ymin = 2` and `ymax = 0` so diffusion relaxes to an imposed linear
  gradient along `y`. The diffusion coefficient `1000000 µm²/min` is a
  numerical placeholder chosen to equilibrate the gradient quickly over this
  box; no decay or uptake is modeled.
- **Temporal chemotaxis parameters:** receptor half-saturation `K = 1`,
  adaptation time `τ_a = 0.05 min` (3 s), tumble response `α = 2`, and initial
  adaptation `p_0 = 0.5`. The initial adaptation is an explicit per-type input
  (the engine default is `0.0`). Choosing `p_0 = 0.5` is a reduced-model
  modeling choice: in the uniform initial field `C = 1` with `K = 1`, the
  adaptation fixed point is `f(C) = 0.5`, so cells start adapted rather than
  carrying the artificial uniform `s = +0.25` transient that `p_0 = 0.25` would
  produce. The remaining initial adaptation transient is correspondingly
  slightly shorter (and the uniform-control case starts at a stationary tumble
  rate). These are reduced-model placeholders, not fitted values and not
  paper measurements. Temporal mode samples the attractant field and does not
  combine with spatial chemotaxis or `migration_bias`; both are left unset
  (validation rejects enabled combinations).
- **Motility scale:** `speed = 1200 µm/min` (20 µm/s) and
  `persistence_time = 0.0166667 min` (about 1 s). These are order-of-magnitude
  placeholders, not paper measurements. `dt_mechanics = 0.0001 min` resolves
  the run and tumble timescales; the default 0.1 min step would be
  coarse-grained. Reorientation is instantaneous by default: on a redraw the primitive
  draws a direction from the existing 3D direction law and sets the velocity
  immediately. A finite between-tumble pause is available via
  `temporal_chemotaxis.twiddle_time` (mean twiddle duration, exponential),
  which holds the heading with zero velocity; the example leaves it unset.
  Every cell starts with zero motility velocity (`motility_vector` defaults to
  zero and is not seeded with a heading), so its first velocity appears at its
  first reorientation event; this matches the legacy motility convention. The
  resulting one-time initial pause before the first redraw is of order the
  tumble-time mean (`τ_run` here, about 0.017 min), not a between-tumble pause.
- **Horizon and output:** `max_time = 0.05 min` with snapshots every
  `0.01 min` in `output/berg_brown_chemotaxis`. The horizon and snapshot
  interval are measurement-window placeholders for a drift-speed comparison.
  Verified limitation: at the placeholder speed (1200 µm/min) and
  persistence time (~1 s), a run length is ~20 µm, so horizons much
  longer than ~0.05 min push cells to the box faces (986/1000 cells are
  pinned at ±100 µm by 1.0 min in a 1000-cell test), which corrupts
  drift measurements. Longer horizons need a larger domain and a
  rescaled gradient.
- **Drift metric:** [drift_speed.py](../../tools/analysis/drift_speed.py)
  matches cells by ID between snapshot endpoints. Its drift speed is the norm
  of the mean matched-cell displacement divided by elapsed time, reported in
  the run's space/time units (`µm/min` here); it is not a mean of individual
  cell speeds. The tool also reports mean path speed and the coherence ratio
  between the two. This endpoint affine drift metric includes the initial
  zero-velocity transient (cells remain stationary until their first redraw),
  which is a documented limitation of the metric for short horizons.
- **Initial placement:** a deterministic 5 × 5 × 5 lattice of 125 `bacterium`
  cells, origin `[-20, -20, -20]`, spacing 10 µm, shuffled with `seed: 17` and
  `options.seed: 17`.
- **Neutral cell placeholders:** the live cycle has transition rate 0, death
  rates are 0, cell-cell adhesion/repulsion and spring attachment elasticity
  are 0, and automatic spring adhesions are off. Growth, death, uptake and
  cell-cell mechanics are out of scope for this comparison.

Adaptation `p` is runtime-resident; it is saved in checkpoints and is not a
snapshot observation column.

## Validate and run

From the repository root with a GPU build:

```sh
./project_gpu --validate examples/berg_brown_chemotaxis/model.yaml
./project_gpu examples/berg_brown_chemotaxis/model.yaml --snapshots on
```

With the Python package and a matching GPU backend, build and run
`build_model()` from [model.py](model.py) or load the YAML with
`pc.Model.from_yaml("examples/berg_brown_chemotaxis/model.yaml")`.

## GPU smoke test

[test_berg_brown_example.py](../../tests/python/integration/test_berg_brown_example.py)
is a GPU-marked smoke test of this example. It copies the YAML to a temporary
directory, shortens `max_time` to `0.005 min` with snapshots every `0.002 min`
(keeping `dt_mechanics = 0.0001 min`), and launches the repository-root
`project_gpu` with compact snapshots, capacity `512` and a 60 s timeout. It
checks the deterministic 125 `bacterium` cells and IDs, no deaths, a final time
within one mechanics step of the shortened horizon, finite moved positions and
a finite `attractant` field, then runs the matched-ID drift-speed analysis with
a `bacterium` filter and checks the frame times, 125 matches, zero exclusions,
finite drift and path speeds in `micron/min`, and coherence ratio bounds. The
shortened horizon covers the run and analysis pipeline only, not a production
drift measurement or biological validation.

With a built `./project_gpu` and the Python test environment:

```sh
python -m pytest -q --require-gpu tests/python/integration/test_berg_brown_example.py
```

On the Phoenix GPU test bridge, verify physical GPU 1 with
`python3 /sandbox/.local/bin/physicell-gpu-test.py gpu`, take a snapshot and
save its returned job ID as `JOB_ID`, then build and run on that same job:

```sh
python3 /sandbox/.local/bin/physicell-gpu-test.py gpu
python3 /sandbox/.local/bin/physicell-gpu-test.py snapshot
JOB_ID=<snapshot-job-id-from-response>
python3 /sandbox/.local/bin/physicell-gpu-test.py run "$JOB_ID" -- \
  make -j4 BACKEND=cuda KOKKOS_ARCH=HOPPER90 CUDA_DEV_ARCH=90 project_gpu
python3 /sandbox/.local/bin/physicell-gpu-test.py run "$JOB_ID" -- \
  python3 -m pytest -q --require-gpu tests/python/integration/test_berg_brown_example.py
```

Reuse the same job ID after that build and take a new snapshot after any source
change.

## Calibrated sensing-law probes

The example above is a placeholder smoke configuration. The
reproduction's calibrated sensing-law probes use
`level_response` (steady-state absolute-level response) plus a
run-start memory term (`rate_response`, `signal_scale`,
`rectified_response`; memory equilibrates on first evaluation),
with paper-calibrated motility (`speed = 852 µm/min`,
`persistence_time = 0.0143333 min`, `K = 1` as a labeled
assumption). Both attractants use non-rectified memory terms (see below).
Probe configs are node-local research artifacts, not
committed; results are summarized here.

Targets are paper measurements unless marked derived. Table 3
comparisons use completed runs classified by net displacement
(up-gradient = toward the high-concentration face), long
1.0-min windows, CUDA. Earlier short-window hazard ratios
(serine 1.576, aspartate 1.306) were window artifacts and are
retracted; the hazard estimator is not a calibration target.

| Candidate | rectified | level | rate | scale | Up/down ratio (3 seeds) | Up / down means (s) |
|---|---|---|---|---|---|---|
| Serine (exponential profile, L=400 µm) | **false** | 1.5 | 1.8 | 0.030 | 1.544–1.558 (paper 1.56) | 2.18–2.20 / 1.41–1.42 (2.19 / 1.40) |
| Aspartate (exponential profile, L=400 µm) | **false** | 0 | 2 | 0.035 | 1.328–1.334 (paper 1.34) | 1.045–1.049 / 0.785–0.787 (1.07 / 0.80) |

The exponential profile (mean C ≈ 1.0, mean log-gradient
2.5 mm⁻¹) is an assumed proxy for the capillary profile of
Futrelle & Berg (1972, *Nature* 239:517, doi:10.1038/
239517a0, eq. 4), whose full text is unavailable. Both attractants' earlier rectified calibrations left means
long (aspartate ~10%; serine ratio −2.4%). The offset was
rectification: it clamps negative fraction changes to zero,
so down-gradient runs sit at the baseline hazard in every
field family, `K`, and adaptation time. Non-rectified memory
sensing lets falling concentration raise the hazard, as the
paper's down-means (aspartate 0.80 s, below the 0.86 s
control) require. Aspartate (non-rectified rate 2) puts all
three exponential-profile observables within 2.5% of paper
across three seeds. Serine also moves to non-rectified, at
a higher level term (β=1.5, rate 1.8): all three
exponential observables fall within 1% of paper and the
homogeneous response rises to 3.34× at normalized C=8 and
3.70× at C=32, bracketing the paper peak of 3.64 (the
10⁻² M decline remains unmodeled and provisional pending an
independent visual re-check). Calibrated ratios are
profile-robust under the completed-run estimator (serine
1.49–1.56, aspartate 1.27–1.33 across exponential,
erfc-diffusion, finite-mouth-radius cylindrical, and
depleting finite-capillary profiles), while absolute means
are profile-sensitive. The depleting-capillary check
(assumed tube length 500 µm, finite-difference benchmark)
confirms the geometry closure for both new pairs
(aspartate 1.06/0.81 s, ratio 1.30; serine depleting ratio
1.50 under the previous calibration). Aspartate is flat at
level 0 in homogeneous media (structural: no signal in a
uniform field) and non-rectification provably leaves the
homogeneous response unchanged; a level term of 0.15 trades
a paper-like 1.07–1.13× response against worse Table 3 means.
Drift (increment estimator, seeds 42/7/123, ±300 µm domain):
serine 1.190 ± 0.021 µm/s with the new pair (1.584 ± 0.027 with
the previous rectified calibration), aspartate 0.830 ± 0.008 µm/s
with the non-rectified pair, vs paper-derived ~2.0 and
~0.9 µm/s (derived assuming run-length bias proportional
to cos θ, not direct measurements). Drift is strongly
domain-dependent: in a ±600 µm domain with sensing frozen,
serine drift rises to 1.684 µm/s (seed 42; interior-only 1.889)
and the inclination-implied drift is 1.98 µm/s, while the
Table 3 ratio is preserved (1.538 vs 1.56). Aspartate shows
the same pattern (drift 0.835 → 1.079 µm/s in ±600 µm,
interval 0.002, cadence-validated; inclination-implied 1.31
µm/s) but its Table 3 means are domain-robust (cadence-
corrected 1.045 / 0.794 s, ratio 1.314), because its level
term is 0 — serine's mean shift in ±600 µm is its level
term sampling a wider absolute-concentration range.
Boundary censoring therefore accounts for much of the ±300 µm
drift shortfall; absolute Table 3 means, by contrast, match
best in ±300 µm for serine.
The new serine pair trades drift for Table 3 and
homogeneous-amplitude accuracy; the drift target is
assumption-limited and not a fit target. See
`research/big600_serine_finding.md`. All calibration probes used
`turn_concentration: 0` (uniform redraws, measured turn angle
~90°, not the paper Table 1 value of 68 ± 36°). A
single-variable test with `turn_concentration: 1.0` (sensing
frozen) reproduces the paper turn angle (69.7 ± 36.8°) with no
Table 3 cost, but lowers serine drift to 1.45 µm/s — the turn
law cannot explain the drift gap; it lies in the cos θ
derivation or the sensing law's inclination dependence.
