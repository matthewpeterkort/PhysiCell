# S2 · E-cadherin blockade in MDCK islands

Does weakening adhesion increase motion and accelerate rearrangement while cell
shape changes little? [Bera et al. (2026)](https://pmc.ncbi.nlm.nih.gov/articles/PMC13582967/)
address this with DECMA-1 in Figures 1 and 2. The separate EGTA series has its
own sham and clock and is outside this benchmark.

[experiment.yaml](experiment.yaml) defines one observation protocol, `s2_decma1`.
Select a cohort with `experiment.yaml#sham` or another record name and retain
the shared protocol and comparison. These are study metadata for preparation.
There is no runnable model or acceptance command yet. [Issue #23](https://github.com/matthewpeterkort/PhysiCell/issues/23)
gates the matched ARC baseline on S1 passing or an explicit change to the
[study order](../../../docs/epithelial-mechanics-plan.md).

## Evidence and sample identity

Start with [Source Data](https://pmc-oa-opendata.s3.amazonaws.com/PMC13582967.1/41467_2026_76793_MOESM14_ESM.xlsx).
[sources.csv](sources.csv) records the byte count and SHA-256 computed from
the PMC copy, plus the published metadata from the
[Dryad v3 file list](https://datadryad.org/api/v2/versions/454899/files).
The [Dryad README](https://datadryad.org/dataset/doi:10.5061/dryad.m37pvmdjf)
describes the ZIP contents. Archive bytes and member paths remain unverified.
Keep data outside Git and check sizes and hashes before extraction.

| Workbook sheet and rows | Observation | Dryad counterpart |
| --- | --- | --- |
| Figure 1, 8–32, 71–74, 85–88 | MSD, long-lag exponent and self diffusivity by island | Series 1a nuclear GFP, StarDist 0.3.0 masks and MATLAB centroid tracks |
| Figure 1, 98–101 and Supplementary Figure 3 | Relaxation time and scattering curves | Series 1a phase contrast images |
| Figure 1, 111–207, 318–321, 326 onward | Voronoi shape time series, steady means and distributions | Series 1a nuclear centroids |
| Supplementary Figures 1 and 4 | Density in cells/mm² and boundary-based shape | Series 1a nuclear counts and Cellpose 3.0.7 boundaries with five-pixel moving average |
| Figure 2, 158–253 and 260–263 | RMS traction and steady means | Series 1a bead and reference stacks, displacement fields and finite-thickness Fourier traction microscopy |
| Figure 2, 3–94 and 99–148 | End separation in µm and initial recoil by site | Ablation 1b displacement fields and `DECMA_vs_Vir.xlsx` on separate bead-free cultures |

Use (dose, island label) for the four independent monolayers per dose.
Workbook columns B–F in the scalar tables follow the YAML dose order.
The 0 µg/mL sham undergoes the same proliferation inhibition, divalent-ion-free
wash and medium change as every treated group. Compare each dose with this
shared sham. Repeated island numbers across arms imply no pairing. Report
individual islands, group means and between-island SD. Keep ablation positions
local to dose and assay. Site counts come from Figure 2g and do not establish
independent culture counts.

Before scoring, reconcile each ZIP's README.txt, ExperimentalSettings.txt and
position map with the workbook. Verify pixel calibration, track gaps, boundary
exclusions, missing frames and site-to-culture IDs. Leave unmatched identities
unresolved. Time zero is treatment, so frame zero is at 90 min. Convert hours
to minutes by multiplying by 60 and µm²/h to µm²/min by dividing by 60.
Shape ends at 1530 min and the published traction series at 1515 min. Do not
pad traction. For ablations retain seconds relative to the cut within the
12–21 h treatment window.

## Offline track measurements

Run `python -m pytest -q tests/python/tools/test_s2_adhesion.py` from the
repository root. The checks use the local protocol and synthetic tracks.
They require no archive downloads or simulator.

For each (dose, island) separately, supply rows of
`(segment_id, frame, x_px, y_px)`. Use a unique nonnegative integer ID for
each continuous cell identity within that sample. Start a new ID at a known
break or uncertain linkage. Omit missing observations and retain the original
zero-based frame indices. Duplicate segment/frame pairs are invalid.

For example, this synthetic track moves five pixels per frame. Replace the
illustrative pixel size with verified µm per pixel before measuring data.

```python
import numpy as np
from physicell.composition.sources import read_input
from physicell.microscopy import track_msd

study = read_input("examples/epithelial_mechanics/adhesion/experiment.yaml", whole=True)
protocol = study["protocol"]
clock = protocol["imaging"]
motion = study["comparison"]["fluidity"]
lo, hi = motion["msd"]["lag_min"]
rows = [(7, i, 3 * i, 4 * i) for i in range(clock["frames"])]
curve = track_msd(
    rows, **clock, pixel_um=0.5,
    window_min=protocol[motion["msd"]["window"]],
    lag_min=np.arange(lo, hi + 1, clock["interval_min"]),
    fit_min=motion["gamma2"]["log_log_fit_lag_min"],
)
```

Both endpoints must fall within 240–1440 min inclusive. At each requested
whole-frame lag (`lag_min`, 15–375 min), average squared 2D displacements
(`msd_um2`) over all valid pairs (`pair_counts`). A longer track can contribute
more pairs. Within a verified segment, missing intermediate frames allow a
pair only at its actual elapsed time. There is no interpolation. An empty bin
has count zero and NaN MSD. Stationary pairs contribute zero.

`gamma` is the dimensionless ordinary least-squares slope of log MSD against
log lag with a fitted intercept. Each finite positive MSD bin from 150 through
375 min gets equal weight. Fewer than two eligible lags gives NaN. The same
fit is available as `msd_exponent(lag_min, msd_um2, fit_min=...)` in
`physicell.microscopy`. Pair weighting, gap handling and fit weighting are
provisional pending verification against the authors' analysis. External-data
validation and the S1-gated matched ARC baseline remain outstanding.

## Joint comparison

Use the published means in YAML as reference values. Check all four contrasts
against sham together. A reversal fails the corresponding directional check.
A missing readout or unresolved tolerance keeps the benchmark open.

- **Fluidity.** For 4–24 h tracks average squared 2D displacement over valid
  origins and cells at each lag. Compare the full MSD curve and its log-log
  slope γ₂ over 2.5–6.25 h. Both γ₂ and long-time self diffusivity
  Dₛ = lim MSD(Δt)/(4Δt) should increase. Use Figure 1e until the finite-lag
  estimator is verified. The extreme-dose mean ratio is about 5.99, so a
  strict sixfold cutoff would reject the workbook itself.
- **Rearrangement.** Use the authors' differential dynamic microscopy (DDM)
  relaxation time. From phase contrast image differences recover the
  azimuthally averaged scattering function at 1/k₀ = 17 µm (Methods, Eq. 4).
  Its decay to 1/e should occur earlier at each dose than in sham. The last
  two doses need not be ordered. Verify the image window before recomputing.
  Direct neighbor exchanges could help diagnose sliding, but the workbook
  supplies no exchange-rate cutoff.
- **Shape.** Compute q per nuclear Voronoi cell using perimeter in µm and
  area in µm². Compare island means over 23–24 h and the full steady P(q).
  Check the Cellpose result separately. The largest absolute shift in mean q
  from sham is 0.02982. This describes the data and does not establish
  equivalence. Neither a significance test nor the jamming value 3.8 defines
  an acceptable shape error.

Null tolerances require a documented decision from replicate variability and
measurement uncertainty before evaluating a model. Check density, steady RMS
traction and first-eight-second recoil alongside the three outcomes. Recoil
estimates line tension only under a constant-viscosity assumption. Preserve
the elevated low-dose recoil even though there is no monotone force trend.

## Mechanical distinction

For future paired diagnostics hold starting geometry, seed, motility, substrate
coupling and proliferation fixed. Reduce normal attraction alone and check
separation force at fixed spacing. Separately reduce resistance to relative
tangential motion at fixed attraction and check slip speed under equal shear.
The pair setting `cell_cell_adhesion_strength` controls attraction. Substrate
drag resists motion relative to the gel. Neither specifies junctional sliding
resistance. An independent dissipative law and a dose-to-mechanics mapping
remain unresolved. DECMA-1 may affect both mechanisms.
