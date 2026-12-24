# Epithelial mechanics progress

## S1 mechanics before calibration

**S1 is open.** The [current experiment](../examples/epithelial_mechanics/mdck_islands/experiment.yaml) uses one law for both densities. The [plan](epithelial-mechanics-plan.md) defines the 33 comparisons. Four islands per density leave five contrasts indistinguishable from zero at the original repeatability limits. Keep those limits fixed. S2 waits for S1.

The [original report](https://github.com/matthewpeterkort/PhysiCell/blob/5477c55499996a1c2fd7dcbb0b339c705e8b3e2b/docs/epithelial-mechanics-report.md), [attempt log](https://github.com/matthewpeterkort/PhysiCell/blob/5477c55499996a1c2fd7dcbb0b339c705e8b3e2b/docs/epithelial-mechanics-progress.md) and [manifest](https://github.com/matthewpeterkort/PhysiCell/blob/5477c55499996a1c2fd7dcbb0b339c705e8b3e2b/examples/epithelial_mechanics/mdck_islands/results/manifest.json) preserve the exploratory runs. The historical audit verified 496 GPU trajectories and 495 score records. The previous sheet passed 10 checks, failed 18 and left 5 unresolved.

All eight islands appeared in that investigation. For the authorized follow-up, fit only to islands 01–03 at both densities and reserve both island04 movies for evaluation. This is retrospective. Use only the opening phase image and mask for initialization. Never use later masks, motion or force maps to drive the simulation.

## Development and verification

| ARC jobs | What changed | Result |
| --- | --- | --- |
| 11833617, 11833645 | Finite basal force budget for protrusion, directed migration and paired contraction. | 26 native checks and eight fixed cases. |
| 11833659, 11833675 | A mismatched starting strain caused an artificial drop by minute 10. | Excluded the first pilot. Reran with consistent starting and continuing strain. |
| 11833702, 11833709 | Local crowding, exposed perimeter and sheet tension affect resistance and mechanical balance. | 33 native checks and 16 cases. |
| 11833720, 11833721, 11833734 | Packing and growth controls. | Repeated analysis after a Python archive API mismatch. |
| 11833746, 11833747 | Combine the mechanisms in both arms. | Density dependence recovered. Dense islands still lost area. |
| 11833844, 11833846 | Register only the initial island. | Speed improved. The low-density edge expanded too far. |
| 11833905, 11833906 | Compare coating extent and resistance to spreading on six development islands. | The opening-area disk gave the lowest joint error in this batch. Adopt this shared candidate. |
| 11834020, 11834022 | Build native equilibrium seeding and capture-time substrate reaction. | 509 of 513 integration cases passed. Four tests still used older input conventions. |
| 11834024, 11834025 | Rerun six development islands plus step, force-recruitment and drag controls. | Native starting-load errors below 7 × 10⁻⁸ relative over each island. Maximum relative reaction error across 216 frames was 2.27 × 10⁻⁵ against independent reconstruction. |
| 11834032 | Fix input access and retest four failures plus related validation cases. | 16 passed. The remaining test imported the protocol plate in addition to a single mother. |
| 11834043 | Explicitly disable the imported plate in the one-mother case. | The restored native test passed. |
| 11834044, 11834046 | Evaluate the frozen baseline at both densities and all three seeds. | All 24 GPU runs and the matched analysis completed. The largest relative native reaction error was 2.22 × 10⁻⁵ across 432 frames. |

The last development run at seed 17 predicted low and high speed of 0.320 and 0.078 µm/min against 0.335 and 0.084 measured. RMS traction was 68.9 and 37.8 Pa against 67.8 and 35.6 Pa. Mean equivalent-radius changes were +5.18 and −0.86 µm against +1.03 and +0.43 µm. The averages alone do not meet the full spatial and temporal criteria.

## Locked evaluation

Locked 2026-12-24 19:06 UTC, before evaluating the reserved pair. SHA-256 of the complete experiment is `f9f5f821fe4b47e0352c570446b816bfb7fd1f2dbb8d20c99b4a3973113a65b3`. The FP32, 32-bit-slot A40 executable has SHA-256 `62581c800d405196c6c5ea3a1958670c5e201ec4cd612f80e394cadbfa4aea01`. Use the baseline record on all eight islands with seeds 17, 29 and 43 over 170 minutes. Keep the two reserved islands out of any subsequent selection. Report both arms and the density contrast over all 18 images and 17 movement intervals.

### Result

**21 checks within scale, 9 failed and 3 unresolved.** All three RMS traction checks passed. Averaging within islands and then across islands gave the following means. The actual scores use every time and spatial bin.

| Readout | Observed low | Model low | Observed high | Model high |
| --- | ---: | ---: | ---: | ---: |
| RMS traction (Pa) | 72.18 | 66.32 | 36.51 | 36.54 |
| RMS speed (µm/min) | 0.336 | 0.312 | 0.105 | 0.078 |
| Change in equivalent radius (µm) | +4.39 | +4.10 | +0.53 | −1.06 |
| Mean normal stress (Pa) | 108.3 | 103.6 | 97.8 | 66.4 |

The reserved low-density island had 85.25 Pa RMS traction against 61.61 predicted. The reserved high-density island moved at 0.166 µm/min against 0.083 predicted. Neither pair should be used to retune the model.

| Failed comparison | Arm | RMS error | Limit |
| --- | --- | ---: | ---: |
| Change in equivalent radius (µm) | high | 1.734 | 0.5895 |
| RMS speed (µm/min) | low | 0.04277 | 0.03236 |
| Radial velocity (µm/min) | low | 0.06614 | 0.05038 |
| Radial velocity (µm/min) | contrast | 0.06787 | 0.05191 |
| Velocity correlation | low | 0.04885 | 0.04845 |
| Radial traction (Pa) | high | 1.349 | 1.219 |
| Mean normal stress (Pa) | high | 34.73 | 21 |
| Mean normal stress (Pa) | contrast | 32.6 | 24.37 |
| Maximum shear (Pa) | low | 21.47 | 15.92 |

The area, boundary-shift and radial-traction contrasts are unresolved. The radial-velocity and mean-normal-stress contrasts also fall inside the experimental uncertainty around zero, and their prediction errors exceed the limits. Even perfect predictions cannot establish all five density effects from these eight islands under the frozen rule.

### Dense edge and stress

The follow-up used only the high-density development islands and the three existing seeds. It changed no settings. In the first image, before motion, RMS traction is 39.65 Pa against 39.14 measured. Normal stress is already low at 79.3 Pa against 96.9 inferred from the measurements. Matching force magnitude does not determine its spatial distribution.

| Time (min) | Measured radius change (µm) | Simulated change (µm) | Simulated change with holes filled (µm) | Observed normal stress (Pa) | Simulated normal stress (Pa) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 | 96.9 | 79.3 |
| 10 | −0.15 | −0.75 | −0.71 | 97.7 | 76.7 |
| 170 | +1.21 | −0.98 | −0.41 | 89.0 | 55.2 |

Integrating the free arcs independently reproduced the native occupied area within 2 × 10⁻⁷ relative error at the five sampled times. Filling holes removes 0.57 µm of the final 2.19 µm discrepancy. The exterior still retreats. With the same kinetics and initial state in the compact controls, changing only the coating from the nominal radius to the opening-area estimate shifted the mean radius change from −0.79 to −1.70 µm. Halving the timestep on island01 changed the mean shift by 0.14 µm and the mean normal stress by 0.09 Pa.

Reconstructing stress from the recorded traction recovered the archive within 0.11 Pa per radial bin at these three times. Splitting the simulated forces showed that the contribution from net cell reactions fell from 26.8 to 10.9 Pa. Paired contractions contributed 52.5 Pa initially and 44.3 Pa at 170 minutes. Together they reproduce the full calculation. The local and ARC solutions differed by at most 0.073 Pa per bin in this check.

**S1 remains a partial benchmark.** These checks found no reusable force-balance or geometry defect. Measurements of the adhesive boundary and initial contractile state would help separate the remaining explanations. The nominal pattern and starting mask are proxies. More independent islands or a separately justified equivalence margin would be needed to resolve the weak contrasts. Keep the evaluation fixed.
