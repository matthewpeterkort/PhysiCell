# S1 · What the MDCK islands establish

**S1 is blocked.** The model misses speed, traction and shear. There is
also a limit in the evidence itself. For five of eleven density contrasts,
predicting no difference is already within the variation between islands.
The [plan](epithelial-mechanics-plan.md) requires resolved contrasts, so
even exact simulated trajectories could not clear every check on these
data. S2, S4, S3, S5 and S6 remain queued in that order. No Slurm jobs
are active.

**One result survived the numerical controls.** The original disk model
barely distinguished the low- and high-density groups in the spatial
correlation of motion. With shared interfaces, resistance to relative
motion and area-dependent propulsion, the error in that difference fell
from **0.174 to 0.063**, inside the predeclared 0.081 scale. All three
seeds, the half timestep and two alternate segmentations at seed 17
gave the same verdict. The absolute correlations still fail in both
groups. One of the 16 ways to leave out an island from each group
increased the error to 0.083. This is a retrospective result on the
eight available islands. No parameters were fitted.

![The 33 checks for the disk and two sheet models](../examples/epithelial_mechanics/mdck_islands/results/s1-verdicts.png)

## What was measured

[Saraswathibhatla, Galles and Notbohm](https://www.nature.com/articles/s41597-020-0540-5)
provide four [low-density](https://doi.org/10.6084/m9.figshare.12158757.v1)
and four [high-density](https://doi.org/10.6084/m9.figshare.12158784.v1)
cell islands. Each contributes 18 images and 17 displacement intervals
from 0 to 170 minutes. Time starts at the first image. A final solver
record at 170.1 minutes is excluded. Both groups share experimental
conditions within an arm and may share batch effects. Each island counts
once. Seeds are averaged within islands. Treatments and their controls
are outside this density comparison.

All values below are means across time and islands, with equal weight
over radial bins for stress. Each entry shows **low / high**. The
original engine is this repository at `b53074b`. No stock upstream
comparison or claim of superiority is made. The two sheet columns
share identical image inputs and area-dependent propulsion. Only the
last column adds internal resistance.

| Quantity | Measured | Original disk | Sheet | Sheet with relative drag |
| --- | ---: | ---: | ---: | ---: |
| RMS speed, µm/min | 0.336 / 0.104 | 0.235 / 0.171 | 0.267 / 0.132 | 0.112 / 0.075 |
| Velocity correlation at 25–50 µm | 0.494 / 0.183 | 0.076 / 0.078 | 0.214 / 0.211 | 0.587 / 0.375 |
| RMS traction, Pa | 72.18 / 36.51 | unavailable | 6.85 / 5.69 | 6.71 / 5.02 |
| Outer radial traction, Pa | −8.76 / −9.48 | unavailable | −0.97 / −1.00 | −1.64 / −1.48 |
| Mean normal stress, Pa | 108.27 / 97.79 | unavailable | 12.13 / 7.83 | 20.22 / 13.76 |
| Maximum shear, Pa | 89.28 / 41.03 | unavailable | 9.84 / 7.35 | 11.82 / 8.34 |

The [complete comparison](../examples/epithelial_mechanics/mdck_islands/results/dragarea-scores.csv) has **10 within scale,
18 failed and 5 unresolved** across the low arm, high arm and difference.
The test uses every specified time and bin, so the means alone do not
determine the verdict. The [curves](../examples/epithelial_mechanics/mdck_islands/results/s1-current.png),
[residuals](../examples/epithelial_mechanics/mdck_islands/results/s1-current-residuals.png), [island errors](../examples/epithelial_mechanics/mdck_islands/results/islands.csv)
and [all arm and contrast profiles](../examples/epithelial_mechanics/mdck_islands/results/profiles.csv) preserve that detail.

The [time dependence](../examples/epithelial_mechanics/mdck_islands/results/joint.csv) also differs.
At the first seed, successive velocity
fields have mean normalized dot products of 0.68 / 0.68 in the model and
0.69 / 0.38 in the images. The low group preserves its direction much
longer than the high group in the measurements. The modeled groups are
nearly indistinguishable on this check. Recompute this diagnostic with
`joint.py CACHE reacharea dragarea`.

## What changed and why

1. **Starting geometry.** Disks at the measured centers left 13.3% and
   12.1% of the initial pilot area uncovered. The new
   [finite Voronoi model](settings-reference.md#finite-voronoi-cell-sheets)
   lets cells share extended, moving interfaces. The first segmentation
   also treated some empty background as cells. [Image overlays](../examples/epithelial_mechanics/mdck_islands/results/s1-masks.png)
   show the displacement between optical and archived edges. Re-estimating
   positions from phase support and rerunning the original executable
   changed mean speed only to 0.231 / 0.167. The primary measurements and
   thresholds stayed fixed. Estimated opening counts range from 1,328 to
   2,032 low and 2,624 to 3,265 high. The images alone do not identify
   every birth, loss or stress-free cell area.
2. **Boundary mechanics.** The original surface was uniform. A
   [patterned coating](settings-reference.md#patterned-adhesion-and-starting-load)
   changes ligand coverage, binding and the load available to drive
   exposed edges. It lets cells cross a pattern boundary. Using the
   nominal 500 µm radius reduced expansion of the first low island from
   17.98 to 5.16 µm. In the matched high island it stayed at 8.52 µm.
   A separate starting-load control relaxed the assumption that all
   cells begin unloaded. Changing support from a pooled radius to the
   same image-derived quantile per island removed most of the erroneous
   initial outward traction. The magnitude remains wrong.
3. **Internal resistance.** With motility disabled the first high
   island still moved at 0.252 µm/min during the opening interval of
   the sheet test. The new term resists separation or approach along
   shared-edge normals. It leaves translation and rigid rotation free.
   At the [borrowed viscosity scale](https://arxiv.org/abs/2508.11518)
   the first high interval slowed to 0.087 µm/min in the constant-drive
   pilot. Across the 50–250 Pa h sensitivity limits the low pilot's
   time-mean speed stayed between 0.064 and 0.102 µm/min, far below
   0.347 measured. A local viscosity law alone is also inconsistent with
   the signs of the [measured shear and strain rate](../examples/epithelial_mechanics/mdck_islands/results/dissipation.csv).
4. **Competing causes.** With the final area-dependent input, turning
   off edge drive changed the 170-minute pilot radius shifts from
   +6.52 / +3.76 to −6.01 / −7.97 µm. Turning off both active inputs
   left initial speeds of 0.105 / 0.071 µm/min. Restoring the original
   pair adhesion or enabling illustrative division did not restore
   low-density motion. See [matched controls](../examples/epithelial_mechanics/mdck_islands/results/controls.csv).
5. **Vector force and stress.** Reconstructing stress from the measured
   tractions recovers all 144 archived frames with worst radial-bin
   discrepancies of 0.331 Pa normal and 0.685 Pa shear.
   [Stress is inferred from traction](../examples/epithelial_mechanics/mdck_islands/results/reconstruction.csv) and does
   not independently confirm a model. Opposing forces can alter the
   spatial map without changing cell motion. The same remaining scalar
   load gives RMS traction of 10.09 / 6.72 Pa on four axes and
   21.08 / 13.53 Pa along the migration axis. Transferring the
   [isolated-cell magnitude](https://doi.org/10.1073/pnas.1011123108)
   gives 75.65 / 86.76 Pa for four axes and reverses the density effect.
   These [observation controls](../examples/epithelial_mechanics/mdck_islands/results/dragarea/load-controls.csv) leave
   the original GPU trajectories and primary predictions intact.

## Checks that constrain the interpretation

- All 33 verdicts survived [halving the step](../examples/epithelial_mechanics/mdck_islands/results/time-step.csv).
  The correlation contrast error became 0.055. With the two
  [alternate segmentations](../examples/epithelial_mechanics/mdck_islands/results/segmentation.csv) it was 0.071 and
  0.064 on seed 17. [Seed and island sensitivity](../examples/epithelial_mechanics/mdck_islands/results/sensitivity.csv)
  distinguish numerical variation from experimental variation.
- An independent clipped-interface calculation checked the first
  [GPU update](../examples/epithelial_mechanics/mdck_islands/results/one-step.csv) for 5,023 cells at both step sizes.
  RMS velocity disagreement was below 0.0000026 µm/min. Maximum position
  disagreement was under 0.00013 µm. Across the 24 final runs the largest
  relative total volume change was below 5 × 10⁻⁹. The largest net elastic
  force divided by summed magnitudes was below 1.3 × 10⁻⁸.
- A [force-budget bound](../examples/epithelial_mechanics/mdck_islands/results/dragarea-budget-17.csv) rules out an exact
  map match on all 72 low-density frames at fixed resultants, load
  budget, support and filter for each seed. It cannot rule out a match
  to the mean edge force by itself. A previous common rescaling of
  elasticity and substrate drag changed forces twofold with identical
  saved positions. Motion alone does not identify the force scale.
- [Window tracking](../examples/epithelial_mechanics/mdck_islands/results/motion-audit.csv) on phase images and on images
  of simulated centers differs from the primary displacement estimator.
  The first high-density interval is especially sensitive to large
  displacements. The unmasked exterior/interior RMS traction ratio on low
  island 01 averages 0.272, or 0.110 past the six-grid dilation. The
  paper reports 0.03. The exact exterior selection remains unresolved.
  No measurement was rescaled or filtered to force agreement.

## What would unblock S1

The [observation-only audit](../examples/epithelial_mechanics/mdck_islands/results/contrast-resolution.csv) cannot distinguish
the density differences in occupied area, boundary change, radial
velocity, radial traction and mean normal stress from zero at the
specified scale. The [public collection](https://doi.org/10.6084/m9.figshare.c.4945206)
contains no additional low/high replicate series. The related
[2025 sample](https://doi.org/10.6084/m9.figshare.28774310.v2) concerns
topological defects. The [adhesion study](https://doi.org/10.5061/dryad.m37pvmdjf)
uses another intervention and controls proliferation. Neither was pooled
with S1. Independent matched measurements or independently established
measurement uncertainty are needed to reassess these contrasts under
a separately recorded protocol. The existing comparison remains frozen.

The failures on speed, traction and shear are distinct from that limit.
The most discriminating missing inputs are registered cell or nuclear
tracks with divisions, a map of the actual adhesive pattern, and an
independent estimate of how the total contractile load and its
orientation vary with cell area in the same sheet conditions. These
would separate errors in initial packing and motion measurement from
an incorrect active force law. More random seeds do not supply those
measurements. Resume at S1 with the [replay commands](../examples/epithelial_mechanics/mdck_islands/README.md),
preserving this comparison.

## Execution record

All 496 study trajectories, including four one-step checks, ran on
ARC A40 GPUs. [Slurm accounting](../examples/epithelial_mechanics/mdck_islands/results/allocations.csv) records 35
simulation batches, about 54 minutes of single-GPU allocation including
checks, and every build or analysis failure. The final model passed 94
integration and regression checks in each of FP32/32-bit and FP64/64-bit
CUDA builds. Per-process GPU samples reached 314 MiB. Other backends
were not exercised. Repeating the original two disk pilots with the
new features disabled matched six saved fields and 13 derived series
exactly. An early perimeter-free control lost a cell and remains marked
failed. The stable configuration retains the original short-range
repulsion.

The [manifest](../examples/epithelial_mechanics/mdck_islands/results/manifest.json), [archive index](../examples/epithelial_mechanics/mdck_islands/results/artifacts.csv),
[run summaries](../examples/epithelial_mechanics/mdck_islands/results/runs.csv) and [progress log](epithelial-mechanics-progress.md)
identify the evidence. The ignored `build/epithelial/S1` directory contains
the source bundles, raw data, input checksums and trajectory archives.
All task-specific compute-node scratch was configured
for cleanup at exit. The duplicate result archives were removed after
hash verification. The remaining ARC workspace is in the user's home
directory.

To verify this checkpoint in the original workspace without running a
simulation, use the following command with the study dependencies installed.

```sh
PYTHONPATH=python python examples/epithelial_mechanics/mdck_islands/verify.py build/epithelial/S1
```
