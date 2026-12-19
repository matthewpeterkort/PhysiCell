# Coupled tumor biology example

Run `python examples/tumor_biology/model.py` from the repository root with a native PhysiCell backend installed. The script writes snapshots and `lineage.csv` in `output/tumor-biology/example`. Use a fresh output directory for another run.

The example uses published HCT116 glucose uptake constants and deliberately short cycle timings to make division observable within a one-minute test. It is a numerical check of how the features interact. See the separate [HCT116 comparison](../metabolism/README.md#where-this-approximation-misses-the-measurements) for the error against human culture measurements.

| Feature | Input | Expected observation |
| --- | --- | --- |
| Metabolism | Saturable glucose uptake | Living cells consume a share of the glucose available in their voxel. |
| Growth | Uptake and pressure gates on quiescent exit | The cell starts cycling after the vessel supplies glucose. |
| Adaptation | An oxygen boundary switch at 0.5 min | Hypoxia memory rises during low oxygen and decays after recovery. |
| Lineage | Ancestry tracking | Descendants share the founder ID. The event file records each daughter ID. |
| Matrix | Fiber axes along X | Motile cells align their velocity along X. |
| Vascular supply | One perfused segment crossing the middle voxel | The middle voxel receives glucose at a finite rate. |

## File inputs

- `fibers.csv` uses `x,y,z,ux,uy,uz,alignment`. Provide voxel centers in model coordinates and alignment between zero and one. Omitted voxels are isotropic. Reversing an axis preserves the response.
- `vessels.csv` uses `id,x0,y0,z0,x1,y1,z1,radius` in microns. Each row represents a straight perfused segment. The engine distributes its lateral surface area across the voxels crossed by the centerline. Blood concentrations use the substrate's units. Permeability uses microns per minute.
- A boundary change updates already fixed faces at the start of the specified diffusion step. Hypoxia memory integrates the resulting oxygen concentration after transport. Daughters inherit their parent's memory, while a type transformation resets it to the destination type's initial value.
- Both snapshot formats expose exact lineage data as `snapshot.lineage`. The unsigned parent value `2**64 - 1` denotes a founder. The event file covers the steps executed in that output directory. After restart the checkpoint restores live ancestry and the new event file records subsequent divisions and losses.

## Verification

The [integration tests](../../tests/test_tumor_biology.py) compare a continuous run with a restart across the oxygen switch. They also exercise three controls. Removing vascular supply keeps cells quiescent. Enabling the pressure response suppresses cycle entry in a crowded pair after oxygen is restored. Running vessel exchange without cells matches the analytical washout curve.

## Snapshot spheroid readout

`python examples/tumor_biology/spheroid_readout.py <run_dir>` reads saved snapshots and reports outer radius (convex hull of cell disks in the equatorial slab or full 2-D projection), inhibited boundary (outward 20% live cycling-fraction crossing using serialized cycle-phase codes), necrotic radius (dead cells with serialized necrosis model code 101), and hypoxic radius (field oxygen crossing 1.32% O2; default 0.2 mM = 21%). The assumptions are geometry/death-model conventions for engine comparison, not validated confocal readouts; see `tests/test_spheroid_readout.py`.

The test suite (`tests/test_spheroid_readout.py`, 5 passed) also includes synthetic recovery checks for known outer, inhibited (20% cycling), necrotic (model 101), and hypoxic (1.32% O2) radial boundaries.

Fresh-switch endpoint-consistency check: `examples/tumor_biology/melanoma_core_fresh_switch.py` compares the legacy critical-radius mapping with the repaired endpoint-interpolating mapping on untouched WM164 deoxygenation; the repair lowers aggregate RMSE from 192.86 to 76.28 um, while delayed core is slightly worse (76.45 um). All frozen tolerances still fail; no engine state is promoted.

Fresh-switch residual audit: repaired WM164 deoxygenation underpredicts inhibited radius (-68 to -121 um) and overpredicts necrotic radius at late days (+86/+96 um) and hypoxic radius (+24 to +56 um); delayed core changes predictions by <1.2 um. The next repaired-mapping validation is frozen on the untouched WM983 deoxygenation scenario with fixed endpoint/day2 fits and no retuning.

Independent WM983 deoxygenation validation of the repaired endpoint mapping: fixed WM983 constant endpoints and transferred WM164 repaired tau=1.053584 d give aggregate RMSE 40.62 um vs legacy116.77 um, but all four WM983 tolerances still fail; no engine promotion.

Observation sensitivity (`section_observation_sensitivity.py`): on synthetic 3-D WM983b normoxia day-8 geometry (saved predicted radii; sensitivity-only), full 2-D projection breaks inhibited radius by mixing z layers, while centered 5-40 µm slabs shift radii <5 µm; section selection cannot explain day-8 inhibited (-27.6 µm) or necrotic (+29.0 µm) residuals, and only extreme 1 µm/80 µm-offset sections can match the outer +13.3 µm residual. Existing engine snapshots are 2-D z=0 with 1-4 cells and show zero slab/projection effect.

Held-out WM983b hypoxia day6 observation sensitivity: residuals outer -59.3, inhibited -174.1, necrotic +2.9, hypoxic -24.8 um; centered 5-40 µm slices and even extreme section offsets cannot explain outer/inhibited residuals, so the held-out failure is not a section-selection artifact.

Area-equivalent necrotic-core readout vs max-dead-cell-extent on the synthetic WM983b snapshots lowers day8 residual from +28.5 to +23.1 µm (10 µm slab; still above tolerance) and held-out day6 from +3.1 to +0.2 µm, without changing the overall failure decision. Section uncertainty is parked pending measured confocal section thickness/center and segmentation metadata.

Outer readout definition sensitivity: area-equivalent outer radius304.94 µm vs max-extent baseline310.92 µm (intended311.00) at day8/10 µm slab; day8 outer residual improves from13.35 to7.29 µm (inside9.32 tolerance), but inhibited/necrotic/hypoxic and held-out outer failures persist.
