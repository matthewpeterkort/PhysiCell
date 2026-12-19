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

The [implementation plans](../../docs/plans/tumor-biology/README.md) describe remaining calibration and mechanisms.

## Verification

The [integration tests](../../tests/test_tumor_biology.py) compare a continuous run with a restart across the oxygen switch. They also exercise three controls. Removing vascular supply keeps cells quiescent. Enabling the pressure response suppresses cycle entry in a crowded pair after oxygen is restored. Running vessel exchange without cells matches the analytical washout curve.
