# Coupled tumor biology example

Run `python examples/tumor_biology/model.py` from the repository root with a native PhysiCell backend installed. The script writes snapshots and `lineage.csv` in `output/tumor-biology/example`. Use a fresh output directory for another run.

The model combines explicit glucose uptake, a short cycle timing for a one-minute test, oxygen boundary switching, lineage tracking, fiber guidance and a perfused vessel segment. The cell labels and parameter values are explicit numerical test inputs, not engine, healthy or universal defaults.

| Feature | Input | Expected observation |
| --- | --- | --- |
| Metabolism | Saturable glucose uptake | Living cells consume a share of glucose available in their voxel. |
| Growth | Uptake and pressure gates on quiescent exit | The cell starts cycling after the vessel supplies glucose. |
| Adaptation | An oxygen boundary switch at 0.5 min | Hypoxia memory rises during low oxygen and decays after recovery. |
| Lineage | Ancestry tracking | Descendants share the founder ID; the event file records each daughter ID. |
| Matrix | Fiber axes along X | Motile cells align velocity along X. |
| Vascular supply | One perfused segment crossing the middle voxel | The middle voxel receives glucose at a finite rate. |

## File inputs

- `fibers.csv` uses `x,y,z,ux,uy,uz,alignment` at voxel centers in model coordinates; alignment is in [0,1]. Reversing an axis preserves response; omitted voxels are isotropic.
- `vessels.csv` uses `id,x0,y0,z0,x1,y1,z1,radius` in microns. Each row is a straight perfused segment; the engine distributes lateral surface area over crossed voxels. Blood concentration uses substrate units; permeability uses micron/min.
- Boundary changes update already fixed faces at the start of the diffusion step. Hypoxia memory integrates post-transport oxygen; daughters copy it and type transformations reset to destination initial.
- Both snapshot formats expose exact lineage data as `snapshot.lineage`; parent `2**64 - 1` denotes a founder. The event file covers the current output directory; checkpoint resume restores live ancestry and records subsequent events.

## Verification

`tests/test_tumor_biology.py` compares uninterrupted and checkpoint-resumed runs across the oxygen switch and checks disabled/control behavior: removing vascular supply keeps cells quiescent; enabling pressure suppresses cycle entry in a crowded pair after oxygen recovery; vessel-only exchange matches analytical washout. See the [feature map](../../docs/plans/tumor-biology/feature-map.md) and [settings reference](../../docs/settings-reference.md) for controls, units and limits.

## Snapshot spheroid readout

`python examples/tumor_biology/spheroid_readout.py <run_dir>` reads snapshots and reports outer radius (convex hull of cell disks in an equatorial slab or projection), inhibited boundary (outward 20% live cycling-fraction crossing from serialized cycle codes), necrotic radius (dead cells with necrosis model code 101) and hypoxic radius (field oxygen crossing an explicit conversion; default 0.2 mM). These are explicit geometry/model conventions for engine comparison, not calibrated imaging measurements. `tests/test_spheroid_readout.py` covers synthetic known-boundary recovery.

`examples/tumor_biology/section_observation.py` provides `SectionGeometry` (center, half-thickness, cell inclusion mode and field inclusion mode) and `read_section` with the same radius conventions. `section_observation_sensitivity.py` builds synthetic 3-D snapshots from explicit radii and reports slab, offset, oxygen-conversion and radius-definition sensitivity; `tests/test_section_observation_sensitivity.py` uses synthetic numerical fixtures. `melanoma_benchmark.py` retains the reduced radial radius equations, `melanoma_adaptation.py` and the alpha/core helper modules retain explicit numerical switch equations, and `murphy_core_tracking.py` provides pixel-based brightfield background, ring-fit, segmentation and track-summary helpers. Their tests use explicit synthetic inputs; no empirical datasets, overlays, downloads or fitted forecasts are embedded.
