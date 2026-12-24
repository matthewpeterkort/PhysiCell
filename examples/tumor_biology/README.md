# Coupled tumor biology example

[model.yaml](model.yaml) runs for 0.75 minutes in three 0.25-minute steps. The cell label and coefficients are historical numerical test inputs. They carry no claim of physiological calibration and should not be used as healthy or universal defaults.

With the native backend built, validate the inputs and run from the repository root so the CLI can find all three CSV files.

```bash
./project_gpu --validate examples/tumor_biology/model.yaml
./project_gpu examples/tumor_biology/model.yaml --snapshots on --capacity 32 --run-dir output/tumor-biology/example
```

Use a fresh output directory for each run. With the Python package installed, inspect the final glucose field, each cell's hypoxia memory and its ancestry from the repository root.

```python
from physicell import Snapshot

final = Snapshot("output/tumor-biology/example/final.json")
print("Glucose (mM)", final.substrate("glucose"))
print("Hypoxia memory", final.cell_column("hypoxia_memory"))
print("Lineage", final.lineage)
```

See `output/tumor-biology/example/lineage.csv` for division events.

| Feature | Input | Expected observation |
| --- | --- | --- |
| Metabolism | Saturable glucose uptake | Living cells consume a share of glucose available in their voxel. |
| Growth | Uptake and pressure gates on quiescent exit | The cell starts cycling after the vessel supplies glucose. |
| Adaptation | An oxygen boundary switch at 0.5 min | Hypoxia memory rises during low oxygen and decays after recovery. |
| Lineage | Ancestry tracking | Descendants share the founder ID; the event file records each daughter ID. |
| Matrix | Fiber axes along X | Motile cells align velocity along X. |
| Vascular supply | One perfused segment crossing the middle voxel | The middle voxel receives glucose at a finite rate. |

## File inputs

- `cells.csv` places one tumor cell at the origin.
- `fibers.csv` uses `x,y,z,ux,uy,uz,alignment` at voxel centers in model coordinates; alignment is in [0,1]. Reversing an axis preserves response; omitted voxels are isotropic.
- `vessels.csv` uses `id,x0,y0,z0,x1,y1,z1,radius` in microns. Each row is a straight perfused segment; the engine distributes lateral surface area over crossed voxels. Blood concentration uses substrate units; permeability uses micron/min.
- Boundary changes update already fixed faces at the start of the diffusion step. Hypoxia memory integrates post-transport oxygen; daughters copy it and type transformations reset to destination initial.
- Both snapshot formats expose exact lineage data as `snapshot.lineage`; parent `2**64 - 1` denotes a founder. The event file covers the current output directory; checkpoint resume restores live ancestry and records subsequent events.

## Verification

`tests/python/api/test_tumor_biology.py` checks input paths, typed phenotype settings and a YAML round trip through Python. See the [settings reference](../../docs/settings-reference.md) for controls, units and limits.
