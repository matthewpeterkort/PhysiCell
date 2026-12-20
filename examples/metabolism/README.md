# Configure metabolism

The model author chooses the fields, rates and couplings. The simulator computes how much each cell receives as the fields change. The historical HCT116 label and coefficients in [model.yaml](model.yaml) belong to this numerical fixture. Choose parameters for your own application.

## Change one rate

The fixture has one cell type and two uptake curves in a closed voxel. Run from the repository root with the Python package and native backend available.

```python
from dataclasses import replace
from physicell import Model

model = Model.from_yaml("examples/metabolism/model.yaml")
cell = model.cell_types[0]
controls = cell.phenotype.metabolism
glucose, oxygen = controls.uptake
cell.configure(metabolism=replace(
    controls, uptake=[replace(glucose, max_rate=6.0), oxygen]
))
run = model.simulate(output_dir="output/metabolism/edited", snapshots=True)
print(run.final_snapshot.cell_column("metabolic_uptake_glucose"))
```

The example rate is in fmol/cell/min. The corresponding YAML entry has `substrate`, `max_rate` and `half_saturation`. To run the unedited configuration in a fresh output directory, use

```sh
./project_gpu --validate examples/metabolism/model.yaml
./project_gpu examples/metabolism/model.yaml --snapshots on --run-dir output/metabolism/cli
```

## Choose the controls

| Control | Inputs | Result |
| --- | --- | --- |
| `MichaelisMenten` | Field, maximum rate, half-saturation in the field's units | Requested rate, limited by shared supply |
| `MembraneExchange` | Transfer coefficients in micron/min, initial intracellular mM, optional fractions | Net transport and intracellular consumption |
| `Glycolysis` | Both field names and a molar yield in [0, 2] | Lactate release from realized glucose consumption |
| `Conversion` | Source, product and a nonnegative molar yield | Generic release tied to consumption |
| `Biosynthesis` | Precursor costs, maintenance and requested biomass production | Resource-limited production and optional volume growth |
| `Oxidation` and `CarbonEntry` | Explicit reaction stoichiometry and intracellular pools | Pool, oxygen and product balances |
| `ATPAccounting` and `BufferModel` | Explicit energy partition and extracellular buffering inputs | ATP production rate and pH readouts |

Leaving out the metabolism block allows inheritance. Pass `Metabolism()` or `metabolism: {uptake: []}` to clear it. [Settings and units](../../docs/settings-reference.md#saturable-uptake) cover dependencies and snapshot columns.

### Updating older models

- Supply both `glucose` and `lactate` field names in the glycolysis block.
- Move `glycolysis.hypoxic_uptake_factor` to the corresponding `uptake` entry. This single control scales uptake with or without glycolysis.
- Set `ingestion_transfer_fraction=1` for the earlier full transfer behavior. Membrane ingestion and lysis fractions now default to zero.

## GPU options

Both options default to off. Set `share_voxel_response=True` to reuse identical membrane responses within a voxel. Set `support_footprint=True` to distribute exchange over the cell volume. The footprint option requires a single CUDA device and all cell types participating. Pick at most one of these two metabolism options.

Run [the test suite](../../tests/python/api/test_metabolism.py) to verify the model controls. The [tissue example](../tumor_biology/README.md) combines metabolism with growth and cell interactions. Use [glucose_report.py](glucose_report.py) to summarize glucose in a saved run.
