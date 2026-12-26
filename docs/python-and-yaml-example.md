# One tumor–immune model in Python and YAML

[Python model](../examples/tumor_immune_extended/model.py) · [Standalone YAML](../examples/tumor_immune_extended/model.yaml) · [Check equivalence](#check-equivalence) · [Run either version](#run-either-version)

This five-day experiment starts with 2,800 cells and adds 100 CD8 T cells from the left after one day and another 100 from the right after two days. It saves snapshots every 30 simulated minutes.

Both files describe the whole experiment. The 1,510-line Python script constructs every input with `physicell_api`. The 1,222-line YAML file includes the same rules and placement instructions. Neither needs a separate table of cell coordinates.

## Compare the inputs

Start at `build_model()` in Python or the top-level keys in YAML. Each link opens the corresponding definition. The Python functions create fresh objects so you can edit one cell type independently.

| What to change | Python | YAML |
| --- | --- | --- |
| Domain, time steps, seed and saves | [`build_model()`](../examples/tumor_immune_extended/model.py#L1459) | [`domain` through `options`](../examples/tumor_immune_extended/model.yaml#L30) |
| Debris, oxygen, IFN-gamma and IL-10 | [`microenvironment()`](../examples/tumor_immune_extended/model.py#L7) | [`microenvironment_setup`](../examples/tumor_immune_extended/model.yaml#L55) |
| Tumor cycle, death and volume | [`tumor()`](../examples/tumor_immune_extended/model.py#L115) | [`tumor`](../examples/tumor_immune_extended/model.yaml#L113) |
| Macrophage phenotypes | [M0](../examples/tumor_immune_extended/model.py#L301) · [M1](../examples/tumor_immune_extended/model.py#L487) · [M2](../examples/tumor_immune_extended/model.py#L673) | [M0](../examples/tumor_immune_extended/model.yaml#L268) · [M1](../examples/tumor_immune_extended/model.yaml#L423) · [M2](../examples/tumor_immune_extended/model.yaml#L578) |
| T cell phenotypes | [Naive](../examples/tumor_immune_extended/model.py#L859) · [CD8](../examples/tumor_immune_extended/model.py#L1045) · [Exhausted](../examples/tumor_immune_extended/model.py#L1231) | [Naive](../examples/tumor_immune_extended/model.yaml#L733) · [CD8](../examples/tumor_immune_extended/model.yaml#L888) · [Exhausted](../examples/tumor_immune_extended/model.yaml#L1043) |
| Signal and behavior rules | [`rules()`](../examples/tumor_immune_extended/model.py#L80) | [`cell_rules`](../examples/tumor_immune_extended/model.yaml#L1) |
| Starting positions | [`initial_tissue()`](../examples/tumor_immune_extended/model.py#L1415) | [`initial_conditions`](../examples/tumor_immune_extended/model.yaml#L1196) |
| Timed arrivals | [`insertions()`](../examples/tumor_immune_extended/model.py#L1435) | [`cell_insertions`](../examples/tumor_immune_extended/model.yaml#L1208) |

The seven cell definitions and 23 rules come from the [extended tumor–immune example](../examples/tumor_immune_extended/README.md). Each definition includes mechanics, motility, secretion, interactions and a dimensionless custom value called `sample`. To trace one interaction, find the tumor entry in the CD8 T cell's [Python attack rates](../examples/tumor_immune_extended/model.py#L1190) or [YAML attack rates](../examples/tumor_immune_extended/model.yaml#L1013). Then find the rule beginning with `CD8 T cell,IL-10,decreases,attack tumor` in either rule table.

### Place cells and schedule arrivals

On a 61 × 61 grid with 18 µm spacing, `nearest_center` orders sites from the center outward. The first 2,000 sites receive tumor cells, the next 400 receive M0 macrophages and the last 400 selected sites receive naive T cells. The remaining sites stay empty.

Each event fills a separate 4 × 25 grid. Compare the first arrival in [YAML](../examples/tumor_immune_extended/model.yaml#L1209) and [Python](../examples/tumor_immune_extended/model.py#L1438).

To move the second arrival to day three, change its time from 2880 to 4320 minutes in both files. Leave the first event and both origins unchanged. Run the comparison again to catch any difference between the edits.

## Check equivalence

[Install the base wheel](user-guide.md#install) and pytest in the same environment. From the repository root, run the [equivalence test](../tests/python/integration/test_lattice_inputs.py).

```sh
python -m pytest tests/python/integration/test_lattice_inputs.py::test_extended_model_equivalence
```

The test builds the Python model, loads the YAML independently, validates both and compares their complete `to_bytes()` results. The supplied files produce identical 26,464-byte FlatBuffers inputs, including the inline rule text. This check does not run a simulation or establish biological validity.

To check both native readers, install the matching Python backend and [build the CLI](user-guide.md#build-and-choose-a-precision) so that `./project_gpu` is available at the repository root.

```sh
python -m pytest --require-native tests/python/integration/test_lattice_inputs.py::test_extended_tissue
```

## Run either version

On a GPU with the matching backend, run the Python file directly.

```sh
python examples/tumor_immune_extended/model.py
```

To run the standalone YAML instead, use the same Python interface from the repository root.

```sh
python - <<'PY'
from physicell import Model

model = Model.from_yaml("examples/tumor_immune_extended/model.yaml")
result = model.simulate(output_dir="output/tumor-immune-yaml", snapshots=True)
print(result.simulation_time, result.time_units, result.cell_count, "cells")
PY
```

The scripts use separate output directories, `output/tumor-immune-python` and `output/tumor-immune-yaml`. Choose fresh directories for repeat runs. To examine the arrivals, [read the saved cells and fields](user-guide.md#read-saved-cells-and-fields) around minutes 1440 and 2880.
