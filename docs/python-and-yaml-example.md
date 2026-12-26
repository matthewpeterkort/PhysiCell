# One tumor–immune model in Python and YAML

[Python model](tumor-immune/model.py) · [Standalone YAML](tumor-immune/model.yaml) · [Check equivalence](#check-equivalence) · [Run either version](#run-either-version)

This five-day experiment starts with 2,800 cells and adds 100 CD8 T cells from the left after one day and another 100 from the right after two days. It saves snapshots every 30 simulated minutes.

Both files describe the whole experiment. The 1,510-line Python script constructs every input with `physicell_api`. The 1,222-line YAML file includes the same rules and placement instructions. Neither needs a separate table of cell coordinates.

## Compare the inputs

Start at `build_model()` in Python or the top-level keys in YAML. Each link opens the corresponding definition. The Python functions create fresh objects so you can edit one cell type independently.

| What to change | Python | YAML |
| --- | --- | --- |
| Domain, time steps, seed and saves | [`build_model()`](tumor-immune/model.py#L1459) | [`domain` through `options`](tumor-immune/model.yaml#L30) |
| Debris, oxygen, IFN-gamma and IL-10 | [`microenvironment()`](tumor-immune/model.py#L7) | [`microenvironment_setup`](tumor-immune/model.yaml#L55) |
| Tumor cycle, death and volume | [`tumor()`](tumor-immune/model.py#L115) | [`tumor`](tumor-immune/model.yaml#L113) |
| Macrophage phenotypes | [M0](tumor-immune/model.py#L301) · [M1](tumor-immune/model.py#L487) · [M2](tumor-immune/model.py#L673) | [M0](tumor-immune/model.yaml#L268) · [M1](tumor-immune/model.yaml#L423) · [M2](tumor-immune/model.yaml#L578) |
| T cell phenotypes | [Naive](tumor-immune/model.py#L859) · [CD8](tumor-immune/model.py#L1045) · [Exhausted](tumor-immune/model.py#L1231) | [Naive](tumor-immune/model.yaml#L733) · [CD8](tumor-immune/model.yaml#L888) · [Exhausted](tumor-immune/model.yaml#L1043) |
| Signal and behavior rules | [`rules()`](tumor-immune/model.py#L80) | [`cell_rules`](tumor-immune/model.yaml#L1) |
| Starting positions | [`initial_tissue()`](tumor-immune/model.py#L1415) | [`initial_conditions`](tumor-immune/model.yaml#L1196) |
| Timed arrivals | [`insertions()`](tumor-immune/model.py#L1435) | [`cell_insertions`](tumor-immune/model.yaml#L1208) |

The seven cell definitions and 23 rules come from the [extended tumor–immune example](../examples/tumor_immune_extended/README.md). Each definition includes mechanics, motility, secretion, interactions and a dimensionless custom value called `sample`. To trace one interaction, find the tumor entry in the CD8 T cell's [Python attack rates](tumor-immune/model.py#L1190) or [YAML attack rates](tumor-immune/model.yaml#L1013). Then find the rule beginning with `CD8 T cell,IL-10,decreases,attack tumor` in either rule table.

### Place cells and schedule arrivals

This variant changes the original starting geometry and adds two events. On a 61 × 61 grid with 18 µm spacing, `nearest_center` orders sites from the center outward. The first 2,000 sites receive tumor cells, the next 400 receive M0 macrophages and the last 400 selected sites receive naive T cells. The remaining sites stay empty.

Each event fills a separate 4 × 25 grid. Compare the first entry in `cell_insertions` with the first object in `insertions()`.

```yaml
- time: 1440
  lattice:
    cell_type: "CD8 T cell"
    counts: [4, 25, 1]
    origin_um: [-630, -216, 0]
    spacing_um: [18, 18, 18]
```

```python
api.Insertion(
    time=1440.0,
    lattice=api.CellLattice(
        counts=[4, 25, 1],
        originUm=[-630.0, -216.0, 0.0],
        spacingUm=[18.0, 18.0, 18.0],
        cellType="CD8 T cell",
    ),
)
```

To move the second arrival to day three, change its time from 2880 to 4320 minutes in both files. Leave the first event and both origins unchanged. Run the comparison again to catch any difference between the edits.

## Check equivalence

[Install the base wheel](user-guide.md#install), activate its environment and run this from the repository root.

```sh
python docs/tumor-immune/verify.py
```

The [comparison script](tumor-immune/verify.py) calls `build_model()` and `Model.from_yaml()` independently, validates both models and compares their complete `to_bytes()` results. The supplied files produce identical 26,464-byte FlatBuffers inputs. This check covers the engine configuration, including the inline rule text. It does not run a simulation or test biological validity.

With a matching backend installed, add `--native` to check both inputs through C++ model preparation without running on a GPU.

## Run either version

On a GPU with the matching backend, run the Python file directly.

```sh
python docs/tumor-immune/model.py
```

To run the standalone YAML instead, use the same Python interface from the repository root.

```sh
python - <<'PY'
from physicell import Model

model = Model.from_yaml("docs/tumor-immune/model.yaml")
result = model.simulate(output_dir="output/tumor-immune-yaml", snapshots=True)
print(result.simulation_time, result.time_units, result.cell_count, "cells")
PY
```

The scripts use separate output directories, `output/tumor-immune-python` and `output/tumor-immune-yaml`. Choose fresh directories for repeat runs. To examine the arrivals, [read the saved cells and fields](user-guide.md#read-saved-cells-and-fields) around minutes 1440 and 2880.
