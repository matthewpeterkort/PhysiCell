# One tumor–immune model in Python and YAML

The five-day example starts with 2,800 cells and adds 100 CD8 T cells after one day and another 100 after two days. It saves snapshots every 30 simulated minutes. Both files specify the four substrates, seven cell definitions and 23 typed rules. [Python model](../examples/tumor_immune_extended/model.py) · [YAML model](../examples/tumor_immune_extended/model.yaml)

## Compare the inputs

Start at `build_model()` in Python or the top-level keys in YAML. The Python builder constructs fresh records on every call.

| What to change | Python | YAML |
| --- | --- | --- |
| Domain, clocks, seed and snapshots | [Run settings](../examples/tumor_immune_extended/model.py#L21) | [Domain through save](../examples/tumor_immune_extended/model.yaml#L1) |
| Debris, oxygen, IFN-gamma and IL-10 | [Substrates](../examples/tumor_immune_extended/model.py#L26) | [Substrates](../examples/tumor_immune_extended/model.yaml#L19) |
| Shared immune traits | [Immune profile](../examples/tumor_immune_extended/model.py#L10) | [Immune profile](../examples/tumor_immune_extended/model.yaml#L36) |
| Tumor, macrophages and T cells | [Cell definitions](../examples/tumor_immune_extended/model.py#L38) | [Cell definitions](../examples/tumor_immune_extended/model.yaml#L46) |
| Signal and behavior rules | [Typed rows](../examples/tumor_immune_extended/model.py#L130) | [Typed rows](../examples/tumor_immune_extended/model.yaml#L169) |
| Starting tissue | [Initial population](../examples/tumor_immune_extended/model.py#L350) | [Initial population](../examples/tumor_immune_extended/model.yaml#L363) |
| Timed arrivals | [Insertions](../examples/tumor_immune_extended/model.py#L363) | [Insertions](../examples/tumor_immune_extended/model.yaml#L377) |

The `immune` profile supplies shared mechanics and death settings. M1 and M2 macrophages inherit their shared traits from M0. CD8 T cells inherit cycle, motility, and uptake from naive T cells and clear the inherited transformation rates. The sparse `cd8_t_cell.interactions.attack` mapping gives the baseline attack rate against tumor. A typed rule uses `substrate: il_10` under `signal` and `attack: tumor` under `behavior` to reduce that rate.

### Place cells and schedule arrivals

On a 61 × 61 grid with 18 µm spacing, `nearest_center: true` orders sites from the center outward. The first 2,000 sites receive tumor cells, then 400 sites receive M0 macrophages and 400 receive naive T cells. Each scheduled arrival fills a separate 4 × 25 lattice.

To move the second arrival to day three, change its time from 2880 to 4320 minutes in both files. Keep each group's declaration order and rerun the comparison.

## Check equivalence

With the base package, pytest and the host C++ toolchain installed, run the byte and authoring checks from the repository root.

```sh
make check-example-pairs
```

The test discovers every YAML/Python pair, imports each standalone Python builder, and compares the complete packed PCM2 inputs. With a matching CLI and Python extension, the test suite also validates both inputs and compares the initial and final snapshots and CSV output from short runs. Set `PHYSICELL_EXAMPLE_CLI` to the CLI path and run `python -m pytest tests/python/integration/test_example_pairs.py` to include the short runs.

## Run either version

With a matching GPU backend installed, run the Python example directly.

```sh
python examples/tumor_immune_extended/model.py
```

To load the YAML and run the same experiment with a separate output directory, use

```python
from physicell import Model

model = Model.from_yaml("examples/tumor_immune_extended/model.yaml")
result = model.simulate(output_dir="output/tumor-immune-yaml", snapshots=True)
print(result.simulation_time, result.time_units, result.cell_count)
```

To examine the two arrivals, [read the saved cells and fields](user-guide.md#read-saved-cells-and-fields) around minutes 1440 and 2880. See the [glioblastoma pair](../examples/glioblastoma/README.md) for a 3D lattice with sampled custom quantities and a shuffled dose.
