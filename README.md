# PhysiCell GPU

Simulate how cells move, divide and interact with their environment.

**[Quick start](#quick-start) · [Python models](docs/user-guide.md#build-a-model-in-python) · [Python & YAML](docs/python-and-yaml-example.md) · [User guide](docs/user-guide.md) · [Configuration reference](docs/settings-reference.md) · [Documentation](#documentation) · [Contributing](docs/CONTRIBUTING.md)**

[![CI](https://github.com/matthewpeterkort/PhysiCell/actions/workflows/ci.yml/badge.svg)](https://github.com/matthewpeterkort/PhysiCell/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-BSD--3--Clause-blue)](LICENSE)

Define an experiment in Python or YAML, run it on a GPU and explore the results as NumPy arrays.

- Model cell behavior, chemical gradients and timed changes to the population.
- Run on NVIDIA or experimental Intel GPUs with prebuilt wheels.
- Validate inputs and analyze saved snapshots on a machine without a GPU.

## Quick start

[Install the wheels](docs/user-guide.md#install) for your GPU. This example places five cells in a planar nutrient field and records their positions.

### Python

```python
import physicell as pc

model = pc.Model(
    domain=pc.Domain(x=[-100, 100], y=[-100, 100], spacing=20, thickness=20),
    overall=pc.Overall(max_time=0.1),
    options=pc.Options(seed=42),
    save=pc.Save(full_data=pc.FullData(enabled=True, interval=0.1)),
    substrates={"nutrient": pc.Substrate(initial_condition=1)},
    cells={"probe": pc.Cell(secretion={"nutrient": pc.Secretion(uptake=0.01)})},
    initial=pc.InitialPopulation(random_per_type=5),
)
```

Run the model and read the final cell coordinates.

```python
result = model.simulate(output_dir="output/five-cells", snapshots=True)
print(result.final_snapshot.cell_column("position"))
```

### YAML

Save the same experiment as `model.yaml`.

```yaml
domain:
  x: [-100, 100]
  y: [-100, 100]
  spacing: 20
  thickness: 20
overall:
  max_time: 0.1
options:
  seed: 42
save:
  full_data:
    enabled: true
    interval: 0.1
substrates:
  nutrient:
    initial_condition: 1
cells:
  probe:
    secretion:
      nutrient:
        uptake: 0.01
initial:
  random_per_type: 5
```

Run `model = Model.from_yaml("model.yaml")` before calling `simulate()` above. The [Python walkthrough](docs/user-guide.md#build-a-model-in-python) shows how to edit the population.

## Documentation

| Topic | Resources |
| --- | --- |
| **For analysts** | [Python interface](docs/user-guide.md#python-interface) · [Model support](docs/user-guide.md#model-support) · [Cells and fields](docs/user-guide.md#read-saved-cells-and-fields) · [OHSU ARC](docs/arc.md) |
| **Full model** | [Tumor–immune model in Python and YAML](docs/python-and-yaml-example.md) · [Python source](examples/tumor_immune_extended/model.py) · [Standalone YAML](examples/tumor_immune_extended/model.yaml) |
| **Cell behavior rules** | Define typed rules in `rules` and list external CBHG v3 CSVs in `rule_files`. [Rule settings](docs/settings-reference.md#cell-behavior-rules) |
| **Chemotaxis** | [Run-and-tumble guide](docs/user-guide.md#configure-run-and-tumble-chemotaxis) · [Temporal chemotaxis settings](docs/settings-reference.md#temporal-chemotaxis) · [Berg & Brown example](examples/berg_brown_chemotaxis/README.md) · [Drift-speed analysis](tools/analysis/README.md) |
| **Examples** | [All examples](examples) · [Cell collision](examples/cell_collision/model.yaml) · [Immune heterogeneity](examples/immune_heterogeneity/README.md) · [Glioblastoma](examples/glioblastoma/README.md) |
| **Benchmarks and tests** | [Validation](docs/validation.md) · [Historical benchmarks](docs/performance-comparison.md) |
| **Development** | [Source builds](docs/user-guide.md#build-and-choose-a-precision) · [Engine architecture](docs/engine-architecture.md) · [Contributing](docs/CONTRIBUTING.md) · [Changelog](docs/CHANGELOG.md) |
| **Citations** | [Software and original paper](CITATION.cff) · [Kokkos citation guide](https://kokkos.org/citing-kokkos/) |
