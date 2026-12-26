# PhysiCell GPU

Simulate how cells move, divide and interact with their environment.

**[Quick start](#quick-start) · [Python models](docs/user-guide.md#build-a-model-in-python) · [Python & YAML](docs/python-and-yaml-example.md) · [User guide](docs/user-guide.md) · [YAML reference](docs/settings-reference.md) · [Documentation](#documentation) · [Contributing](docs/CONTRIBUTING.md)**

[![CI](https://github.com/matthewpeterkort/PhysiCell/actions/workflows/ci.yml/badge.svg)](https://github.com/matthewpeterkort/PhysiCell/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-BSD--3--Clause-blue)](LICENSE)

Define an experiment in Python or YAML, run it on a GPU and explore the results as NumPy arrays.

- Model cell behavior, chemical gradients and timed changes to the population.
- Run on NVIDIA or experimental Intel GPUs with prebuilt wheels.
- Validate inputs and analyze saved snapshots on a machine without a GPU.

## Quick start

[Install the wheels](docs/user-guide.md#install) for your GPU, then choose either example.

<!-- markdownlint-configure-file { "MD033": { "allowed_elements": ["details", "summary"] } } -->

<details>
<summary>Build and run a five-cell model entirely in Python</summary>

Paste this into a notebook or script. The [Python walkthrough](docs/user-guide.md#build-a-model-in-python) shows how to change the starting population.

```python
import physicell_api as api
from physicell import Model

nutrient = api.Substrate(
    name="nutrient", units="dimensionless", initialCondition=1,
    physicalParameterSet=api.Physical(diffusionCoefficient=0, decayRate=0),
)
config = api.Model(
    domain=api.Domain(xMin=-100, xMax=100, yMin=-100, yMax=100,
                      zMin=-100, zMax=100, dx=20, dy=20, dz=20, use2D=True),
    overall=api.Overall(maxTime=0.1, dtDiffusion=0.01, dtMechanics=0.1,
                        dtPhenotype=6, timeUnits="min", spaceUnits="micron"),
    microenvironmentSetup=api.Microenvironment(substrates=[nutrient]),
    cellDefinitions=[api.CellDefinition(name="default", id=0, phenotype=api.Phenotype())],
    userParameters=[api.UserParameterEntry(
        key="number_of_cells", value=api.UserParameter(type="int", value="5")
    )],
    options=api.Options(randomSeed="42"),
)
model = Model.from_object(config)
result = model.simulate(output_dir="output/five-cells", snapshots=True)
print(result.final_snapshot.cell_column("position"))
```

</details>

**Run a standalone YAML model.** Save the raw [two-cell model](examples/cell_collision/model.yaml) as `collision.yaml` and start Python in the same directory.

```python
from physicell import Model

model = Model.from_yaml("collision.yaml")
result = model.simulate(output_dir="output/baseline", snapshots=True)
print(result.final_snapshot.cell_column("position"))  # One (x, y, z) row per cell in µm
```

Follow the [two-cell walkthrough](docs/user-guide.md#run-a-two-cell-experiment) to compare positions after 60 and 120 minutes.

## Documentation

| Topic | Resources |
| --- | --- |
| **For analysts** | [Python interface](docs/user-guide.md#python-interface) · [Model support](docs/user-guide.md#model-support) · [Cells and fields](docs/user-guide.md#read-saved-cells-and-fields) · [OHSU ARC](docs/arc.md) |
| **Full model** | [Tumor–immune model in Python and YAML](docs/python-and-yaml-example.md) · [Python source](examples/tumor_immune_extended/model.py) · [Standalone YAML](examples/tumor_immune_extended/model.yaml) |
| **Examples** | [All examples](examples) · [Cell collision](examples/cell_collision/model.yaml) · [Immune heterogeneity](examples/immune_heterogeneity/README.md) · [Glioblastoma](examples/glioblastoma/README.md) |
| **Benchmarks and tests** | [Validation](docs/validation.md) · [Historical benchmarks](docs/performance-comparison.md) |
| **Development** | [Source builds](docs/user-guide.md#build-and-choose-a-precision) · [Engine architecture](docs/engine-architecture.md) · [Contributing](docs/CONTRIBUTING.md) · [Changelog](docs/CHANGELOG.md) |
| **Citations** | [Software and original paper](CITATION.cff) · [Kokkos citation guide](https://kokkos.org/citing-kokkos/) |
