# PhysiCell GPU

Build agent-based tissue models in Python and analyze simulation snapshots with NumPy. The native engine uses [Kokkos Core](https://kokkos.org/projects/kokkos-core/) to run the same cell and diffusion kernels on NVIDIA and Intel GPUs.

| Use | Install |
| --- | --- |
| Model configuration and analysis | `python -m pip install physicell` |
| NVIDIA GPU simulation | `python -m pip install 'physicell[cuda]'` |
| Intel GPU simulation (experimental) | `python -m pip install 'physicell[xpu]'` |

The native wheels target Linux x86-64 with glibc 2.39 or newer. Install the GPU driver for your system. Intel GPUs also need Level Zero. With both extras installed, `Model.simulate()` prefers CUDA when available. Set `PHYSICELL_BACKEND=xpu` to select Intel.

```python
from physicell import Model

model = Model.from_yaml("model.yaml")
model.duration = 60
result = model.simulate(output_dir="output/demo", snapshots=True)
print(result.cell_count)
```

[User guide](https://github.com/matthewpeterkort/PhysiCell/blob/main/docs/user-guide.md) · [Supported settings](https://github.com/matthewpeterkort/PhysiCell/blob/main/docs/settings-reference.md) · [Source](https://github.com/matthewpeterkort/PhysiCell)

## Configuration objects

`Model.to_object()` returns the live `physicell_api.Model`. Edits through generated attributes and `model.settings` affect the same object. Use `copy.deepcopy` for an independent copy. Relative paths use the supplied input root.

```python
import physicell_api as api

settings = model.to_object()
settings.overall.maxTime = 120
packed = model.to_bytes()
updated = Model.from_object(api.Model.InitFromPackedBuf(packed))
```

Python rejects binary models with legacy `Mechanics.options` or `FieldOptions.dirichlet_nodes` metadata. Export the model to YAML using the version that wrote it, then load it with `Model.from_yaml()`. Resuming a Python checkpoint requires byte-identical packed input. Use the original package versions and paths for a restart. Start a new run after migration.

Use the generated `physicell_api` classes for specialist inputs. For example, `MichaelisMenten` uses `maxRate` for the YAML key `max_rate`. The base package supports `model.validate()` for structural checks on partial models. With a matching backend installed, `model.validate_native()` checks a complete model using C++ preparation without starting a simulation.

For changes to the configuration contract, edit `src/schema/*.fbs` and run `make flatbuffers`. This uses a matching `FLATC` or installs the pinned compiler under `build/flatbuffers/bin` when needed. The source fallback requires CMake and a C++ compiler. The generated object bindings ship in the wheel. Users loading YAML need no compiler.

## Composing mechanisms

Use `physicell.composition` to edit generated records by name. YAML values in `model.settings` may retain spellings such as `"false"`. Read typed attributes through `model.to_object()` or the lookup functions below.

```python
import physicell_api as api
from physicell import Model, composition as compose

model = Model.from_yaml("examples/metabolism/model.yaml")
cell = compose.require_cell(model, "HCT116")
cell.phenotype.intracellularChemistry = api.IntracellularChemistry()
compose.extend_chemistry(model, cell, species=[
    api.IntracellularSpecies(name="A", initialFmol=2),
])
compose.require_species(cell, "A", compartment="cell")
compose.extend_chemistry(model, cell,
    species=[api.IntracellularSpecies(name="B", initialFmol=0)],
    reactions=[api.IntracellularReaction(
        name="transfer", law="constant", rate=1,  # fmol/min
        reactants=[api.NumberEntry(key="A", value=1)],
        products=[api.NumberEntry(key="B", value=1)],
    )],
)
compose.require_reaction(cell, "transfer").rate = 0.5
model.validate_native()
```

Lookups return live records and reject missing or ambiguous names. Declare shared species once and use `require_species` with `compartment` and an optional `inventory` mapping to check compatibility. For a model with glucose uptake and a lactate field, use `compose.add_conversion(model, cell, api.Conversion(substrate="glucose", product="lactate", yieldPerUptake=1.5))`. The helper checks both substrates, local uptake and release collisions. Native validation checks the complete model.

`add_named(records, record)` appends to an initialized list. `replace_named(records, record)` requires an existing match and keeps its position. These operations and the fragment helpers deep-copy incoming records. Use `copy.deepcopy(model)` for independent variants. Helpers only inspect locally authored blocks. To extend inherited chemistry, explicitly assign a deep copy of the parent's block first. Assigning a fresh block replaces inherited settings. Use `api.Metabolism(uptake=[])` to clear inherited metabolism.
