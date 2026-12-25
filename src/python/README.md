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

`Model.to_object()` returns the live `physicell_api.ModelT`. Edits through generated attributes and `model.settings` affect the same object. Use `copy.deepcopy` for an independent copy. Relative paths use the supplied input root.

```python
from physicell_api import ModelT

settings = model.to_object()
settings.overall.maxTime = 120
packed = model.to_bytes()
updated = Model.from_object(ModelT.InitFromPackedBuf(packed))
```

Use the generated `physicell_api` classes for specialist inputs. For example, `MichaelisMentenT` uses `maxRate` for the YAML key `max_rate`. The base package supports `model.validate()` for structural checks on partial models. With a matching backend installed, `model.validate_native()` checks a complete model using C++ preparation without starting a simulation.

For changes to the configuration contract, edit `src/schema/*.fbs` and run `make flatbuffers`. This uses a matching `FLATC` or installs the pinned compiler under `build/flatbuffers/bin` when needed. The source fallback requires CMake and a C++ compiler. The generated object bindings ship in the wheel. Users loading YAML need no compiler.
