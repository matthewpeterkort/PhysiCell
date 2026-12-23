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

The [study CLI](../docs/well-study.md#run-a-parameter-grid-without-python-scripts) validates YAML, previews a parameter grid, runs matched wells and ranks frozen predictions against a CSV.

Use the [flat-well assay example](../examples/flat_well/README.md) to run matched drug doses and vehicle controls and export live-cell count curves.

[User guide](https://github.com/matthewpeterkort/PhysiCell/blob/main/docs/user-guide.md) · [Supported settings](https://github.com/matthewpeterkort/PhysiCell/blob/main/docs/settings-reference.md) · [Source](https://github.com/matthewpeterkort/PhysiCell)
