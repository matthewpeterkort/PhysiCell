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

## Configuration messages

Use `model.to_protobuf()` and `Model.from_protobuf(message, input_root=...)` to exchange typed settings.
Run `make generate-protobuf` after changing the definitions in `src/proto`.
The public dataclasses retain their Python constructors, defaults and validation methods.
`make lint` checks generated messages, stubs and editor schemas.
