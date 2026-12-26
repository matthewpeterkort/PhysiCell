# Validation

The checks answer three different questions. Does the code preserve the data it claims to preserve? Does rounding stay within stated numerical limits? Do large populations show comparable aggregate behavior? Passing these checks does not establish biological validity for an arbitrary model.

## Glioblastoma model

The results below come from the retired compiled model. The [current YAML demo](../examples/glioblastoma/model.yaml) uses different rules. The [glioblastoma example](../examples/glioblastoma/README.md) uses different inputs for the paper comparison and the synthetic benchmark.

- The [PBT025 comparison](glioblastoma-validation.md) measures removal among 37,110 initially marker-positive cells. The [ten-seed results](../examples/glioblastoma/results/pbt025.csv) include two dose schedules, a shuffled control, and a separate two-hour CPU and CUDA check.
- The [daily counts](../examples/glioblastoma/results/daily.csv) and [tissue projections](../examples/glioblastoma/results/maps.npz) describe the archived synthetic run. The [performance comparison](../examples/glioblastoma/README.md#performance) separates the measured one-hour CPU speedup from the 21-day CPU projection.

## What runs where

| Check | Where | What must agree |
| --- | --- | --- |
| `make check` | Linux or macOS | Solver against an independent scalar calculation, frozen pairs, small moves, MAT I/O, slots and identifiers |
| `make check-precision` | Linux or macOS | Both host component adapters against the [kernel bounds](../tests/python/tools/compare_precision.py) |
| `make check-example-pairs` | Host C++ and Python | Standalone builders, authored ordering, presence and identical PCM2 bytes |
| `make check-schema-golden` | Host C++ and Python | Prepared inputs against frozen references. Set the matching Serial CLI and extension to replay short runs |
| `make check-analysis` | Host Python | Snapshot decoding, fixture generation and XML migration |
| `python -m pytest -m 'not gpu and not native and not native_yaml'` | Host Python | Analysis, input generation, comparison, and launch checks without a built simulator |
| `make check-models` | Linux with the executable | Model parsing and capacity validation without a visible GPU |
| `make check-gpu` | One NVIDIA GPU | Real kernels, coupled metabolism budgets, repeated runs, cell events, checkpoints, snapshots, host columns, and Python integration |
| `make BACKEND=sycl check-gpu` | One Intel GPU | The same integration suite using the [SYCL build](user-guide.md#intel-gpus-with-sycl). |
| `make check-gpu-memcheck` | One NVIDIA GPU | Compute Sanitizer checks population storage and restart without snapshots |
| `make check-multi-gpu` | Peer-connected GPUs | [Selected models](../tests/python/integration/test_multi_gpu.py) agree across device counts |
| `make check-precision-gpu` | NVIDIA GPU | Actual CUDA results in both precisions against the same numerical bounds |

`make check-kokkos` runs the shared component tests with CUDA by default or SYCL with `BACKEND=sycl`. The host reference tests run separately with `make check`. The CLI and Python extension share one position-independent engine build within `make check-gpu`. [CI](../.github/workflows/ci.yml) runs CUDA model validation and the host-side Kokkos lifecycle tests with no visible GPU, checks host code with sanitizers and clang-tidy, and verifies Markdown links. The [ARC suite](../tools/arc/check_gpu.sbatch) runs on hardware. The optional replay in `make check-gpu-parity` runs separately and requires a hash-pinned reference binary.

The [model validation suite](../tests/python/integration/test_validation.py) checks the default cell cycle, canonical cycle names, native special-case diagnostics and rejected choices. The same suite exercises domain geometry, time steps, snapshot settings, random seeds, and selected CUDA options. Extend the corresponding matrix when adding a setting or a cycle. For other settings, the [settings reference](settings-reference.md) records the runtime support contract. Add a representative model for each new setting or interaction and a GPU test when the setting changes simulation behavior.

### Mechanism contracts

Use [one_voxel and limited_resource](../tests/python/mechanism_cases.py) for small public models. Mark input tests with `@pytest.mark.native` and call `validate_input(model)` or `validate_input(path, error="expected diagnostic")`. Pytest runs the FlatBuffers extension and direct YAML CLI cases independently. Plain pytest skips missing readers and runs each available one. Use `pytest -m native --require-native` to require both without a visible GPU. Set `PHYSICELL_TEST_EXTENSION` for an uninstalled extension. The `native_yaml` marker selects the CLI cases for `make check-models`. `make check-gpu` requires the extension and CLI for integration tests.

The [mechanism examples](../tests/python/integration/test_mechanism_contracts.py) check named columns and units by stable ID. Compare post-checkpoint frames by simulation time, including the shared field and any persistent state that affects later observations.

### Python wheels

The [wheel workflow](../.github/workflows/wheels.yml) builds the base package and both native backends from one source archive. Both native jobs compile the Python extension, repair the resulting wheel, check its distribution metadata, and install it in a fresh environment. The CUDA job imports the extension with a driver stub. The Intel job checks imports from both a virtual environment and a user install. Use `make check-gpu` on the target GPU for hardware validation.

The Intel OpenCL CPU runtime has produced incorrect prefix sums in a standalone Kokkos 5.3.1 test with oneAPI 2026.3. The 2,048-element case passed, while the 3,376-element case first diverged at index 2,049. Incorrect offsets can cause a crash during neighbor search. The SYCL CPU path uses a single work item for engine scans to avoid the faulty cross-work-group operation. CUDA and physical SYCL GPUs keep the parallel scan.

The 4,096-cell motility cases reproduced an OpenCL CPU runtime crash with vectorization enabled. Set `CL_CONFIG_USE_VECTORIZER=false` when running these regressions on the oneAPI CPU device. The CPU device uses a stable host sort because oneDPL's device radix sort requires subgroup vectorization.

## Exact checks

IDs and graph references are integers. The [snapshot tests](../tests/python/api/test_snapshot.py) cover large IDs, malformed payloads and both scalar widths. Within one precision, the [integration tests](../tests/python/api/test_python_bindings.py) compare decoded compact and legacy values by their bits. The two file layouts have different bytes. A state fingerprint is a fast regression signal and cannot establish equality by itself.

The [restart suite](../tests/python/integration/test_checkpoint.py) starts a new process at a saved timestep and compares every subsequent snapshot payload and manifest byte for byte with an uninterrupted run. Cases include division, removal, attacks, springs, empty populations and host-backed columns. [Peer tests](../tests/python/integration/test_multi_gpu.py) exercise restart on connected GPUs on a single host. These checks compare runs within each precision.

## Numerical checks

The [component cases](../tests/cpp/test_precision.cpp) evaluate the field, rules, volume updates and lifecycle timing. The bounds below are test thresholds for these inputs. Choose model-specific tolerances before making a scientific comparison.

| Quantity | Acceptance |
| --- | --- |
| Diffusion, 10,000 steps | Relative L2 and maximum-norm errors at most 0.02 |
| Mass in the closed diffusion test | Each run drifts by at most 0.01 relative to its initial mass. The cross-build difference is at most 0.02. |
| Uniform concentration without decay | Exactly unchanged in FP32 in the [uniform-field test](../tests/cpp/test_diffusion.cpp) |
| Hill and rule response | Maximum absolute error at most 0.00005 |
| Volume update | Maximum scaled error at most 0.000005 |
| Fixed-duration transitions | At most one phenotype step apart |

[Position tests](../tests/cpp/test_positions.cpp) check motion close to force balance, grid boundaries and event draws. [Mechanics tests](../tests/cpp/test_diffusion_integration.cpp) check forces, pressure and movement. Discrete choices near a threshold can diverge even when the numerical values are close.

## Reproduce the large population check

Use the [comparison tool](../tools/validation/compare_populations.py) from the repository root. It scales the [simple fixture](../tests/fixtures/growing/model.yaml) to ten million randomly placed cells, with a cubic domain from −1,800 to +1,800 µm on each axis. The directory name is historical. Division, death and motility are disabled in this fixture. It exercises mechanics and uptake. Event-specific tests cover other paths.

Run on a CUDA machine with room for all three output directories. The following commands use a fresh working directory for every invocation.

```sh
set -eu
python -m pip install -e '.[test]'
make -j8 PRECISION=fp64
make -j8 PRECISION=fp32
work=$(mktemp -d)
for seed in 5 6
do
    python tools/validation/compare_populations.py prepare --seed "$seed" --output "$work/$seed.yaml"
done

for trial in fp64-5 fp64-6 fp32-5
do
    precision=${trial%-*}
    seed=${trial#*-}
    "build/$precision/project_gpu" "$work/$seed.yaml" --gpus 1 --capacity 10000000 \
        --snapshots on --snapshot-format compact --run-dir "$work/$trial"
    python tools/validation/compare_populations.py summarize "$work/$trial" --output "$work/$trial.json"
done

python tools/validation/compare_populations.py compare --fp64-a "$work/fp64-5.json" \
    --fp64-b "$work/fp64-6.json" --fp32 "$work/fp32-5.json" --output "$work/comparison.json"
```

Inspect the summary files before deleting the run directories. Compare the same time points, mesh and substrate names. At each time and in each bin, require the absolute FP32 difference from seed 5 in FP64 to be no larger than the absolute difference between the two FP64 seeds. A zero reference difference requires equality. Failure returns a nonzero exit code.

The tool checks live, dead and total counts, necrotic fraction, radial density, radial concentrations, total substrate mass, pressure and contact histograms. The initial contact histogram is undefined until the first mechanics pass. The comparison uses 48 radial shells by default. The mesh, bin edges and treatment of undefined values are in the summaries.

Two seeds provide a regression test for these inputs. They cannot characterize a distribution of outcomes. For a growing or interacting model, check event frequencies, spatial structure and long-run outcomes against independent observations or a trusted baseline before drawing biological conclusions.
