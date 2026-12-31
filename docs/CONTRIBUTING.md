# Contributing

## Development setup

Check out the pinned repository skills with `git submodule update --init --recursive`. Install the test dependencies in a Python 3.10 or later environment with `python -m pip install -e '.[test]'`. Install a C++20 compiler, libyaml development headers and pkg-config. The [Kokkos build](user-guide.md#build-and-choose-a-precision) needs CMake and Git. Use `make check` for native host tests and `make check-kokkos` for the shared kernels on CUDA or SYCL. `make check` includes the host-adapter temporal chemotaxis component cases; `make check-kokkos` includes their device-adapter cases and also runs `make check-resident`.

```sh
make -j4 check
make -j4 check PRECISION=fp64
make -j4 check SLOT_BITS=64
make -j4 check-precision
make check-analysis
python -m pytest -m 'not gpu' --ignore=tests/python/integration/test_validation.py
make tidy-unused
ruff check src/python tools tests examples
make check-boundaries lint
```

Use the [PC rule guide](engine-architecture.md#extending-the-contracts) to trace a diagnostic to its owner. The [Make targets](../Makefile) group checks by scope.

| Target | Coverage |
| --- | --- |
| `make check-resident` | Host-side lifecycle tests compiled with the backend toolchain, including temporal adaptation seeding, division, relocation, type change, checkpoint and disabled-owner cases |
| `make check-state` | Resident ownership, phase order, snapshot writers and portable device code |
| `make check-includes BACKEND=sycl` or `BACKEND=cuda` | Include boundaries, schema reachability and source registration for one backend |
| `make check-architecture` | Includes, state, schema round trips, Python API checks and native test collection |
| `make check-boundaries` | Architecture checks plus checker regressions, standalone header compilation in both precisions and Python boundary tests |
| `make lint` | Architecture checks, tracked links and Ruff |

The host C++20 compiler builds the [checker](../tools/architecture) without Clang development libraries. Collection verifies that model validation tests cover both readers. Use `make check-native-contracts` with a backend toolchain to run those cases through model preparation. `make check-kokkos` depends directly on `make check-resident`, and `make check-native-contracts` reaches it through `check-native-with-bindings`. `make check-resident` builds `test_resident_protein` and `test_temporal_adaptation` with the backend compiler and headers and runs their host-side lifecycle cases.

Review [why we generate configuration records](engine-architecture.md#why-flatbuffers). After editing the [configuration schemas](../src/schema/README.md), run `make flatbuffers`. [The installer](../tools/codegen/install_flatc.sh) finds or installs the [pinned `flatc`](../third_party/flatbuffers/VERSION) for [the generator](../tools/codegen/generate_flatbuffers.py). When `flatc` is available, `make lint` checks for stale generated files.

`make tidy-unused` uses clang-tidy on host sources, the Python binding, and host test sources. CI rejects unused declarations, dead stores, and reads after a move. The check works per translation unit, so it cannot identify an externally visible function with no callers across the program.

Backend compiler rules enable the unused-variable and set-but-unused-variable checks as errors. CUDA passes the flags to its host compiler. The SYCL compiler applies them directly. The existing backend build jobs run these checks.

The native tests use [GoogleTest 1.17.0](https://github.com/google/googletest/releases/tag/v1.17.0). The test targets fetch the pinned source into `build/googletest-src`. Set `GTEST_SRC` to an existing checkout for offline builds. The simulator and Python extension build independently of GoogleTest. To rerun a single native case, pass `--gtest_filter` to its executable.

```sh
build/fp32/test_metabolism --gtest_filter='Metabolism.Biosynthesis*'
```

- [`tests/cpp/`](../tests/cpp) contains [architecture regressions](../tests/cpp/test_architecture.cpp), [compile-time checks](../tests/cpp/test_contracts.cpp), GoogleTest cases for native engine code, plus the native test utilities. The [temporal chemotaxis component cases](../tests/cpp/test_temporal_chemotaxis.cpp) run in `make check` with the host adapter and in `make check-kokkos` with the device adapter; the [temporal adaptation lifecycle cases](../tests/cpp/test_temporal_adaptation.cpp) run under `make check-resident`. Run the host suite with `make check`.
- [`tests/python/api/`](../tests/python/api) covers the Python package, including bindings, model and YAML round-trips, and snapshot readers. Run it with `python -m pytest tests/python/api`.
- [`tests/python/integration/`](../tests/python/integration) drives the compiled simulator through its public entry points. The GPU-marked [Berg and Brown example test](../tests/python/integration/test_berg_brown_example.py) launches the root `project_gpu` on a shortened copy of the example and checks the 125 deterministic cells and drift-speed report; `make check-gpu` selects it, and it can be run alone with `python -m pytest -q --require-gpu tests/python/integration/test_berg_brown_example.py` where `project_gpu` exists.
- [`tests/python/tools/`](../tests/python/tools) covers repository scripts, examples and source checks. `make check-analysis` runs the snapshot, fixture, migration and matched-ID drift-speed tool tests, including [synthetic drift-speed cases](../tests/python/tools/test_drift_speed.py).

These host checks run without a CUDA installation. On Linux with the CUDA toolchain, use `make check-models` to run the integration cases marked `native_yaml`, including the temporal chemotaxis validation cases, against the built executable with no visible GPU. Run tests on Phoenix using an appropriate available route. GPU tests must use the verified physical NVIDIA GPU 1 CUDA bridge, and a CPU backend is not a valid substitute for a GPU test. Non-test support work such as lint and data analysis remains on Moonshot. The [user guide](user-guide.md#build-and-choose-a-precision) describes precision and slot-width combinations. Validate both precisions whenever you change arithmetic or a device record. See [validation](validation.md) for the difference between exact comparisons and tolerance checks.

The [C++20 link checker](../tools/architecture/links.h) checks tracked Markdown paths, heading fragments and benchmark citations. Include new pages in the Git index before checking them. Run the following from the repository root with Node.js 24 for the same Markdownlint version as [CI](../.github/workflows/ci.yml).

```sh
git diff --check
make check-links
git ls-files -z '*.md' | xargs -0 npx --yes markdownlint-cli2@0.24.2 --config .github/.markdownlint-cli2.jsonc
```

The optional local hooks use pre-commit, Git’s clang-format helper, clang-format and Ruff. Put both LLVM tools on your PATH. Run `pre-commit install` from the checkout to enable them. Format changed code separately from behavioral work when a broad reformat would obscure the review.

## GPU checks on ARC

To run a simulation, follow the [ARC launch guide](arc.md). To test the engine, submit from the checkout on ARC with the test environment active. GitHub runners compile for A40 and A100 and validate models without a GPU. The Slurm suite copies the source and test inputs to a job-local directory, builds there, and runs the kernels on hardware. The job removes its temporary copy at exit. The Slurm log stays in the submission directory. Fetch GoogleTest on the login node so the job can use that checkout.

```sh
make build/googletest-src/googletest/include/gtest/gtest.h
sbatch tools/arc/check_gpu.sbatch
```

The default job requests two A100s. It runs the model, GPU, memory, peer and precision checks. To exercise wide slots, use `sbatch --export=ALL,SLOT_BITS=64 tools/arc/check_gpu.sbatch`. For a single-device check on an A40, use the A40 target and omit the peer suite.

```sh
export NVCC_FLAGS="-O3 -std=c++20 -arch=sm_86"
sbatch --partition=gpu --gpus=a40:1 tools/arc/check_gpu.sbatch single
```

For a CUDA change, paste the final `GPU_CHECK` line, suite mode and slot width into the PR. Only exit code zero passes. Pair the result with the exact tested source. On Linux reproduce the source hash with the same command as the script.

```sh
find Makefile make pyproject.toml src third_party/flatbuffers -type f \
    ! -path '*/__pycache__/*' ! -path '*.egg-info/*' ! -name '*.pyc' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum
```

## Report a problem

Open a [GitHub issue](https://github.com/matthewpeterkort/PhysiCell/issues) with the revision, command, smallest shareable input, expected behavior, and observed result. For a GPU problem include the card model, GPU count, CUDA version, precision, and slot width. For a new model capability, link a public reference and describe how to check the result.

## Review and documentation

Keep commits small and focused. Explain the change in behavior or ownership and include a regression check. Preserve applicable notices and the [BSD-3-Clause license](../LICENSE). Code removed before `c0697b5` can be recovered with `git show 3e222d2:<path>`.

Document current behavior and supported models. Keep superseded experiments in Git history. Publish performance results only for a representative model, with inputs, precision, hardware, build hash, output policy, limitations and reproduction commands. Every benchmark data file needs a direct citation from a maintained page. Leave capacity experiments and machine-specific logs out of the repository.

Analysis tools live under `tools/analysis/` (or the existing tool directory for their subject) and need a README documenting the metric, units, measurement procedure and limitations. Put user-facing usage in maintained `docs/` pages so the documented-command smoke test exercises each CLI's `--help`, and keep `tests/python/tools/` script coverage wired into `make check-analysis` when appropriate.
