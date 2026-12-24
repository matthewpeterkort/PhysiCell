# Contributing

## Development setup

Check out the pinned repository skills with `git submodule update --init --recursive`. Install the test dependencies in a Python 3.10 or later environment with `python -m pip install -e '.[test,viz,au565]'`. Install a C++20 compiler, libyaml development headers and pkg-config. The [Kokkos build](user-guide.md#build-and-choose-a-precision) needs CMake and Git. Use `make check` for native host tests and `make check-kokkos` for the shared kernels on CUDA or SYCL.

Run `make lint` before submitting. It checks experiment layout, model inputs, schema fields, generated C++ and Python tables, documentation links, source boundaries and Python lint rules.

Give each study one config with named interventions. Share well cases in the [test catalog](../tests/fixtures/wells/experiment.yaml). Keep exploratory scripts, candidate configs and generated runs under ignored `build/`. The experiment lint uses the schemas to flag fixed numeric inputs in study builders. Supply a new kinetic value in the config and pass it through the builder.

```sh
make lint
make -j4 check
make -j4 check PRECISION=fp64
make -j4 check SLOT_BITS=64
make -j4 check-precision
make check-analysis
python -m pytest -m 'not gpu' --ignore=tests/python/integration/test_validation.py
make tidy-unused
```

`make tidy-unused` uses clang-tidy on host sources, the Python binding, and host test sources. CI rejects unused declarations, dead stores, and reads after a move. The check works per translation unit, so it cannot identify an externally visible function with no callers across the program.

Backend compiler rules enable the unused-variable and set-but-unused-variable checks as errors. CUDA passes the flags to its host compiler. The SYCL compiler applies them directly. The existing backend build jobs run these checks.

The native tests use [GoogleTest 1.17.0](https://github.com/google/googletest/releases/tag/v1.17.0). The test targets fetch the pinned source into `build/googletest-src`. Set `GTEST_SRC` to an existing checkout for offline builds. The simulator and Python extension build independently of GoogleTest. To rerun a single native case, pass `--gtest_filter` to its executable.

```sh
build/fp32/test_metabolism --gtest_filter='Metabolism.Biosynthesis*'
```

- [`tests/cpp/`](../tests/cpp) contains GoogleTest cases for native engine code, plus the native test utilities. Run the host suite with `make check`.
- [`tests/python/api/`](../tests/python/api) covers the Python package, including bindings, model and YAML round-trips, and snapshot readers. Run it with `python -m pytest tests/python/api`.
- [`tests/python/integration/`](../tests/python/integration) drives the compiled simulator through its public entry points. The GPU suite discovers tests in this directory. Model validation and multi-GPU checks run separately.
- [`tests/python/tools/`](../tests/python/tools) covers repository scripts, examples and source checks.

These host checks run without a CUDA installation. On Linux with the CUDA toolchain, use `make check-models` to run `tests/python/integration/test_validation.py` against the built executable with no visible GPU. The [user guide](user-guide.md#build-and-choose-a-precision) describes precision and slot-width combinations. Validate both precisions whenever you change arithmetic or a device record. See [validation](validation.md) for the difference between exact comparisons and tolerance checks.

To run the same Markdown checks as CI, use Node.js 24 from the repository root.

```sh
git ls-files -z '*.md' | xargs -0 npx --yes markdownlint-cli2@0.24.2 --config .github/.markdownlint-cli2.jsonc
```

The optional local hooks use pre-commit, PyYAML, Git’s clang-format helper, clang-format and Ruff. Activate the development environment when running the hooks. Put both LLVM tools on your PATH. Run `pre-commit install` from the checkout to enable them. Format changed code separately from behavioral work when a broad reformat would obscure the review.

## GPU checks on ARC

To run a simulation, follow the [ARC launch guide](arc.md). To test the engine, submit from the checkout on ARC with the test environment active. GitHub runners compile for A40 and A100 and validate models without a GPU. The Slurm suite copies the source and test inputs to a job-local directory, builds there, and runs the kernels on hardware. The job removes its temporary copy at exit. The Slurm log stays in the submission directory. Fetch GoogleTest and Kokkos on the login node so the job can build offline.

```sh
make build/googletest-src/googletest/include/gtest/gtest.h build/kokkos-src/CMakeLists.txt
sbatch scripts/arc/check_gpu.sbatch
```

The default job requests two A100s. It runs the model, GPU, memory, peer and precision checks. To exercise wide slots, use `sbatch --export=ALL,SLOT_BITS=64 scripts/arc/check_gpu.sbatch`. For a single-device check on an A40, use the A40 target and omit the peer suite.

```sh
export KOKKOS_ARCH=AMPERE86
export NVCC_FLAGS="-O3 -std=c++20 -arch=sm_86"
sbatch --partition=gpu --gpus=a40:1 scripts/arc/check_gpu.sbatch single
```

To submit those checks from a workstation that has `gh`, `git` and SSH access to ARC, poll owner pull requests labeled `run-arc` with [`scripts/arc/poll_run_arc.py`](../scripts/arc/poll_run_arc.py). The poller fetches the pull request locally, streams that commit to a temporary directory under `$HOME` on ARC, and submits from there. ARC does not need a git clone.

```sh
python3 scripts/arc/poll_run_arc.py --ssh-host <arc-ssh-host> --once
```

On an ARC login node with local Slurm tools, omit `--ssh-host`. The poller default job is `sbatch --partition=gpu,a100 --gpus=1 scripts/arc/check_gpu.sbatch single`, so Slurm can start on the first free A40 or A100. Override `--partition`, `--gpus` or `--mode` on the command line, or with an `arc-run:` line or `arc-run` fenced block in the pull request body or an owner comment. The script skips forks and other authors, checks out the head SHA in a temporary worktree, and posts the Slurm result on the pull request. The script header lists the accepted syntax.

For a CUDA change, paste the final `GPU_CHECK` line, suite mode and slot width into the PR. Only exit code zero passes. Pair the result with the exact tested source. On Linux reproduce the source hash with the same command as the script.

```sh
find Makefile make src -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum
```

## Report a problem

Open a [GitHub issue](https://github.com/matthewpeterkort/PhysiCell/issues) with the revision, command, smallest shareable input, expected behavior, and observed result. For a GPU problem include the card model, GPU count, CUDA version, precision, and slot width. For a new model capability, link a public reference and describe how to check the result.

## Review and documentation

Keep commits small and focused. Explain the change in behavior or ownership and include a regression check. Preserve applicable notices and the [BSD-3-Clause license](../LICENSE). Code removed before `c0697b5` can be recovered with `git show 3e222d2:<path>`.

Document current behavior and supported models. Keep superseded experiments in Git history. Publish performance results only for a representative model, with inputs, precision, hardware, build hash, output policy, limitations and reproduction commands. Every benchmark data file needs a direct citation from a maintained page. Leave capacity experiments and machine-specific logs out of the repository.
