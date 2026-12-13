# Contributing

## Development setup

Check out the pinned repository skills with `git submodule update --init --recursive`. Install the test dependencies in a Python 3.10 or later environment with `python -m pip install -e '.[test]'`. Install a C++20 compiler, libyaml development headers and pkg-config. Linux GPU builds also need CUDA with CUB and a working NVIDIA driver.

```sh
make -j4 check
make -j4 check PRECISION=fp64
make -j4 check SLOT_BITS=64
make -j4 check-precision
make check-analysis
python -m pytest -m 'not gpu'
make tidy-unused
ruff check python scripts tests
python scripts/check_links.py
```

The [user guide](docs/user-guide.md#build-and-choose-a-precision) describes precision and slot-width combinations. Preserve the shared implementation. Validate both precisions whenever you change arithmetic or a device record. See [validation](docs/validation.md) for the difference between exact comparisons and tolerance checks.

The optional local hooks use pre-commit, Git’s clang-format helper, clang-format and Ruff. Put both LLVM tools on your PATH. Run `pre-commit install` from the checkout to enable them. Format changed code separately from behavioral work when a broad reformat would obscure the review.

## GPU checks on ARC

To run a simulation, follow the [ARC launch guide](docs/arc.md). To test the engine, submit from the checkout on ARC with the test environment active. ARC runs GPU checks through Slurm. GitHub runners only compile the CUDA targets.

```sh
sbatch scripts/arc/check_gpu.sbatch
```

The default job requests two A100s. It runs the model, GPU, memory, peer and precision checks. To exercise wide slots, use `sbatch --export=ALL,SLOT_BITS=64 scripts/arc/check_gpu.sbatch`. For a single-device check on an A40, use the A40 target and omit the peer suite.

```sh
export NVCC_FLAGS="-O3 -std=c++20 -arch=sm_86"
sbatch --partition=gpu --gpus=a40:1 scripts/arc/check_gpu.sbatch single
```

For a CUDA change, paste the final `GPU_CHECK` line, suite mode and slot width into the PR. Only exit code zero passes. Pair the result with the exact tested source. On Linux reproduce the source hash with the same command as the script.

```sh
find Makefile src extensions -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum
```

## Review and documentation

Keep commits small and focused. Explain the change in behavior or ownership and include a regression check. Preserve applicable notices and the [BSD-3-Clause license](LICENSE). Code removed before `c0697b5` can be recovered with `git show 3e222d2:<path>`.

Document current behavior and supported models. Keep superseded experiments in Git history. Publish performance results only for a representative model, with inputs, precision, hardware, build hash, output policy, limitations and reproduction commands. Every benchmark data file needs a direct citation from a maintained page. Leave capacity experiments and machine-specific logs out of the repository.
