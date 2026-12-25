#!/usr/bin/env bash
#SBATCH --job-name=physicell-check
#SBATCH --partition=a100
#SBATCH --gpus=a100:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --cpu-freq=Performance
#SBATCH --time=00:30:00

set -euo pipefail
: "${SLURM_JOB_ID:?Submit this script through Slurm on ARC}"
checkout=$PWD
source "$checkout/scripts/arc/environment.sh"

export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
# The CLI and the Python extension share one set of objects per precision.
export CXXFLAGS="${CXXFLAGS:--O3 -std=c++20} -fPIC"
export NVCC_FLAGS="${NVCC_FLAGS:--O3 -std=c++20 -arch=sm_80} -Xcompiler=-fPIC"
export PYTHON_CFLAGS='$(PYTHON_LIMITED_FLAGS)'
export KOKKOS_ARCH="${KOKKOS_ARCH:-AMPERE80}"
mode=${1:-all}
if [[ -z ${GTEST_SRC:-} && -f "$checkout/build/googletest-src/googletest/include/gtest/gtest.h" ]]; then
    export GTEST_SRC="$checkout/build/googletest-src"
fi
export SLOT_BITS="${SLOT_BITS:-32}"

work=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/physicell-check-${SLURM_JOB_ID}.XXXXXXXX")
build_id=
cleanup() {
    status=$?
    trap - EXIT
    if [[ -n "$build_id" ]]; then
        printf 'GPU_CHECK job=%s source=%s exit=%d mode=%s slots=%s\n' \
            "$SLURM_JOB_ID" "$build_id" "$status" "$mode" "$SLOT_BITS"
    fi
    rm -rf -- "$work"
    exit "$status"
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
export TMPDIR="$work" CUDA_CACHE_PATH="$work/cuda-cache"
cp -Rp \
    "$checkout/Makefile" \
    "$checkout/make" \
    "$checkout/pyproject.toml" \
    "$checkout/src" \
    "$checkout/third_party" \
    "$checkout/tests" \
    "$checkout/scripts" \
    "$checkout/examples" \
    "$work/"
cd "$work"
export PYTHONPATH="$PWD/src/python:$PWD/tests/python:${PYTHONPATH:-}"
export PYTEST_ADDOPTS="${PYTEST_ADDOPTS:-} -c pyproject.toml --rootdir=. --confcutdir=."
build_id=$(find Makefile make pyproject.toml src third_party -type f \
    ! -path '*/__pycache__/*' ! -path '*.egg-info/*' ! -name '*.pyc' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -d ' ' -f 1)

printf 'GPU checks for Slurm job %s, source %s\n' "$SLURM_JOB_ID" "$build_id"

case "$mode" in
    all) suites=(check-models check-gpu-with-bindings check-gpu-memcheck check-multi-gpu) ;;
    single) suites=(check-models check-gpu-with-bindings check-gpu-memcheck) ;;
    kernels) suites=(check-models) ;;
    *) echo "Usage: sbatch scripts/arc/check_gpu.sbatch [all|single|kernels]" >&2; exit 2 ;;
esac

# Poller submissions may inherit a bare login Python. Use the same interpreter
# for pytest and the extension headers, without installing into the login env.
select_python() {
    local candidate
    local -a candidates
    if [[ -n ${PYTHON:-} ]]; then
        candidates=("$PYTHON")
    else
        mapfile -t candidates < <(type -aP python3)
        candidates+=("$checkout/.venv/bin/python")
    fi
    for candidate in "${candidates[@]}"; do
        if "$candidate" -c 'import sys, numpy, pytest, yaml, physicell_api.expression_pb2
sys.exit(sys.version_info < (3, 10) or pytest.version_tuple < (8,))' 2>/dev/null; then
            export PYTHON="$candidate"
            return
        fi
    done

    echo "Creating a job-local test environment. For offline jobs, export PYTHON with .[test] installed."
    "${PYTHON:-python3}" -m venv "$work/.venv"
    export PYTHON="$work/.venv/bin/python"
    "$PYTHON" -m pip install -q '.[test]'
}
select_python
echo "GPU check Python: $PYTHON"

jobs=${SLURM_CPUS_PER_TASK:-1}
for precision in fp64 fp32; do
    for suite in "${suites[@]}"; do
        make -j"$jobs" PRECISION="$precision" "$suite"
    done
done
make -j"$jobs" check-precision-gpu
