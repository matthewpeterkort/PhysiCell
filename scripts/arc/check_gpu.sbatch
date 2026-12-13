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
if ! command -v nvcc >/dev/null; then
    module load cuda/13.0.2
fi
if ! pkg-config --exists yaml-0.1; then
    for metadata in /arc/software/*/spack/opt/spack/linux-x86_64_v3/libyaml-*/lib/pkgconfig/yaml-0.1.pc; do
        [[ -r "$metadata" ]] || continue
        libdir=$(dirname "$(dirname "$metadata")")
        export PKG_CONFIG_PATH="$libdir/pkgconfig:${PKG_CONFIG_PATH:-}"
        export LD_LIBRARY_PATH="$libdir:${LD_LIBRARY_PATH:-}"
        break
    done
fi
pkg-config --exists yaml-0.1

export PYTHONPATH="$PWD/python:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export NVCC_FLAGS="${NVCC_FLAGS:--O3 -std=c++20 -arch=sm_80}"
build_id=$(find Makefile src -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -d ' ' -f 1)
printf 'GPU checks for Slurm job %s, source %s\n' "$SLURM_JOB_ID" "$build_id"
mode=${1:-all}
export SLOT_BITS="${SLOT_BITS:-32}"
trap 'printf "GPU_CHECK job=%s source=%s exit=%d mode=%s slots=%s\n" "$SLURM_JOB_ID" "$build_id" "$?" "$mode" "$SLOT_BITS"' EXIT
case "$mode" in
    all) suites=(check-models check-gpu check-gpu-memcheck check-multi-gpu) ;;
    single) suites=(check-models check-gpu check-gpu-memcheck) ;;
    kernels) suites=(check-models) ;;
    *) echo "Usage: sbatch scripts/arc/check_gpu.sbatch [all|single|kernels]" >&2; exit 2 ;;
esac

jobs=${SLURM_CPUS_PER_TASK:-1}
for precision in fp64 fp32; do
    for suite in "${suites[@]}"; do
        make -j"$jobs" PRECISION="$precision" "$suite"
    done
done
make -j"$jobs" check-precision-gpu
make project_gpu
