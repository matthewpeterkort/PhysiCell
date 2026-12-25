#!/usr/bin/env bash
#SBATCH --job-name=physicell
#SBATCH --partition=gpu
#SBATCH --gpus=a40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:15:00

set -euo pipefail
: "${SLURM_JOB_ID:?Submit from the repository root with sbatch scripts/arc/run.sbatch}"
source scripts/arc/environment.sh

gpus=${SLURM_GPUS_ON_NODE:?Missing GPU allocation}
capability=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | sort -u)
case "$capability" in
    8.0) arch=sm_80 ;;
    8.6) arch=sm_86 ;;
    *) echo "Expected an ARC A40 or A100 allocation, got compute capability $capability" >&2; exit 1 ;;
esac

binary=${PHYSICELL_EXECUTABLE:-}
if [[ -n "$binary" ]]; then
    if [[ ! -x "$binary" ]]; then
        printf 'Prebuilt PhysiCell executable is missing or not executable: %s\n' "$binary" >&2
        exit 1
    fi
else
    # Build in a private directory to isolate this job from other builds.
    work=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/physicell.XXXXXXXX")
    trap 'rm -rf -- "$work"' EXIT
    cp -R Makefile make src third_party "$work/"
    make -C "$work" -j"${SLURM_CPUS_PER_TASK:-1}" project_gpu \
        KOKKOS_ARCH="AMPERE${arch#sm_}" NVCC_FLAGS="-O3 -std=c++20 -arch=$arch" PRECISION="${PRECISION:-fp32}" SLOT_BITS="${SLOT_BITS:-32}"
    binary="$work/project_gpu"
fi

root=${RUN_ROOT:-output}
destination="$root/arc-$SLURM_JOB_ID"
mkdir -p -- "$root"
mkdir -- "$destination"
printf 'Slurm job %s, %s GPU(s), %s, output %s\n' "$SLURM_JOB_ID" "$gpus" "$arch" "$destination"
"$binary" --gpus "$gpus" --run-dir "$destination" "$@"
