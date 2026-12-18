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

# Each job gets a clean build for the allocated GPU, even in a shared checkout.
work=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/physicell.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
cp -R Makefile src extensions "$work/"
make -C "$work" -j"${SLURM_CPUS_PER_TASK:-1}" project_gpu \
    KOKKOS_ARCH="AMPERE${arch#sm_}" NVCC_FLAGS="-O3 -std=c++20 -arch=$arch" PRECISION="${PRECISION:-fp32}" SLOT_BITS="${SLOT_BITS:-32}"

root=${RUN_ROOT:-output}
destination="$root/arc-$SLURM_JOB_ID"
mkdir -p -- "$root"
mkdir -- "$destination"
printf 'Slurm job %s, %s GPU(s), %s, output %s\n' "$SLURM_JOB_ID" "$gpus" "$arch" "$destination"
"$work/project_gpu" --gpus "$gpus" --run-dir "$destination" "$@"
