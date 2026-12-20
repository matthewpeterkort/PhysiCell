#!/usr/bin/env bash
#SBATCH --job-name=physicell-build
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --time=00:15:00

set -euo pipefail
: "${SLURM_JOB_ID:?Submit from the repository root with sbatch scripts/arc/build_cuda.sbatch}"
source scripts/arc/environment.sh

arch=${ARC_CUDA_ARCH:-sm_86}
case "$arch" in
    sm_80|sm_86) ;;
    *) echo "Expected ARC_CUDA_ARCH to be sm_80 or sm_86, got $arch" >&2; exit 1 ;;
esac
precision=${PRECISION:-fp32}
slots=${SLOT_BITS:-32}
destination="build/arc-cuda/$arch/$precision-$slots"
objects="$destination/obj"
mkdir -p -- "$destination"
exec 9>build/arc-cuda/build.lock
flock 9
make -j"${SLURM_CPUS_PER_TASK:-1}" "$objects/project_gpu" BACKEND=cuda BUILD="$objects" \
    KOKKOS_ARCH="AMPERE${arch#sm_}" NVCC="$(readlink -f "$(command -v nvcc)")" \
    NVCC_FLAGS="${NVCC_FLAGS:--O3 -std=c++20 -arch=$arch}" \
    CXXFLAGS="${CXXFLAGS:--O3 -std=c++20}" PRECISION="$precision" SLOT_BITS="$slots"

binary=$(mktemp "$destination/project_gpu.XXXXXXXX")
trap 'rm -f -- "$binary"' EXIT
cp -p -- "$objects/project_gpu" "$binary"
mv -f -- "$binary" "$destination/project_gpu"
printf 'Prebuilt CUDA executable %s\n' "$PWD/$destination/project_gpu"
