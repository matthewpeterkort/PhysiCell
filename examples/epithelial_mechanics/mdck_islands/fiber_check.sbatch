#!/usr/bin/env bash
#SBATCH --job-name=mdck-fibers
#SBATCH --partition=gpu
#SBATCH --gpus=a40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:04:00

set -euo pipefail
source scripts/arc/environment.sh
scratch=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/fibers.$SLURM_JOB_ID.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
export TMPDIR="$scratch" CUDA_CACHE_PATH="$scratch/cuda" PYTHONPATH=".:python:tests/python"
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export PHYSICELL_EXECUTABLE="$PWD/project_gpu"
sha256sum "$PHYSICELL_EXECUTABLE"
test-env/bin/python -m pytest -p no:cacheprovider --require-gpu -q --tb=short tests/python/integration/test_finite_voronoi.py
bash "$1/batch.sbatch" "$1"
