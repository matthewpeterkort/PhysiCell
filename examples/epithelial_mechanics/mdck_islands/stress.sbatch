#!/usr/bin/env bash
#SBATCH --job-name=mdck-stress
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=00:20:00

set -euo pipefail
scratch=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/mdck-stress.$SLURM_JOB_ID.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
export TMPDIR="$scratch" PYTHONPATH=python PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
test-env/bin/python "$1/stress_batch.py" "stress-$SLURM_JOB_ID" --batch "$2" --runs "results/$3" --grids "$1/grids" "${@:4}"
