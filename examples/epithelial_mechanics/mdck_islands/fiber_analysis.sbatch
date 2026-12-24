#!/usr/bin/env bash
#SBATCH --job-name=mdck-fields
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=12G
#SBATCH --time=00:10:00
# The completed GPU allocation is released before stress inference.
set -euo pipefail
study=${1:?staged analysis directory}
batch=${2:?staged case directory}
id=${3:?completed GPU job ID}
scratch=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/force.$SLURM_JOB_ID.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
export TMPDIR="$scratch" PYTHONPATH=python PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir "$scratch/inputs" "$scratch/$batch"
ln -s "$PWD/$batch" "$scratch/inputs/$batch"
ln -s "$PWD/$study/fiber-grids" "$scratch/fiber-grids"
ln -s "$PWD/results/$id/"* "$scratch/$batch/"
cmp "$batch/manifest.json" "$scratch/$batch/manifest.json"
sha256sum --check --quiet "$scratch/$batch/hashes.txt"
sha256sum --check --quiet "$scratch/$batch/archives.sha256"
for archive in "$scratch/$batch/"*.tar; do
    tar --extract --file="$archive" --directory="$scratch/$batch" --no-same-owner --no-same-permissions
done
test-env/bin/python "$study/fiber_measure.py" "$scratch" "$batch"
mkdir "fields-$SLURM_JOB_ID"
sha256sum "$study"/*.py "$study"/*.yaml "$study"/fiber-grids/*.npz > "fields-$SLURM_JOB_ID/source.sha256"
cp "$scratch/metrics/$batch/"*.npz "fields-$SLURM_JOB_ID/"
(cd "fields-$SLURM_JOB_ID" && sha256sum ./*.npz > metrics.sha256)
