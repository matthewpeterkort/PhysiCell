#!/usr/bin/env bash
#SBATCH --job-name=mdck
#SBATCH --partition=gpu
#SBATCH --gpus=a40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:05:00

# Submit once per small batch from the staged repository root.
set -euo pipefail
source scripts/arc/environment.sh
binary=${PHYSICELL_EXECUTABLE:?set the verified absolute executable path}
cases=${1:?supply an immutable case directory}
target="$PWD/results/$SLURM_JOB_ID"
mkdir -p "$PWD/results"
mkdir "$target"
scratch=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/mdck.$SLURM_JOB_ID.XXXXXXXX")
cleanup_batch() {
    if [[ -n ${sampler:-} ]]; then
        kill "$sampler" 2>/dev/null || true
        wait "$sampler" 2>/dev/null || true
    fi
    rm -rf -- "$scratch"
}
trap cleanup_batch EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
export TMPDIR="$scratch" CUDA_CACHE_PATH="$scratch/cuda"
nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv > "$target/device.csv"
sha256sum "$binary" "$cases"/*.yaml > "$target/hashes.txt"
cp "$cases/manifest.json" "$target/"
sample_gpu_usage() {
    while true; do
        if [[ -s "$scratch/current" ]] && read -r pid case_name < "$scratch/current"; then
            nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits |
                awk -F, -v pid="$pid" -v name="$case_name" '$1 == pid && $2+0 > 0 {print name "," $2+0}'
        fi
        sleep 2
    done
}
echo "case,sampled_device_memory_mib" > "$target/memory.csv"
sample_gpu_usage >> "$target/memory.csv" &
sampler=$!
for model in "$cases"/*.yaml; do
    name=$(basename "$model" .yaml)
    echo "$name"
    "$binary" --gpus 1 --run-dir "$scratch/$name" "$model" --snapshots on --snapshot-format compact \
        > "$target/$name.log" 2>&1 &
    simulation=$!
    echo "$simulation $name" > "$scratch/current"
    wait "$simulation" || { tail -20 "$target/$name.log"; exit 1; }
    : > "$scratch/current"
    test -s "$scratch/$name/run.json"
    tar -C "$scratch" -cf "$target/$name.tar" "$name"
    rm -rf -- "$scratch/$name"
done
sha256sum "$target"/*.tar > "$target/archives.sha256"
