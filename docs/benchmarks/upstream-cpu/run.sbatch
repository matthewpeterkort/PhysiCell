#!/bin/bash -l
#SBATCH --partition=interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=600G
#SBATCH --time=01:15:00
#SBATCH --job-name=upstream-physicell-90m
#SBATCH --output=slurm-%j.out
set -euo pipefail

bundle="$PWD"
results="$bundle/results"
mkdir -p "$results" "$bundle/source"
cp "$bundle/preflight.xml" "$bundle/run.xml" "$results/"
tar -xzf "$bundle/upstream.tar.gz" -C "$bundle/source"
cd "$bundle/source"
{
    printf 'engine MathCancer/PhysiCell 1.14.2 dbd3499250141b27600e91e501c54c46f68f2763\n'
    printf 'job %s partition %s threads %s\n' "$SLURM_JOB_ID" "$SLURM_JOB_PARTITION" "$SLURM_CPUS_PER_TASK"
    lscpu
    g++ --version
    uname -srm
} > "$results/environment.txt"
make template > "$results/build.log" 2>&1
python3 "$bundle/prepare.py" "$PWD" "$bundle"
make -j8 >> "$results/build.log" 2>&1
sha256sum project "$bundle/upstream.tar.gz" "$bundle/scale_a100_90m.xml" "$results/preflight.xml" "$results/run.xml" |
    awk '{sub(/^.*\//, "", $2); print}' > "$results/sha256.txt"
export OMP_PLACES=cores OMP_PROC_BIND=spread
for mode in preflight run; do
    echo "Starting $mode at $(date -u +%FT%TZ)"
    /usr/bin/time -v -o "$results/$mode.time" ./project "$results/$mode.xml" > "$results/$mode.log" 2>&1
    grep -E '^(Workload |Setup wall time|Diffusion steps|Simulated |Simulation wall time)' "$results/$mode.log"
    if [[ "$mode" == preflight ]]; then
        rss_kib=$(awk '/Maximum resident set size/ {print $NF}' "$results/preflight.time")
        if (( rss_kib * 100 > 550 * 1024 * 1024 )); then
            echo "Preflight RSS extrapolation exceeds 550 GiB. Increase the allocation before retrying."
            exit 4
        fi
    fi
done
