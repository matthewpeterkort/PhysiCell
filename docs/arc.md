# Run a model on OHSU ARC

Submit from a checkout on the ARC login node. Slurm runs the simulation on a compute node. You need access to the `gpu` or `a100` partition and storage for the run. A simulation uses one host.

## First job

Connect with your ARC username. If you already have a checkout, use its root directory and skip the clone.

```sh
ssh YOUR_USERNAME@arc.ohsu.edu
git clone --branch feature/legibility https://github.com/matthewpeterkort/PhysiCell.git
cd PhysiCell
git rev-parse HEAD
job=$(sbatch --parsable scripts/arc/run.sbatch config/settings.yaml --snapshots on)
job=${job%%;*}
echo "$job"
squeue --jobs="$job"
```

The [launcher](../scripts/arc/run.sbatch) requests one A40, eight CPU cores, 16 GiB of host memory and 15 minutes. It [loads CUDA and locates libyaml](../scripts/arc/environment.sh), builds for the allocated GPU in a temporary directory, and runs the model from the checkout root. Relative CSV and field paths resolve from there. Keep the checkout and inputs unchanged until the job finishes.

## Check the result

```sh
sacct -j "$job" --format=JobID,State,ExitCode,Elapsed,MaxRSS
tail -n 20 "slurm-$job.out"
cat "output/arc-$job/run.json"
ls "output/arc-$job"
```

Look for `COMPLETED`, exit code `0:0`, and a final time and cell count in `run.json`. With snapshots on, open `final.json` using the [Python reader](user-guide.md#read-saved-cells-and-fields). Copy the whole job directory to keep the binary files with their manifests. Slurm elapsed time includes the build. The simulation timer measures the loop and output. `MaxRSS` measures host memory.

## Choose resources and storage

Put Slurm options before the script and simulator options after it. The launcher sets `--gpus` from the allocation and `--run-dir` from the job ID. Leave those flags out.

```sh
# One A100
sbatch --partition=a100 --gpus=a100:1 scripts/arc/run.sbatch config/settings.yaml

# Two peer-connected A100s on one host
sbatch --partition=a100 --gpus=a100:2 scripts/arc/run.sbatch config/settings.yaml
```

Use a single A40 per simulation. A multi-GPU run requires peer access and native peer atomics. Request enough time and host RAM for your inputs and saves with `--time` and `--mem`. Set `--capacity` after the model path if you need extra room for growth. See [launch settings](user-guide.md#launch-settings) for defaults.

The default output root is `output` in your checkout. For larger jobs set `RUN_ROOT` to a writable project directory on shared storage with enough space. Slurm logs stay in the submission directory. The temporary build is removed when the script exits. The launcher builds only the requested variant, FP32 with 32-bit slots by default. Set `PRECISION=fp64` for the reference or `SLOT_BITS=64` for wide slots before submitting.

```sh
export RUN_ROOT=/path/to/your/project/physicell-runs
sbatch --time=02:00:00 --mem=32G scripts/arc/run.sbatch config/settings.yaml --snapshots off
```

For a complete workload, follow the [21-day glioblastoma example](../examples/glioblastoma/README.md#rerun-the-simulation). Run the input generator from the checkout root before submitting to Slurm. It writes the synthetic tumor and CAR T-cell CSVs that the example expects.

## Recover an interrupted run

Choose a unique checkpoint path on persistent storage for each independent run. The interval uses the model's time units. For the bundled example, submit the second command only after the first job has stopped and written the file.

```sh
mkdir -p "${RUN_ROOT:-output}"
checkpoint="${RUN_ROOT:-output}/demo.pc"
sbatch scripts/arc/run.sbatch config/settings.yaml --snapshots on \
    --checkpoint "$checkpoint" --checkpoint-interval 0.3
sbatch scripts/arc/run.sbatch config/settings.yaml --snapshots on --resume "$checkpoint"
```

Keep the same revision, inputs, build variant, storage layout and save settings. A resumed job gets its own output directory. See [checkpoint and restart](user-guide.md#checkpoint-and-restart) for compatibility details.

For development checks use the [ARC GPU test suite](../CONTRIBUTING.md#gpu-checks-on-arc) instead of the simulation launcher.
