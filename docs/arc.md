# Run a model on OHSU ARC

Submit from a checkout on the ARC login node. Slurm runs the simulation on a compute node. You need access to the `gpu` or `a100` partition and storage for the run. A simulation uses one host.

## Reproduce a paper with OpenClaw

The [OpenClaw paper reproduction executor](../tools/arc/openclaw/README.md) runs
a manager and researcher in OpenShell on a single A40. Use it to translate
paper measurements into simulator features, calibrated models, and verified
runs.

## First job

Connect with your ARC username. If you already have a checkout, use its root directory and skip the clone.

```sh
ssh YOUR_USERNAME@arc.ohsu.edu
git clone https://github.com/matthewpeterkort/PhysiCell.git
cd PhysiCell
git rev-parse HEAD
make build/kokkos-src/CMakeLists.txt
```

Fetch the pinned Kokkos source on the login node so the compute job can build offline. To reuse an existing CUDA installation of Kokkos, export its absolute path as `KOKKOS_PREFIX` before submitting.

For a specific experiment, check out the same revision you used to prepare the inputs. Compare the output of `git rev-parse HEAD` on both machines. To test an open pull request, use `git switch --track origin/BRANCH` with its branch name in a fresh clone.

```sh
job=$(sbatch --parsable tools/arc/run.sbatch examples/cell_collision/model.yaml --snapshots on)
job=${job%%;*}
echo "$job"
squeue --jobs="$job"
```

The [launcher](../tools/arc/run.sbatch) requests one A40, eight CPU cores, 16 GiB of host memory and 15 minutes. It [loads CUDA and locates libyaml](../tools/arc/environment.sh), builds for the allocated GPU in a temporary directory, and runs the model from the checkout root. Relative CSV and field paths resolve from there. Keep the checkout and inputs unchanged until the job finishes.

## Build once and reuse the executable

The [CPU build job](../tools/arc/build_cuda.sbatch) compiles for the A40. It keeps object files in a separate directory for each GPU architecture, precision, and slot width. Submit the build from the checkout root, then let Slurm start the GPU job after it succeeds.

```sh
build_job=$(sbatch --parsable tools/arc/build_cuda.sbatch)
export PHYSICELL_EXECUTABLE="$PWD/build/arc-cuda/sm_86/fp32-32/project_gpu"
sbatch --dependency="afterok:${build_job%%;*}" --kill-on-invalid-dep=yes \
    --cpus-per-task=2 --mem=8G --time=00:03:00 tools/arc/run.sbatch \
    examples/metabolism/model.yaml --snapshots on
```

For another run with the same engine, submit just the GPU job with the same executable. After a source edit, resubmit the CPU build with the same compiler flags to reuse the object files. To target an A100, set `ARC_CUDA_ARCH=sm_80` for the build and use the executable in the corresponding `sm_80` directory with an A100 allocation. The executable path also includes the build's `PRECISION` and `SLOT_BITS`. If setting `KOKKOS_PREFIX` to reuse an installation, load the same CUDA toolkit that built that installation before submitting.

## Fast development builds

With CUDA 13 and Python development headers available, use the same installed
Kokkos library to rebuild the FP32 CLI and Python extension for the A40. Run
the command on a CPU allocation.

```sh
make -j"${SLURM_CPUS_PER_TASK:-12}" cuda-dev KOKKOS_PREFIX=/path/to/kokkos/install
```

The CLI and extension share position-independent engine objects in
`build/fp32/cuda-dev-sm86/`. Use `CUDA_DEV_ARCH=80` with an A100 Kokkos
installation. Development builds use reduced compiler optimization.
To benchmark simulation performance, use the release build described above.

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
sbatch --partition=a100 --gpus=a100:1 tools/arc/run.sbatch examples/tumor_immune/model.yaml

# Two peer-connected A100s on one host
sbatch --partition=a100 --gpus=a100:2 tools/arc/run.sbatch examples/tumor_immune/model.yaml
```

Use a single A40 per simulation. A multi-GPU run requires peer access and native peer atomics. Request enough time and host RAM for your inputs and saves with `--time` and `--mem`. Set `--capacity` after the model path if you need extra room for growth. See [launch settings](user-guide.md#launch-settings) for defaults.

The default output root is `output` in your checkout. For larger jobs set `RUN_ROOT` to a writable project directory on shared storage with enough space. Slurm logs stay in the submission directory. The temporary build is removed when the script exits. The launcher builds only the requested variant, FP32 with 32-bit slots by default. Set `PRECISION=fp64` for the reference or `SLOT_BITS=64` for wide slots before submitting.

```sh
export RUN_ROOT=/path/to/your/project/physicell-runs
sbatch --time=02:00:00 --mem=32G tools/arc/run.sbatch examples/tumor_immune/model.yaml --snapshots off
```

## Run the 21-day glioblastoma example

The [synthetic benchmark](../examples/glioblastoma/README.md#rerun-the-simulation) runs directly from the compact [model.yaml](../examples/glioblastoma/model.yaml). It declares lattices for the initial tissue and scheduled dose and uses built-in attacks and rules. The [archived measurements](glioblastoma-validation.md) used a retired compiled model.

Only the [PBT025 reconstruction](../examples/glioblastoma/README.md#reconstruct-the-mixed-tissue) requires input preparation. If you generated it elsewhere, copy the model and its input directory to the same relative paths on ARC.

Submit the synthetic run on one A40.

```sh
job=$(sbatch --parsable --time=00:20:00 tools/arc/run.sbatch \
    examples/glioblastoma/model.yaml --capacity 100000 --snapshots on)
job=${job%%;*}
echo "${RUN_ROOT:-output}/arc-$job"
```

For the reconstructed simultaneous run with seed 17, replace `examples/glioblastoma/model.yaml` with `output/glioblastoma/pbt025/simultaneous-17/model.yaml`. Add `--snapshot-format legacy` for the [day-21 counter](../examples/glioblastoma/README.md#count-marker-positive-cells).

Open the saved frames with the [Python reader](user-guide.md#read-saved-cells-and-fields). The launcher writes to `$RUN_ROOT/arc-$job` or `output/arc-$job` by default.

## Recover an interrupted run

Choose a unique checkpoint path on persistent storage for each independent run. The interval uses the model's time units. For the bundled example, submit the second command only after the first job has stopped and written the file.

```sh
mkdir -p "${RUN_ROOT:-output}"
checkpoint="${RUN_ROOT:-output}/demo.pc"
sbatch tools/arc/run.sbatch examples/tumor_immune/model.yaml --snapshots on \
    --checkpoint "$checkpoint" --checkpoint-interval 0.3
sbatch tools/arc/run.sbatch examples/tumor_immune/model.yaml --snapshots on --resume "$checkpoint"
```

Keep the same revision, inputs, build variant, storage layout and save settings. A resumed job gets its own output directory. See [checkpoint and restart](user-guide.md#checkpoint-and-restart) for compatibility details.

For development checks use the [ARC GPU test suite](CONTRIBUTING.md#gpu-checks-on-arc) instead of the simulation launcher.
