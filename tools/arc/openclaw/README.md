# OpenClaw paper reproduction on OHSU ARC

Use this executor to reproduce figures and experiments with PhysiCell. It runs a
native OpenClaw manager and researcher inside an OpenShell job. The manager picks
a result and keeps the researcher working toward it. The researcher can extend
the simulator, calibrate model inputs, and verify runs on the assigned GPU.

Both agents use the local Muse Glimmer server with separate 500K contexts.
The manager uses High reasoning and owns an OpenClaw Goal. It delegates to a
visible researcher in OpenClaw, and OpenClaw returns the result to the manager.
The researcher uses maximum supported effort and runs verified CUDA batches
through exec.

## Deployment flow

| Step | Code | What it owns |
| --- | --- | --- |
| `prepare` | [prepare-runtime.sbatch](deploy/prepare-runtime.sbatch), [Containerfile.physicell](deploy/Containerfile.physicell) | Stage the pinned OpenShell binaries and model files, then build the CUDA workload image. |
| `launch` | [launch-arc-reproduction.sh](deploy/launch-arc-reproduction.sh) | Validate the paper request and submit a Slurm job or job array. |
| Start the job | [reproduction.sbatch](deploy/reproduction.sbatch), [configure-reproduction.py](deploy/configure-reproduction.py) | Start job-local Podman, the OpenShell gateway, and Muse. Create the sandbox, upload PhysiCell, verify the A40, and start the OpenClaw goal. Read `run_study` at the top of the batch script for the launch order. |
| `attach` or `status` | [openclaw-arc-browser.sh](deploy/openclaw-arc-browser.sh) | Reach the existing job through SSH and OpenShell. |
| Save at the deadline | [pack-repo-backup.sh](deploy/pack-repo-backup.sh) | Copy the Git bundle and tracked patches from the sandbox to ARC storage. |

The gateway configuration and sandbox policy are generated on the compute node
as `gateway.toml` and `policy.json` in `/tmp/arc-openshell-$USER-$SLURM_JOB_ID`.
Slurm runs the job, Podman runs the workload container, and OpenShell enforces
the policy and supplies the allocated GPU. OpenClaw runs inside the sandbox,
uses `/sandbox/workspace` for the checkout, and talks to Muse on the same node.

Inside the sandbox, the [study guide](research/study-guide.md) tells the agents
when to call the [experiment runner](research/research-batch.py) and
[paper lookup](research/paper_sources.py). The runner calls the
[CUDA build and simulation verifier](research/run-verified-cuda.py) and writes
receipts through the [Git evidence ledger](research/decision_evidence.py).
OpenClaw schedules a [recovery check](research/resume-goal.py) every five
minutes to resume an active goal that has gone idle.

## Prerequisites

Use an ARC account with access to the GPU partition and one NVIDIA A40. The
launcher defaults to eight CPUs, 64 GiB of RAM, and two days. It assumes the
existing `compbioellrott` Slurm account unless `SBATCH_ACCOUNT` is set on ARC.

Prepare the runtime once from an ARC checkout of this branch. The CPU job
downloads the pinned OpenShell and Podman releases, stages Muse and llama.cpp,
and builds the PhysiCell sandbox image.

```bash
tools/arc/openclaw/arc-openclaw prepare
```

Wait for the preparation job to finish before launching a study. ARC must
provide rootless user namespaces, Podman host helpers, Apptainer, and the
NVIDIA Container Toolkit on GPU nodes. The preparation job needs access to
GitHub, Hugging Face, public package registries, and Docker Hub. The study job pulls the pinned
OpenShell supervisor and sandbox images from GHCR.

The default root is
`/home/groups/EllrottLab/$USER/arc-muse-openclaw` using the ARC username.
Set `ARC_REPRODUCTION_MUSE_ROOT` to use another absolute path on ARC.
The directory contains the following files.

```text
models/
  Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
  dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
runtime/
  ubuntu-24.04.sif
  compat/libgomp.so.1
  llama-b13527-bin-ubuntu-cuda-13.5-x64/
  cudart-llama-b13527-bin-ubuntu-cuda-13.5-x64/
  reproduction-v2/
    SHA256SUMS
    openshell
    openshell-gateway
    podman
    image.id
    physicell-image.tar.gz
```

The OpenShell bundle contains the pinned CUDA toolchain image with OpenClaw,
the FlatBuffers compiler and Python runtime, GNU Make 4.4.1, and CUDA debugging tools. See the
[image recipe](physicell-image.md) for the FlatBuffers layer. Set
`ARC_REPRODUCTION_SIF` to an absolute path to the Ubuntu 24.04 Apptainer image
if it is stored outside `runtime/ubuntu-24.04.sif` under the runtime root.
Run `arc-openclaw prepare` to build the new image from a checkout of this branch.
The preparation job reuses the existing model weights and SIF.

## Launch a study

Run the following commands from the PhysiCell checkout root. Set
`ARC_SSH_TARGET` if your local and ARC usernames differ. The final argument
selects the engine version and defaults to `refs/heads/main`.

```bash
export ARC_SSH_TARGET=YOUR_USERNAME@arc.ohsu.edu
tools/arc/openclaw/arc-openclaw launch --dry-run \
  paper-slug 'Paper title' '10.xxxx/your-doi' refs/heads/main
```

Remove `--dry-run` to submit the job. Add `--smoke` for a short startup check
that builds the selected revision and runs the CUDA example before checking
a Muse reply. For multiple papers use `--manifest PAPERS.json --parallel N`,
with each entry carrying `project`, `title`, `source` and optionally `ref`.

Connect with the returned job ID. The browser script opens the manager
chat through a local SSH tunnel. Select **Researcher** in the same Control UI
to follow implementation and experiments. Work continues on ARC when the browser closes.
OpenClaw manages automatic compaction. Use `/compact` in the current chat to
compact on demand.

```bash
tools/arc/openclaw/arc-openclaw attach --job JOB_ID
tools/arc/openclaw/arc-openclaw status --job JOB_ID
```

The checkout, session history, build cache, and raw results are node-local.
OpenShell exposes the allocated GPU directly and allows read-only public
literature retrieval. Publisher restrictions can still prevent access to
primary evidence. The [study guide](research/study-guide.md) explains what qualifies
as a reproduction.

## Resume from a saved repository

Before the Slurm deadline the job saves the Git bundle, tracked patches, and
recorded evidence to
`~/.local/share/arc-reproduction/backups/PROJECT-JOB.tar.gz` on ARC. To resume,
pass the previous job ID, the same project and paper, and the exact commit from
the archive's `HEAD` entry.

```bash
tools/arc/openclaw/arc-openclaw launch --resume JOB_ID --days 2 \
  paper-slug 'Paper title' '10.xxxx/your-doi' SAVED_COMMIT
```

The new allocation starts fresh chats and restores the Git evidence.
The manager checks which archived measurements apply to the current checkout.
The backup carries no transcript, model file, compiler cache, or raw snapshots.

## Check the executor

The offline suite covers duplicate GPU submissions, numerical scoring,
candidate preservation, and stale build results.
Run it on a development host with Python 3.12, PyYAML, Bash, Git, and Make.

```bash
tools/arc/openclaw/arc-openclaw check
```
