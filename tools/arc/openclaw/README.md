# OpenClaw paper reproduction on OHSU ARC

Use this executor to reproduce figures and experiments with PhysiCell. It runs a
native OpenClaw manager and researcher inside an OpenShell job. The manager picks
a result and keeps the researcher working toward it. The researcher can extend
the simulator, calibrate model inputs, and verify runs on the assigned GPU.

Both agents use the local Muse Glimmer server with separate 500K context windows.
The manager uses High reasoning and the researcher uses the maximum supported
effort. The controller delivers the completed research turn and verified
results to the manager before sending the next assignment. It checks run
receipts, guards benchmark credit, and backs up the repository at the allocation
deadline.

## How the executor fits together

| Directory | Owner and responsibility |
| --- | --- |
| `deploy/` | Slurm, pinned runtime assets, container image, sandbox policy, browser tunnel, and repository backup. |
| `controller/` | OpenClaw session transport, manager handoffs, experiment scheduling, and durable state. |
| `research/` | Study rules shared by the host and sandbox, source retrieval, experiment validation, CUDA runs, and evidence recovery. |
| `plugin/` | OpenClaw tool registration and the bridge to the controller’s current assignment. |
| `tests/` | Offline checks for duplicate runs, compaction, rollback, and build proof. |

Use `arc-openclaw` for all operator actions. `launch` sends the four runtime
directories and the job request to ARC. The GPU job starts llama.cpp and the
OpenShell gateway. OpenClaw owns both agent sessions. Their tool calls pass
through the plugin to the controller, which validates evidence and dispatches
CUDA batches in the sandbox. At the deadline, Slurm triggers a repository
backup to ARC storage.

OpenClaw records completed turns through its native `agent_end` hook. A
receipt identifies the run and session and contains the final public reply.
The controller uses those receipts to advance work and reconciles against
OpenClaw history when a receipt is missing. The smoke job requires a native
completion receipt.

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
  reproduction-v1/
    SHA256SUMS
    openshell
    openshell-gateway
    podman
    image.id
    physicell-image.tar.gz
```

The OpenShell bundle contains the pinned CUDA toolchain image with OpenClaw,
the FlatBuffers compiler and Python runtime, and CUDA debugging tools. See the
[image recipe](physicell-image.md) for the FlatBuffers layer. Set
`ARC_REPRODUCTION_SIF` to an absolute path to the Ubuntu 24.04 Apptainer image
if it is stored outside `runtime/ubuntu-24.04.sif` under the runtime root.
Existing deployments can still use the previously staged SIF.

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

Connect with the returned job ID. The browser script opens the researcher
chat through a local SSH tunnel. Select **Research manager** in the same
Control UI to follow decisions. Work continues on ARC when the browser closes.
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

The new allocation starts fresh chats and restores compatible measurements from
the verified Git evidence. The backup carries no transcript, model file,
compiler cache, or raw simulation snapshots.

## Check the executor

The offline suite covers duplicate GPU submissions, continuation during
compaction, candidate preservation during rollback, and stale build results.
Run it on a development host with Python 3.12, PyYAML, Node 24, Bash, Git, and Make.

```bash
tools/arc/openclaw/arc-openclaw check
```
