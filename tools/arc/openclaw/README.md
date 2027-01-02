# OpenClaw paper reproduction on OHSU ARC

Use this executor to reproduce figures and experiments with PhysiCell. It runs a
native OpenClaw manager and researcher inside an OpenShell job. The manager picks
a result and keeps the researcher working toward it. The researcher can extend
the simulator, calibrate model inputs, and verify runs on the assigned GPU.

OpenClaw registers two agents. **Research manager** owns the paper goal
and delegates to **Researcher**. The manager reviews each result and sends
the next assignment to the same researcher session. Both agents
share the PhysiCell checkout and use separate contexts on the local Muse
Glimmer server. The default is 500K tokens per session.
The default reasoning levels are `high` for the manager and `xhigh` for the
researcher. The researcher runs verified CUDA batches through exec.

[Security on ARC](SECURITY.md) covers the OpenShell policy, operator access,
and the risks that remain inside the sandbox.

## Deployment flow

| Step | Code | What it owns |
| --- | --- | --- |
| `prepare` | [prepare-runtime.sbatch](deploy/prepare-runtime.sbatch), [Containerfile.physicell](deploy/Containerfile.physicell) | Stage the pinned OpenShell binaries and model files, then build the CUDA workload image. |
| `launch` | [launch-arc-reproduction.sh](deploy/launch-arc-reproduction.sh) | Validate the paper request and submit a Slurm job or job array. |
| Configure OpenShell | [openshell-job-config.py](deploy/openshell-job-config.py) | Write the Podman-backed gateway TOML, sandbox policy, model provider, and CDI entry for the allocated A40. |
| Run the job | [run-openshell-study.sbatch](deploy/run-openshell-study.sbatch) | Start Podman and OpenShell, launch Muse, create the sandbox, and start the OpenClaw goal. The `run_study` function shows the launch order. |
| `attach` or `status` | [openclaw-arc-browser.sh](deploy/openclaw-arc-browser.sh) | Reach the existing job through SSH and OpenShell. |
| Save at the deadline | [pack-repo-backup.sh](deploy/pack-repo-backup.sh) | Copy the Git bundle and tracked patches from the sandbox to ARC storage. |

The gateway configuration and sandbox policy are generated on the compute node
as `gateway.toml` and `policy.json` in `/tmp/arc-openshell-$USER-$SLURM_JOB_ID`.
In the batch script, `configure_openshell_host` generates those files and sets up
TLS, `start_openshell_gateway` starts the job-local services, and
`create_openshell_sandbox` passes the policy and GPU to `openshell sandbox create`.
Slurm runs the job, Podman runs the workload container, and OpenShell enforces
the policy and supplies the allocated GPU. OpenClaw runs inside the sandbox,
uses `/sandbox/workspace` for the checkout, and talks to Muse on the same node.

The source directory `study-tools/` is deployed as `/sandbox/.openclaw/research`
to preserve evidence and receipt paths. The [study guide](study-tools/study-guide.md)
tells the manager how to use [paper reference goals](study-tools/paper-reference-goals-template.md)
and maintain the checkpoint in `research/paper-reference-goals-status.md`.
The [study tool reference](study-tools/study-tool-reference.md) lists the batch
and evidence review inputs. The [experiment runner](study-tools/research-batch.py) calls the
[CUDA build and simulation verifier](study-tools/verified_cuda.py) and writes
receipts through the [Git evidence ledger](study-tools/decision_evidence.py).
OpenClaw schedules separate [goal recovery and disk reserve checks](study-tools/resume-goal.py)
every five minutes. Recovery points the same manager session to its checkpoint
after checking for running work and queued input. It dispatches once per
evidence snapshot. When the manager records that no independent comparison is
runnable, recovery waits for the specific evidence named in the checkpoint.
OpenClaw's manager tool policy
disables the model's goal mutation tools. Use the operator controls to pause or
complete the goal. Completed goals and the backup window also stop recovery.
OpenClaw uses TinyFish's keyless tier for public keyword searches. It shares
a rate limit with other keyless users. Set `openclaw.search_provider: searxng`
to use `searxng.world` instead. Use `openclaw.fetch_provider: tinyfish` to add
TinyFetch as a fallback for OpenClaw's page reader. Search and fetch are
configured independently. For DOI-based PDF downloads, the paper tool asks the job's
[PDF downloader](deploy/paper-download.py) for a DOI. The downloader discovers
public PDF links in OpenAlex and Crossref and returns the bytes and provenance.
PDF parsing and OCR stay inside OpenShell. The
[figure tool](study-tools/paper_figure.py) renders and crops source pages, reports
OCR text with pixel positions, and measures candidate plotted marks on calibrated
axes. The [research skill](study-tools/public-research-skill.md#inspect-a-plot-in-the-source-pdf)
shows how to verify the axes and trace labels before scoring a result.

## Prerequisites

Use an ARC account with access to the GPU partition and one NVIDIA A40.
The launcher uses Python 3 with PyYAML. Install it with
`python3 -m pip install PyYAML` in the environment used to submit jobs.

## Set up your profile

Copy [study-config.example.yaml](study-config.example.yaml) from the checkout
root. The example uses a fictional user and lab. Replace the Slurm account
and both storage paths with your own. Use absolute paths on ARC.

```bash
mkdir -p ~/.config/physicell
profile="$HOME/.config/physicell/.env.arc-study.yaml"
cp -n tools/arc/openclaw/study-config.example.yaml "$profile"
chmod 600 "$profile"
"${EDITOR:-vi}" "$profile"
```

This is YAML. Pass it with `--config` each time. The launcher merges it with
[study-config.yaml](study-config.yaml) and rejects unknown fields. Remove
settings you want to inherit. Use `account: null` for your default account.
Keep private settings outside Git and leave credentials out of the file.
If you launch from a laptop, keep the same profile on both machines.
The only workstation setting most users need is the shell variable
`ARC_SSH_TARGET=YOUR_USERNAME@arc.ohsu.edu`.

For TinyFetch, create a [TinyFish API key](https://agent.tinyfish.ai/api-keys)
on the Hobby plan and enable it in your study YAML.

```yaml
openclaw:
  fetch_provider: tinyfish
```

On ARC, save the key in `~/.config/physicell/tinyfish-api-key` as a single
line in a file you own with mode `600`. OpenShell presents a credential
placeholder inside the sandbox and injects the actual key only into requests to
the TinyFetch endpoint. TinyFetch has a daily Hobby allowance.

Set `physicell.repository` to a public GitHub fork with a `main` branch, or
leave it unset for upstream. A paper's explicit Git ref overrides `physicell.ref`.
The study partition and QoS apply to GPU launches. Preparation uses the CPU
partition and accepts extra `sbatch` options.

`muse.output_tokens` caps one model response. The default is 81,920 tokens.
Keep the cap below `muse.context_tokens_per_slot` so OpenClaw has room for
instructions, history, and tool results.

## Prepare the runtime

Prepare the runtime once from an ARC checkout of this branch. The CPU job
downloads the pinned OpenShell release, stages an ARC-compatible Podman binary, Muse, and llama.cpp,
and builds the PhysiCell sandbox image.
For TinyFish, it also caches the checksum-pinned ClawHub package. Preparation
can add this package to an existing runtime bundle without rebuilding the image.

```bash
tools/arc/openclaw/arc-openclaw prepare --config ~/.config/physicell/.env.arc-study.yaml
```

Wait for the preparation job to finish before launching a study. ARC must
provide rootless user namespaces with subordinate UID/GID mappings, Podman host helpers, Apptainer, and the
NVIDIA Container Toolkit on GPU nodes. The preparation job needs access to
GitHub, Hugging Face, public package registries, and Docker Hub. TinyFish
preparation also needs ClawHub access.
On ARC, use a Podman build with `libsubid` support. The preparation job copies
`/usr/bin/podman` unless you set `storage.podman_path` or `ARC_REPRODUCTION_PODMAN`.

The default root is `~/.local/share/arc-reproduction/muse-runtime` on ARC.
Set `storage.runtime_root` to an absolute path with room for the model and
container image. `ARC_REPRODUCTION_MUSE_ROOT` takes precedence when set.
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
  reproduction-v6/
    SHA256SUMS
    openshell
    openshelld
    openshell-sandbox
    openshell-libs/
    patchelf
    podman
    image.id
    physicell-image.tar.gz
```

The bundle extracts OpenShell 0.1.15's Podman-enabled daemon and sandbox
executable into user storage and uses libraries from the Ubuntu runtime image.
It also contains the pinned CUDA toolchain image with OpenClaw, the FlatBuffers
compiler and Python runtime, GNU Make 4.4.1, and CUDA debugging tools. See the
[image recipe](physicell-image.md) for the FlatBuffers layer. Set
`ARC_REPRODUCTION_SIF` to an absolute path to the Ubuntu 24.04 Apptainer image
if it is stored outside `runtime/ubuntu-24.04.sif` under the runtime root.
Run `arc-openclaw prepare` to build the new image from a checkout of this branch.
The preparation job reuses the existing model weights and SIF.

## Startup and caching

Slurm records the elapsed time of each startup stage. Model loading overlaps
image setup and checkout restoration. On a cold node, Podman verifies and
unpacks the CUDA archive once per user and image ID. Later jobs on that node
use the same read-only image with private writable layers. The cache uses
about 32 GiB per image under `/tmp/arc-openshell-images-$UID` until the node
clears it. Set
`storage.reuse_node_image: false` for a job-local image or set `slurm.node` to
a specific A40 node for repeated launches. Leaving the node unset gives the
scheduler more flexibility.

Preparation caches the pinned PDF and OCR tools under the runtime root.
Set `storage.compiler_cache_dir` to a private directory on ARC to reuse PhysiCell
and Kokkos compiler results across nodes. A successful baseline build and the deadline backup
publish a cache file for that project and image. Each allocation restores
it into local storage. The cache contains ccache results and manifests only.
The sandbox receives the archive through OpenShell and has no host directory
mount. With the default `null`, the cache lasts for one allocation.

## Launch a study

Run the following commands from the PhysiCell checkout root. Set
`ARC_SSH_TARGET` if your local and ARC usernames differ. Replace the example
paper with your own. Append a Git ref or commit to override `physicell.ref`.

```bash
export ARC_SSH_TARGET=YOUR_USERNAME@arc.ohsu.edu
tools/arc/openclaw/arc-openclaw launch --config ~/.config/physicell/.env.arc-study.yaml --dry-run \
  paper-slug 'Paper title' '10.1234/your-doi'
```

Remove `--dry-run` to submit the job. Add `--smoke` for a short startup check
that builds the selected revision and runs the CUDA example before checking
a Muse reply. For multiple papers use `--manifest PAPERS.json --parallel N`,
with each entry carrying `project`, `title`, `source` and optionally `ref`.

Connect from macOS or Linux with the returned job ID. Omit `--job` when
you have one running study. The browser script opens the manager
chat through a local SSH tunnel. Expand the paper title and select its
**Researcher** child to follow implementation and experiments. The separate
top-level Researcher entry opens that agent's default chat. The paper chat
shows assignments and reviews. Keep the tunnel terminal open while
using the browser. Ctrl+C closes that tunnel and leaves the study running.
Reconnect with the same `attach` command to get a fresh pairing link.
OpenClaw manages automatic compaction. Use `/compact` in the current chat to
compact on demand.

```bash
tools/arc/openclaw/arc-openclaw attach --job JOB_ID
tools/arc/openclaw/arc-openclaw status --job JOB_ID
```

The checkout, session history, and raw results are node-local.
OpenShell exposes the allocated GPU directly and allows read-only public
literature retrieval. Publisher restrictions can still prevent access to
primary evidence. The [study guide](study-tools/study-guide.md) explains what qualifies
as a reproduction.

## Resume from a saved repository

Before the Slurm deadline the job saves the Git bundle, tracked patches, and
recorded evidence to
`~/.local/share/arc-reproduction/backups/PROJECT-JOB.tar.gz` on ARC. Backup staging
uses the same private home directory so it can run even if the node-local disk is full. To resume,
pass the previous job ID, the same project and paper, and the exact commit from
the archive's `HEAD` entry.

```bash
tools/arc/openclaw/arc-openclaw launch --config ~/.config/physicell/.env.arc-study.yaml --resume JOB_ID --days 2 \
  paper-slug 'Paper title' '10.1234/your-doi' SAVED_COMMIT
```

The new allocation starts fresh chats and restores the Git evidence.
The manager checks which archived measurements apply to the current checkout.
The backup carries no transcript, model file, compiler cache, or raw snapshots.
## Temporal pilot

`arc-openclaw launch --temporal PROJECT TITLE DOI_OR_URL GIT_REF` selects the
Temporal-managed research path for one ARC study. Use a distinct study ID for a
new investigation. Reuse the same study ID with `--resume JOB_ID` when
attaching a replacement allocation to its saved workspace.
Set `--study-hours` when the total study budget must extend past one
allocation. Otherwise the budget is the requested allocation duration.

The pilot expects a reachable Temporal namespace and a separate PostgreSQL
study database. On ARC, install
`tools/arc/openclaw/temporal/requirements.txt` into
`~/.local/share/arc-reproduction/temporal-venv`. Set
`~/.config/physicell/temporal-address` to the Temporal endpoint and
`~/.config/physicell/paper-study-dsn` to the PostgreSQL connection string.
Both files must be owned by the ARC user and have mode 0600. The database
role needs permission to create the pilot's tables and index. The worker
uses TLS for Temporal unless `TEMPORAL_TLS=0` is explicitly set for a
private development endpoint. Use an allocation for compute workers.

Use these commands on ARC from this checkout:

```bash
tools/arc/openclaw/arc-openclaw temporal status PROJECT
tools/arc/openclaw/arc-openclaw temporal answer PROJECT QUESTION_ID 'Requested information'
tools/arc/openclaw/arc-openclaw temporal stop PROJECT
```

The ARC launcher provisions the one-A40 pilot. The worker also accepts an
operator-configured JSON profile with a list of `research` endpoints, optional
`manager`, and one endpoint each for `simulation` and `analysis`. Each
endpoint has a `command_file`, whose JSON array is the corresponding
OpenShell exec command prefix, and may set `model` for a provisioned OpenClaw
Muse provider. Keep those files on the allocation host. With a dedicated
simulation GPU, each additional entry should route to its own Muse instance
and research workspace.

The pilot retrieves a primary source through the existing OpenShell adapter,
runs bounded OpenClaw turns, admits pinned single-replica trials, and returns
verified batch receipts for analysis and the next decision. Pending operator
questions are visible in Temporal status. The existing CUDA batch code
remains the adapter for the first comparison. Its receipts are provisional.
Full-paper single-invocation acceptance and automatic multi-A40 deployment
remain release gates for the migration.
