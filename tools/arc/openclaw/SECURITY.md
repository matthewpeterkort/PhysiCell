# Security of the OpenClaw paper executor on ARC

The executor is designed for public papers and public PhysiCell code. OpenClaw
can edit that code, run build commands, and run CUDA simulations without
operator approval for each command. NVIDIA OpenShell limits where those
commands can write, what they can reach over the network, and which GPU they
can use. The deployment runs Muse inference on the allocated ARC node.

This document describes the deployment for ARC and OHSU security review.
Keep patient data, restricted research data, and personal credentials out of
study inputs, prompts, and the checkout. Any use with restricted data requires
a separate review of the data, software, and permitted destinations.

## Where enforcement runs

Slurm assigns compute resources to the job. A job-local OpenShell gateway
starts a workload sandbox through rootless Podman. The manager, researcher,
and their tools run inside that sandbox. Both OpenClaw roles share a workspace
and a policy. The manager's instructions guide the researcher, and OpenShell
enforces the boundary for both roles independently of those instructions.

| Control | What this deployment configures | What it leaves open |
| --- | --- | --- |
| Host files | Podman disables host bind mounts for the workload. The launcher uploads the selected checkout to `/sandbox/workspace`. The workload has no mount for the ARC home directory or the Podman control socket. | Both roles can read and change the uploaded checkout, including its Git state. |
| Files inside the sandbox | The policy requires Linux Landlock with `hard_requirement`. The listed system paths are read-only. The workload can write to its working directory, `/sandbox`, `/tmp`, and the named device nodes. | The agent can delete work, alter its tools or state under `/sandbox`, and fill writable storage. |
| Workload identity and GPU | The workload runs as UID and GID 1500 inside the container. The launcher selects the NVIDIA Container Device Interface entry for the GPU UUID assigned by Slurm and requests that device plus its required support nodes. | The sandbox shares the host kernel and uses the host NVIDIA driver. The agent can consume the GPU time and memory available to the job. |
| Public network access | OpenShell enforces inspected HTTPS rules for named executables and listed destinations. The public read rules permit `GET`, `HEAD`, and `OPTIONS`. The paper lookup tool uses curl. The Git HTTPS client can reach `github.com`. Node can use the exact `WEB_FETCH_HOSTS` for fetch. TinyFish keyless search permits Node to send `POST /mcp` to `agent.tinyfish.ai`. A deployment configured for SearXNG grants Node read access to `searxng.world` instead. | Search terms and paper requests leave ARC. Allowed programs can send data in URLs or request bodies. The TinyFish rule constrains the HTTP method and path. TinyFish controls which operations its keyless service accepts. |
| Optional TinyFetch | OpenShell binds its credential to Node requests matching `POST /` on `api.fetch.tinyfish.ai:443`. The TinyFish browser automation tools are denied. | TinyFetch receives the requested public URLs and retrieves them remotely. The binding controls the API endpoint and method. It does not filter the URLs in its request body. |
| Model access | The job runs Muse through Apptainer. The model server listens on compute-node loopback. The `arc-muse` provider allows Node to submit `POST /v1/chat/completions` and read `GET /v1/models`. OpenShell forwards the per-job bearer credential over verified HTTPS. | The agent can submit prompts to the model using its assigned inference access. Treat model inputs and outputs as study data. |
| Operator access | The OpenShell gateway listens on loopback, rejects unauthenticated users, and uses mutual TLS with job-local certificates. The OpenClaw Control UI listens on sandbox loopback and uses its own token authentication, browser pairing, and allowed origin. The attach script forwards it to workstation loopback through SSH and OpenShell. | Anyone with valid operator credentials can exercise the access those credentials grant. Keep certificate private keys, Control UI tokens, and pairing links private. |

The [policy generator](deploy/openshell-job-config.py) defines the filesystem
paths, executable and endpoint allowlists, model provider, and gateway
authentication. The [Slurm job](deploy/run-openshell-study.sbatch) supplies that
policy to `openshell sandbox create`. The
[browser attach script](deploy/openclaw-arc-browser.sh) configures the relay and
SSH tunnel. For enforcement details, see NVIDIA's
[security best practices](https://docs.nvidia.com/openshell/security/best-practices)
and [network rules](https://docs.nvidia.com/openshell/latest/how-it-works/policies/network-rules).

The launcher creates a separate certificate authority for each Muse server.
It deletes the signing key after issuing the server certificate. The OpenShell
supervisor trusts the public CA certificate through a read-only bundle in the
job's private mount namespace. ARC's system trust store stays unchanged.
The launcher checks the Muse health endpoint over HTTPS before starting a study.

## Public PDF downloads

The paper tool can query a job-local HTTPS endpoint with a DOI. The
[PDF downloader](deploy/paper-download.py) runs in a separate rootless Podman
container on the compute node. It receives no upstream credentials, GPU, or
workspace mount. The study policy grants curl access to the download route only.
The listener is published on compute-node loopback and requires a random
per-job bearer token on download requests. Only the readiness route is public
to processes on the node. The token grants public PDF lookup for that job and
is independent of the Muse and Control UI credentials.

The downloader selects candidate links from bibliographic metadata. At each
redirect it accepts only HTTPS on port 443, checks the resolved IPv4 addresses,
and pins the connection to a public address while retaining certificate and
hostname verification. It checks the PDF signature and limits response size,
redirects, and download time. The study tool records the final URL and digest,
then parses the document inside OpenShell. The service does not offer a
general URL fetch route or authenticate to restricted sources.
See [OWASP's guidance on server-side requests](https://cheatsheetseries.owasp.org/cheatsheets/Server_Side_Request_Forgery_Prevention_Cheat_Sheet.html).

The operator can supply one local PDF to a single-paper launch with
`--pdf`. ARC stages the file in the private job submission directory until
startup. The launcher verifies size and digest on ARC and again inside
OpenShell. Parsing and title validation run inside the sandbox before OpenClaw
starts. The parsed source stays outside the study checkout and Git backup.
The import does not supply library credentials to the agents.

## What an injected instruction can do

A paper, webpage, or repository file can contain instructions that the agent
mistakes for a request from its operator. OpenShell applies the same filesystem
and network checks whether the action came from an operator prompt or from
retrieved text. For example, the public GitHub rule lacks the HTTP methods needed
to push a branch or create a pull request. The workload also lacks any deployed
GitHub write credential. A command can still edit the local branch, insert
misleading results into an evidence record, or put data in an allowed search
query.

The [study guide](study-tools/study-guide.md) governs research decisions and
cleanup. The [public research skill](study-tools/public-research-skill.md)
instructs agents to treat retrieved text as untrusted and keep private material
out of queries. These instructions rely on model behavior. Review agent-authored
code and results before publishing them or running the code outside the sandbox.

## What crosses the sandbox boundary

- The host launcher prepares the workload image, fetches the selected public
  checkout and pinned build dependencies, and uploads the study inputs. These
  setup operations run with the ARC operator's permissions. Use reviewed
  launcher code, image assets, and Git revisions. Host dependency staging rejects
  symlinked build directories and checkout-supplied dependency destinations.
- An optional compiler cache moves between private ARC storage and the sandbox.
  Limit access to that cache to the operator and keep any cache from a study
  under review out of trusted builds.
- Before the allocation ends, the host writes a Git bundle and tracked patches
  to a private directory in ARC home storage. Git history and evidence refs can
  contain sensitive material if the agent added it. Treat the backup as study
  data and review it before sharing or restoring it. See the
  [backup script](deploy/pack-repo-backup.sh).

## What reviewers can verify

The launcher writes the submitted policy to
`/tmp/arc-openshell-$USER-$SLURM_JOB_ID/policy.json` on the compute node. The
job's `gateway.toml` records the gateway and driver settings. From the job's
configured OpenShell CLI, use `openshell policy get` for the sandbox named
`repro-$SLURM_JOB_ID`. Inspect the effective policy as well as the submitted
file because the model provider contributes its own network rule.
See [NVIDIA's policy inspection guide](https://docs.nvidia.com/openshell/v0.1.11/how-it-works/policies/manage-policies).

Startup verifies that the sandbox sees the assigned A40, can run a CUDA
kernel, and can reach Crossref or use the configured public search.
Those checks cover expected access. To verify denials, use a disposable study
with a benign endpoint you control. Check an unlisted destination, a disallowed
method on an allowlisted test endpoint, and a write to a read-only sandbox path.
Record the denial and the policy revision. A failed request by itself could
also come from DNS, TLS, or the remote service. Keep credentials and private
queries out of review evidence.
