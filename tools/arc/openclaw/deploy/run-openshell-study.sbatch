#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a40:1
#SBATCH --signal=B:USR1@600
set -Eeuo pipefail
umask 077

timed_startup() {
  local started=$SECONDS
  printf '%s\n' "$1" > "$job_dir/startup.stage"
  printf 'Starting %s\n' "$1" >&3
  "$@"
  printf '%s took %ss\n' "$1" "$((SECONDS - started))" >&3
}

run_study() {
  trap stop_job_services EXIT
  timed_startup configure_openshell_host
  trap 'exit 143' TERM
  trap 'exit 130' INT
  if [[ "$mode" == research ]]; then
    trap save_checkout_at_deadline USR1
  else
    trap '' USR1
  fi

  start_muse_server
  timed_startup prepare_workload_image
  timed_startup start_openshell_gateway
  timed_startup start_paper_download
  timed_startup stage_physicell_inputs
  timed_startup create_openshell_sandbox
  timed_startup verify_openshell_sandbox
  timed_startup restore_compiler_cache
  if [[ "$temporal" == true ]]; then
    local worker_exit=0
    timed_startup start_temporal_study
    wait "$temporal_pid" || worker_exit=$?
    save_checkout_at_deadline "$worker_exit"
    return
  fi
  timed_startup verify_physicell_build
  timed_startup start_openclaw_study

  while kill -0 "$openshell_host_services_pid" && kill -0 "$model_pid"; do
    sleep 10
  done
  echo 'OpenShell host services or the Muse server stopped. See the job-local logs.' >&2
  exit 1
}

# Podman and the OpenShell gateway share the private mounts for this allocation.
if [[ $1 == --openshell-host-services ]]; then
  job_dir=$2
  batch_pid=$3
  shift 3
  [[ "$batch_pid" =~ ^[1-9][0-9]+$ ]]
  awk '$1 <= 1500 && $1 + $3 > 1500 { found[FILENAME] = 1 }
       END { exit !(found[ARGV[1]] && found[ARGV[2]]) }' /proc/self/uid_map /proc/self/gid_map || {
    echo 'Rootless Podman needs ARC subordinate UID and GID mappings on this node.' >&2
    exit 1
  }
  mount --bind "$job_dir/cdi" /etc/cdi
  mount --bind "$job_dir/runlock" /run/lock
  # The OpenShell supervisor reads the system bundle in this private namespace.
  ca_bundle_path=$(< "$job_dir/muse-tls/system-ca-path")
  mount --bind "$job_dir/muse-tls/upstream-ca-bundle.pem" "$ca_bundle_path"
  mount -o remount,bind,ro "$ca_bundle_path"
  export DBUS_SESSION_BUS_ADDRESS=unix:path=/nonexistent DISABLE_HC_SYSTEMD=true
  gateway_child_pid=
  "$@" system service --time=0 "unix://$job_dir/podman.sock" > "$job_dir/logs/podman.log" 2>&1 &
  podman_pid=$!
  stop_openshell_host_services() {
    if [[ -n "$gateway_child_pid" ]]; then kill "$gateway_child_pid" 2>/dev/null || true; fi
    kill "$podman_pid" 2>/dev/null || true
    if [[ -n "$gateway_child_pid" ]]; then wait "$gateway_child_pid" 2>/dev/null || true; fi
    wait "$podman_pid" 2>/dev/null || true
  }
  trap stop_openshell_host_services EXIT
  trap 'exit 143' TERM
  trap 'exit 130' INT
  for ((i=0; i<100; i++)); do
    [[ -S "$job_dir/podman.sock" ]] && break
    sleep .1
  done
  test -S "$job_dir/podman.sock"
  # Killing the outer Podman unshare launcher can leave the inner shell alive.
  # Bind both services to the lifetime of the batch shell across namespaces.
  while [[ -d /proc/$batch_pid && ! -e "$job_dir/gateway.stop" ]] && kill -0 "$podman_pid" 2>/dev/null; do
    "$job_dir/bin/openshelld" --config "$job_dir/gateway.toml" --db-url "sqlite:$job_dir/gateway.db?mode=rwc" &
    gateway_child_pid=$!
    while kill -0 "$gateway_child_pid" 2>/dev/null; do
      [[ -d /proc/$batch_pid && ! -e "$job_dir/gateway.stop" ]] || exit 0
      kill -0 "$podman_pid" 2>/dev/null || exit 1
      sleep 2
    done
    if wait "$gateway_child_pid"; then
      echo 'OpenShell gateway exited'
    else
      echo "OpenShell gateway exited with status $?"
    fi
    gateway_child_pid=
    sleep 5
  done
  exit 1
fi

submission_dir=$1
job_dir="/tmp/arc-openshell-$USER-$SLURM_JOB_ID"
mkdir -m 700 "$job_dir"
mkdir -p "$job_dir"/{bin,run,runlock,logs,podtmp}
printf 'Job %s bootstrap log on %s at %s/logs/bootstrap.log\n' "$SLURM_JOB_ID" "$(hostname -s)" "$job_dir"
mapfile -t request < <(python3 - "$submission_dir/request.json" "${SLURM_ARRAY_TASK_ID:-0}" <<'PY'
import json, sys
request = json.load(open(sys.argv[1]))
paper = request["papers"][int(sys.argv[2])] if "papers" in request else request
muse = request["settings"]["muse"]
storage = request["settings"]["storage"]
openclaw = request["settings"]["openclaw"]
print(paper["project"], paper["title"], paper["source"], paper["ref"],
      request["mode"], paper["browser_port"], request.get("resume_job",""),
      request.get("muse_root",""), request.get("sif",""),
      muse["slots"], muse["total_context_tokens"], muse["context_tokens_per_slot"],
      muse["output_tokens"], storage["compiler_cache_gib"], storage["compiler_cache_dir"] or "",
      str(storage["reuse_node_image"]).lower(), request["settings"]["physicell"]["repository"],
      openclaw["manager_thinking"], openclaw["researcher_thinking"],
      openclaw["search_provider"], openclaw["fetch_provider"],
      str(bool(request.get("temporal"))).lower(), request.get("temporal", {}).get("budget_seconds", ""), sep="\n")
PY
)
project=${request[0]}
title=${request[1]}
source=${request[2]}
ref=${request[3]}
mode=${request[4]}
browser_port=${request[5]}
export ARC_RESUME_JOB=${request[6]:-}
root="${request[7]:-$HOME/.local/share/arc-reproduction/muse-runtime}"
runtime="$root/runtime"
sif="${request[8]:-$runtime/ubuntu-24.04.sif}"
assets="$runtime/reproduction-v6"
model_slots=${request[9]}
total_context=${request[10]}
slot_context=${request[11]}
output_tokens=${request[12]}
compiler_cache_gib=${request[13]}
compiler_cache_dir=${request[14]}
reuse_node_image=${request[15]}
repository=${request[16]}
manager_thinking=${request[17]}
researcher_thinking=${request[18]}
search_provider=${request[19]}
fetch_provider=${request[20]}
temporal=${request[21]}
temporal_budget=${request[22]:-}
compiler_archive=
allocation_end=$(squeue -h -j "$SLURM_JOB_ID" -o '%e')
backup_at=$(( $(date --date="$allocation_end" +%s) - 600 ))
exec 3>&1
if [[ "$mode" == smoke ]]; then
  exec > >(tee -a "$job_dir/logs/bootstrap.log") 2>&1
else
  exec >> "$job_dir/logs/bootstrap.log" 2>&1
fi
trap 'printf "Bootstrap failed in %s at line %s (exit %s). See the node-local log.\n" "${FUNCNAME[0]:-job setup}" "$LINENO" "$?" >&3' ERR
printf 'Slurm scheduled end: %s\n' "$allocation_end" >&3
export ARC_OPENCLAW_BASE="$job_dir" ARC_OPENCLAW_SANDBOX="repro-$SLURM_JOB_ID"
export XDG_CONFIG_HOME="$job_dir/config" XDG_DATA_HOME="$job_dir/data" XDG_STATE_HOME="$job_dir/state" XDG_RUNTIME_DIR="$job_dir/run"
export OPENSHELL_TELEMETRY_ENABLED=false CONTAINERS_CONF="$job_dir/containers.conf"
export TMPDIR="$job_dir/podtmp"
printf '%s\n' "$ARC_OPENCLAW_SANDBOX" > "$job_dir/sandbox.name"
printf '%s\n' "$browser_port" > "$job_dir/browser.local-port"

wait_ready() {
  local attempts=$1 i
  shift
  for ((i=0; i<attempts; i++)); do
    if "$@"; then return 0; fi
    sleep 2
  done
  printf 'Timed out waiting for %s\n' "$1" >&2
  return 1
}

openshell_host_services_pid= model_pid= paper_container= temporal_pid=
sandbox_workspace_ready=false
supervise_model_server() {
  local child=
  trap 'if [[ -n "$child" ]]; then kill "$child" 2>/dev/null || true; wait "$child" 2>/dev/null || true; fi; exit 0' TERM INT
  while true; do
    "${model_command[@]}" &
    child=$!
    if wait "$child"; then echo 'Model process exited'; else echo "Model process exited with status $?"; fi
    child=
    sleep 10
  done
}
stop_job_services() {
  if [[ -n "$paper_container" && -S "$job_dir/podman.sock" ]]; then
    timeout 20 "${podman_remote[@]}" rm -f "$paper_container" </dev/null || true
  fi
  if [[ "$mode" == smoke && -S "$job_dir/podman.sock" ]]; then
    timeout 30 "${openshell[@]}" sandbox delete "$ARC_OPENCLAW_SANDBOX" </dev/null || true
    timeout 60 "${podman_remote[@]}" system prune --all --volumes --force || true
  fi
  : > "$job_dir/gateway.stop" || true
  for pid in "$temporal_pid" "$model_pid" "$openshell_host_services_pid"; do
    if [[ -n "$pid" ]]; then kill "$pid" 2>/dev/null || true; fi
  done
}

save_checkout_at_deadline() {
  local pause_params
  trap '' USR1
  if [[ "$mode" != research || "$sandbox_workspace_ready" != true ]]; then
    echo 'Backup signal arrived before the research checkout was ready' >&3
    exit 1
  fi
  if [[ -n "$temporal_pid" ]] && kill -0 "$temporal_pid" 2>/dev/null; then
    kill -USR1 "$temporal_pid"
    wait "$temporal_pid" || true
  fi
  if [[ -s "$job_dir/native-session.key" ]] &&
    pause_params=$(python3 - "$job_dir/native-goal.json" "$manager" "$project" <<'PY'
import json, sys, time
path, key, project = sys.argv[1:]
with open(path) as stream:
    goal = json.load(stream)
print(json.dumps(dict(sessionKey=key, sessionId=goal["sessionId"], goalId=goal["goalId"],
                      action="pause", note="Slurm repository backup",
                      operationId=project + "-backup", issuedAtMs=int(time.time()*1000))))
PY
); then
    timeout 15 "${sandbox_exec[@]}" openclaw gateway call sessions.goal.update --json --params "$pause_params" \
      >/dev/null || true
  fi
  printf 'Slurm backup window started for job %s\n' "$SLURM_JOB_ID" >&3
  bash "$submission_dir/deploy/pack-repo-backup.sh" --from-openshell "$project" >&3
  save_compiler_cache
  exit "${1:-0}"
}

configure_muse_tls() {
  local cert_dir="$job_dir/muse-tls" ca_path candidate
  mkdir "$cert_dir" "$job_dir/paper-service"
  # Match the bundle discovery order in the pinned OpenShell supervisor.
  for candidate in /etc/ssl/certs/ca-certificates.crt /etc/pki/tls/certs/ca-bundle.crt \
                   /etc/ssl/ca-bundle.pem /etc/ssl/cert.pem; do
    if [[ -s "$candidate" ]]; then
      ca_path=$(readlink -f "$candidate")
      break
    fi
  done
  if [[ -z "${ca_path:-}" ]]; then
    echo 'No system CA bundle found for the OpenShell supervisor.' >&2
    return 1
  fi
  (
    cd "$cert_dir"
    printf '[req]\ndistinguished_name = subject\n[subject]\n' > req.cnf
    openssl req -config req.cnf -x509 -newkey rsa:2048 -nodes -sha256 -days 30 -subj '/CN=ARC Muse Job CA' \
      -addext 'basicConstraints=critical,CA:TRUE,pathlen:0' \
      -addext 'keyUsage=critical,keyCertSign' -keyout ca.key -out ca.crt
    for destination in . ../paper-service; do
      openssl req -config req.cnf -new -newkey rsa:2048 -nodes -subj '/CN=host.openshell.internal' \
        -keyout "$destination/server.key" -out server.csr
      openssl x509 -req -in server.csr -CA ca.crt -CAkey ca.key -CAserial ca.srl -CAcreateserial \
        -days 30 -sha256 -out "$destination/server.crt" -extfile /dev/stdin <<'CERT_EXTENSIONS'
subjectAltName=DNS:host.openshell.internal,IP:127.0.0.1
extendedKeyUsage=serverAuth
keyUsage=critical,digitalSignature
CERT_EXTENSIONS
      openssl verify -CAfile ca.crt -verify_hostname host.openshell.internal "$destination/server.crt"
      openssl verify -CAfile ca.crt -verify_ip 127.0.0.1 "$destination/server.crt"
    done
    rm -f ca.key ca.srl server.csr req.cnf
    printf '%s\n' "$ca_path" > system-ca-path
    cat "$ca_path" ca.crt > upstream-ca-bundle.pem
  ) > "$job_dir/logs/muse-tls.log" 2>&1
}

configure_openshell_host() {
  printf 'Checking runtime bundle and Slurm GPU identity\n'
  (cd "$assets" && grep -v '  physicell-image.tar.gz$' SHA256SUMS | sha256sum --check)
  image=localhost/arc-physicell-openclaw:4
  image_id=$(< "$assets/image.id")
  [[ "$image_id" =~ ^[a-f0-9]{64}$ ]]
  install -m 700 "$assets/openshell" "$assets/openshelld" "$assets/openshell-sandbox" "$assets/podman" "$job_dir/bin/"
  cp -R "$assets/openshell-libs" "$job_dir/bin/"
  # The daemon re-executes itself for its supervisor, so use a native ELF interpreter.
  "$assets/patchelf" --set-interpreter "$job_dir/bin/openshell-libs/ld-linux-x86-64.so.2" \
    --set-rpath '$ORIGIN/openshell-libs' "$job_dir/bin/openshelld"
  gpu=$(python3 "$submission_dir/deploy/openshell-job-config.py" gpu)
  host_cpus=$(python3 -c 'import os; print(",".join(map(str,sorted(os.sched_getaffinity(0)))))')
  nvidia-ctk cdi generate --format json --device-name-strategy uuid 2> "$job_dir/logs/cdi.log" \
    | python3 "$submission_dir/deploy/openshell-job-config.py" openshell-host "$job_dir" "$gpu" "$search_provider"
  openshell=("$job_dir/bin/openshell" -g arc)
  podman_local=("$job_dir/bin/podman" --tmpdir "$job_dir/podtmp" --storage-driver vfs --cgroup-manager cgroupfs)
  podman_remote=("$job_dir/bin/podman" --remote --url "unix://$job_dir/podman.sock")
  gateway_url="https://127.0.0.1:$(< "$job_dir/gateway.port")"
  model_port=$(< "$job_dir/model.port")
  paper_port=$(< "$job_dir/paper.port")
  export OPENSHELL_LOCAL_TLS_DIR="$job_dir/tls"
  "$job_dir/bin/openshelld" generate-certs --output-dir "$job_dir/tls" --server-san 127.0.0.1 > "$job_dir/logs/certs.log" 2>&1
  configure_muse_tls
  mtls="$XDG_CONFIG_HOME/openshell/gateways/arc/mtls"
  mkdir -p "$mtls"
  install -m 600 "$job_dir/tls/ca.crt" "$mtls/ca.crt"
  install -m 600 "$job_dir/tls/client/tls.crt" "$mtls/tls.crt"
  install -m 600 "$job_dir/tls/client/tls.key" "$mtls/tls.key"
}

prepare_workload_image() {
  local cache="$job_dir" store stage
  local -a importer=("${podman_local[@]}" --runroot "$job_dir/import-run")
  if [[ "$reuse_node_image" == true ]]; then
    cache="/tmp/arc-openshell-images-$UID"
    mkdir -p -m 700 "$cache"
    [[ ! -L "$cache" && -O "$cache" && $(stat -c %a "$cache") == 700 ]]
  fi
  store="$cache/$image_id"
  # Only the immutable image is shared. Every job gets fresh writable layers.
  (
    flock 9
    if [[ ! -d "$store" ]]; then
      (cd "$assets" && grep '  physicell-image.tar.gz$' SHA256SUMS | sha256sum --check)
      stage=$(mktemp -d "$cache/.import.XXXXXXXX")
      importer+=(--root "$stage")
      trap '"${importer[@]}" unshare rm -rf -- "$stage"' EXIT
      "${importer[@]}" load --input "$assets/physicell-image.tar.gz"
      [[ $("${importer[@]}" image inspect "$image" --format '{{.Id}}') == "$image_id" ]]
      mv -T -- "$stage" "$store"
      trap - EXIT
    else
      echo 'Reusing the verified node-local image' >&3
    fi
  ) 9>"$cache/load.lock"
  podman_local+=(--root "$job_dir/graph" --runroot "$job_dir/runroot" --storage-opt "vfs.imagestore=$store")
}

start_openshell_gateway() {
  "${podman_local[@]}" unshare unshare --mount --propagation private \
    bash "$submission_dir/deploy/run-openshell-study.sbatch" --openshell-host-services "$job_dir" "$$" "${podman_local[@]}" > "$job_dir/logs/gateway.log" 2>&1 &
  openshell_host_services_pid=$!
  wait_ready 40 curl --silent --output /dev/null --max-time 2 --cacert "$job_dir/tls/ca.crt" \
    --cert "$job_dir/tls/client/tls.crt" --key "$job_dir/tls/client/tls.key" "$gateway_url/"
  "${openshell[@]}" gateway add --local --name arc "$gateway_url"
  openshell_gateway_ready() { "${openshell[@]}" sandbox list -o json >/dev/null 2>&1; }
  wait_ready 30 openshell_gateway_ready
  "${openshell[@]}" provider profile import --global --file "$job_dir/model-provider.json"
  ARC_MUSE_API_KEY=$(< "$job_dir/model-api.key") "${openshell[@]}" provider create --name arc-muse --type arc-muse \
    --global-profile --credential ARC_MUSE_API_KEY
  study_providers=(--provider arc-muse)
  if [[ "$fetch_provider" == tinyfish ]]; then
    local tinyfish_key
    tinyfish_key=$(python3 "$submission_dir/deploy/openshell-job-config.py" tinyfish-key-path)
    python3 "$submission_dir/deploy/openshell-job-config.py" tinyfetch-profile > "$job_dir/tinyfetch-provider.json"
    "${openshell[@]}" provider profile import --global --file "$job_dir/tinyfetch-provider.json"
    TINYFISH_API_KEY=$(< "$tinyfish_key") "${openshell[@]}" provider create --name arc-tinyfetch --type arc-tinyfetch \
      --global-profile --credential TINYFISH_API_KEY
    study_providers+=(--provider arc-tinyfetch)
  fi
}

start_paper_download() {
  local service_dir="$job_dir/paper-service"
  install -m 444 "$submission_dir/deploy/paper-download.py" "$service_dir/paper-download.py"
  # The enclosing job directory is private. Only this mount reaches the downloader.
  chmod 755 "$service_dir"
  python3 -c 'import secrets; print(secrets.token_urlsafe(32))' > "$service_dir/paper-download.token"
  chmod 444 "$service_dir/server.crt" "$service_dir/server.key" "$service_dir/paper-download.token"
  paper_container="arc-paper-$SLURM_JOB_ID"
  "${podman_remote[@]}" run --detach --rm --name "$paper_container" --pull never \
    --user 1500:1500 --read-only \
    --cap-drop=ALL --security-opt=no-new-privileges \
    --network=slirp4netns:allow_host_loopback=false --publish "127.0.0.1:$paper_port:8443" \
    --http-proxy=false --tmpfs /tmp:rw,nosuid,nodev,noexec,size=40m \
    --mount "type=bind,source=$service_dir,destination=/srv/paper,readonly" \
    --entrypoint /usr/bin/python3.12 "$image" -I -B /srv/paper/paper-download.py \
    > "$job_dir/logs/paper-service.log" 2>&1
  wait_ready 20 curl -fsS --max-time 2 --output /dev/null \
    --cacert "$job_dir/muse-tls/ca.crt" "https://127.0.0.1:$paper_port/health"
}

stage_physicell_inputs() {
  local previous file kokkos_tag kokkos_revision gtest_tag gtest_revision
  printf 'Staging the PhysiCell checkout and build dependencies\n'
  [[ $("${podman_remote[@]}" image inspect "$image" --format '{{.Id}}') == "$image_id" ]]
  checkout="$job_dir/workspace"
  git init -q "$checkout"
  git -C "$checkout" remote add origin "$repository"
  if [[ -n "$ARC_RESUME_JOB" ]]; then
    [[ "$ARC_RESUME_JOB" =~ ^[0-9]+$ ]]
    previous="$HOME/.local/share/arc-reproduction/backups/$project-$ARC_RESUME_JOB.tar.gz"
    mkdir "$job_dir/restore"
    for file in HEAD branch repository.bundle staged.patch unstaged.patch; do
      tar -xOzf "$previous" "$file" > "$job_dir/restore/$file"
    done
    revision=$(< "$job_dir/restore/HEAD")
    [[ "$revision" == "$ref" && "$(< "$job_dir/restore/branch")" == "refs/heads/repro/$project" ]]
    git -C "$checkout" bundle verify "$job_dir/restore/repository.bundle"
    git -C "$checkout" fetch --no-tags "$job_dir/restore/repository.bundle" \
      "refs/heads/repro/$project" 'refs/reproduction/*:refs/reproduction/*' 'refs/remotes/origin/main:refs/remotes/origin/main'
    [[ "$(git -C "$checkout" rev-parse 'FETCH_HEAD^{commit}')" == "$revision" ]]
  else
    GIT_TERMINAL_PROMPT=0 git -C "$checkout" fetch --no-tags origin "$ref" refs/heads/main:refs/remotes/origin/main
    revision=$(git -C "$checkout" rev-parse 'FETCH_HEAD^{commit}')
  fi
  if [[ -z "$ARC_RESUME_JOB" ]] || ! git -C "$checkout" show-ref --verify --quiet refs/reproduction/base; then
    git -C "$checkout" update-ref refs/reproduction/base "$revision"
  fi
  git -C "$checkout" checkout -b "repro/$project" "$revision"
  if [[ -n "$ARC_RESUME_JOB" ]]; then
    if [[ -s "$job_dir/restore/staged.patch" ]]; then git -C "$checkout" apply --index "$job_dir/restore/staged.patch"; fi
    if [[ -s "$job_dir/restore/unstaged.patch" ]]; then git -C "$checkout" apply "$job_dir/restore/unstaged.patch"; fi
  fi
  # The checkout may come from an agent-authored branch. Keep host dependency
  # writes inside the private staging tree.
  if [[ -L "$checkout/build" || ( -e "$checkout/build" && ! -d "$checkout/build" ) ]]; then
    echo 'The checkout build path must be a real directory.' >&2
    return 1
  fi
  for file in kokkos-src googletest-src; do
    if [[ -e "$checkout/build/$file" || -L "$checkout/build/$file" ]]; then
      echo "The checkout already contains the dependency path build/$file." >&2
      return 1
    fi
  done
  read -r kokkos_tag kokkos_revision gtest_tag gtest_revision < <(
    python3 "$submission_dir/deploy/openshell-job-config.py" dependency-pins "$checkout")
  GIT_TERMINAL_PROMPT=0 git -c advice.detachedHead=false clone --quiet --depth 1 --branch "$kokkos_tag" \
    https://github.com/kokkos/kokkos.git "$checkout/build/kokkos-src"
  [[ $(git -C "$checkout/build/kokkos-src" rev-parse HEAD) == "$kokkos_revision" ]]
  GIT_TERMINAL_PROMPT=0 git -c advice.detachedHead=false clone --quiet --depth 1 --branch "$gtest_tag" \
    https://github.com/google/googletest.git "$checkout/build/googletest-src"
  [[ $(git -C "$checkout/build/googletest-src" rev-parse HEAD) == "$gtest_revision" ]]
}

start_muse_server() {
  local server cudart weights draft
  server=$(find "$runtime/llama-b13527-bin-ubuntu-cuda-13.5-x64" -type f -name llama-server -print -quit)
  cudart=$(find "$runtime/cudart-llama-b13527-bin-ubuntu-cuda-13.5-x64" -type f -name 'libcudart.so.13*' -print -quit)
  weights="$root/models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
  draft="$root/models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
  if [[ ! -x "$server" || ! -r "$cudart" || ! -r "$sif" || ! -r "$weights" || ! -r "$draft" ]]; then
    echo 'The staged llama.cpp runtime, CUDA libraries, or Muse/DFlash weights are missing' >&2
    exit 1
  fi
  export APPTAINERENV_CUDA_VISIBLE_DEVICES="$gpu"
  export APPTAINERENV_LD_LIBRARY_PATH="$(dirname "$server"):$(dirname "$cudart"):$runtime/compat:/.singularity.d/libs"
  model_command=(/opt/apptainer/current/bin/apptainer exec --nv --bind "$root:$root:ro" --bind "$job_dir:$job_dir:ro"
    "$sif" "$server" -m "$weights" -md "$draft" --alias muse --host 127.0.0.1 --port "$model_port"
    --api-key-file "$job_dir/model-api.key" --ssl-key-file "$job_dir/muse-tls/server.key"
    --ssl-cert-file "$job_dir/muse-tls/server.crt" --ctx-size "$total_context" --parallel "$model_slots" --kv-unified --kv-unified-per-slot "$slot_context"
    -ctk q4_0 -ctv q4_0 --fit off --n-gpu-layers 999 -ngld 999 -fa on --jinja
    --spec-type draft-dflash2 --spec-draft-n-max 15 --threads "$SLURM_CPUS_PER_TASK")
  supervise_model_server >> "$job_dir/logs/model.log" 2>&1 &
  model_pid=$!
}

create_openshell_sandbox() {
  local driver paper_tools
  driver=$(python3 -c 'import json,sys; print(json.dumps({"podman":{"cdi_devices":["nvidia.com/gpu="+sys.argv[1]]}}))' "$gpu")
  printf 'Creating OpenShell sandbox %s at %s\n' "$ARC_OPENCLAW_SANDBOX" "$revision"
  "${openshell[@]}" sandbox create --name "$ARC_OPENCLAW_SANDBOX" --from "$image" "${study_providers[@]}" \
    --policy "$job_dir/policy.json" --driver-config-json "$driver" --gpu 1 --no-tty --detach --no-auto-providers --restart-policy always \
    --env HOME=/sandbox --env OPENCLAW_STATE_DIR=/sandbox/.openclaw \
    --env OPENCLAW_CONFIG_PATH=/sandbox/.openclaw/openclaw.json \
    --env "ARC_ALLOCATION_END=$allocation_end" --env "ARC_BACKUP_AT=$backup_at" \
    --env "ARC_PAPER_DOWNLOAD_PORT=$paper_port" \
    --env TMPDIR=/tmp --env SQLITE_TMPDIR=/tmp \
    --env CCACHE_DIR=/sandbox/.cache/ccache --env CCACHE_BASEDIR=/sandbox/workspace \
    --env "CCACHE_MAXSIZE=${compiler_cache_gib}G" --env 'PHYSICELL_CPP=ccache g++' --env 'NVCC=ccache nvcc' \
    --env 'CMAKE_CXX_COMPILER_LAUNCHER=ccache;compiler_check=content' \
    --env KOKKOS_ARCH=AMPERE86 \
    --env "CMAKE_BUILD_PARALLEL_LEVEL=$SLURM_CPUS_PER_TASK" \
    --env "MAKEFLAGS=-j$SLURM_CPUS_PER_TASK" -- \
    bash -c 'until test -s "$OPENCLAW_CONFIG_PATH"; do sleep 1; done; exec taskset -c "$1" openclaw gateway run --bind loopback' -- "$host_cpus"
  sandbox_exec=("${openshell[@]}" sandbox exec --name "$ARC_OPENCLAW_SANDBOX" --no-login-shell --no-tty)
  "${openshell[@]}" sandbox upload --no-git-ignore "$ARC_OPENCLAW_SANDBOX" "$checkout" /sandbox
  sandbox_exec+=(--workdir /sandbox/workspace -- taskset -c "$host_cpus")
  "${sandbox_exec[@]}" openclaw --version
  [[ "$("${sandbox_exec[@]}" git rev-parse HEAD)" == "$revision" ]]
  rm -rf "$checkout"
  sandbox_workspace_ready=true
  paper_tools=$(bash "$submission_dir/deploy/install-paper-tools.sh" "$runtime" 2> "$job_dir/logs/paper-runtime.log")
  "${openshell[@]}" sandbox upload --no-git-ignore "$ARC_OPENCLAW_SANDBOX" "$paper_tools" /sandbox/.openclaw
  "${sandbox_exec[@]}" /usr/bin/python3.12 -I -c 'import sys; sys.path.insert(0,"/sandbox/.openclaw/paper-runtime"); import pypdfium2, PIL, tesserocr; assert "eng" in tesserocr.get_languages("/sandbox/.openclaw/paper-runtime/tessdata")[1]'
  "${openshell[@]}" sandbox upload --no-git-ignore "$ARC_OPENCLAW_SANDBOX" "$submission_dir/research" /sandbox/.openclaw
  "${openshell[@]}" sandbox upload --no-git-ignore "$ARC_OPENCLAW_SANDBOX" "$job_dir/paper-service/paper-download.token" /sandbox/.openclaw/research
  "${openshell[@]}" sandbox upload --no-git-ignore "$ARC_OPENCLAW_SANDBOX" \
    "$submission_dir/research/public-research-skill.md" /sandbox/.openclaw/skills/public-research/SKILL.md
  if [[ "$search_provider" == tinyfish-free || "$fetch_provider" == tinyfish ]]; then
    read -r _ plugin_archive plugin_sha < <(python3 "$submission_dir/deploy/openshell-job-config.py" tinyfish-asset)
    printf '%s  %s\n' "$plugin_sha" "$root/downloads/$plugin_archive" | sha256sum --check --status
    mkdir -m 700 "$job_dir/tinyfish-search"
    tar -xzf "$root/downloads/$plugin_archive" -C "$job_dir/tinyfish-search" --strip-components=1 --no-same-owner
    "${openshell[@]}" sandbox upload --no-git-ignore "$ARC_OPENCLAW_SANDBOX" "$job_dir/tinyfish-search" /sandbox/.openclaw
    rm -rf -- "$job_dir/tinyfish-search"
  fi
  "${sandbox_exec[@]}" /usr/bin/python3.12 - openclaw "$model_port" "$browser_port" \
    "$slot_context" "$output_tokens" "$manager_thinking" "$researcher_thinking" "$search_provider" "$fetch_provider" \
    < "$submission_dir/deploy/openshell-job-config.py"
  wait_ready 180 curl --silent --fail --max-time 2 --output /dev/null \
    --cacert "$job_dir/muse-tls/ca.crt" "https://127.0.0.1:$model_port/health"
  openclaw_ready() { "${sandbox_exec[@]}" curl -fsS --max-time 2 http://127.0.0.1:18789/ >/dev/null 2>&1; }
  wait_ready 60 openclaw_ready
  "${sandbox_exec[@]}" openclaw gateway call sessions.list --json >/dev/null
  if [[ "$fetch_provider" == tinyfish ]]; then
    "${sandbox_exec[@]}" openclaw infer web providers --json | python3 -c '
import json, sys
if not any(p["id"] == "tinyfish" and p["selected"] and p["available"] for p in json.load(sys.stdin)["fetch"]):
    sys.exit("OpenClaw cannot resolve the TinyFetch provider or its credential.")'
  fi
}

verify_openshell_sandbox() {
  printf 'Verifying in-sandbox CPU affinity, toolchain, CUDA kernel, and read-only research\n'
  if [[ "$mode" == smoke ]]; then
    local url="https://127.0.0.1:$paper_port/v1/papers/invalid"
    local -a request=(curl -q -sS --max-time 5 --cacert "$job_dir/muse-tls/ca.crt" -o /dev/null -w '%{http_code}')
    [[ $("${request[@]}" "$url") == 401 ]]
    [[ $(printf 'header = "Authorization: Bearer %s"\n' "$(< "$job_dir/paper-service/paper-download.token")" |
      "${request[@]}" --config - "$url") == 400 ]]
  fi
  "${sandbox_exec[@]}" bash -euo pipefail -s -- "$host_cpus" "$gpu" <<'SANDBOX_CHECK'
cpus=$(/usr/bin/python3.12 -c 'import os; print(",".join(map(str,sorted(os.sched_getaffinity(0)))))')
printf 'CPU affinity: %s (Slurm: %s)\n' "$cpus" "$1"
[[ "$cpus" == "$1" ]]
if ! device=$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader 2>&1); then
  printf 'Direct CUDA device query failed: %s\n' "$device" >&2
  exit 1
fi
printf 'Direct CUDA device: %s (Slurm: %s)\n' "$device" "$2"
[[ "$device" == "$2, NVIDIA A40" ]]
nvidia-smi --query-gpu=memory.used,memory.free --format=csv
for tool in nvcc compute-sanitizer cuda-gdb ccache; do command -v "$tool"; done
pin=$(< third_party/flatbuffers/VERSION)
compiler=$(flatc --version)
printf 'FlatBuffers compiler: %s (repository: %s)\n' "$compiler" "$pin"
[[ "$compiler" == "flatc version $pin" ]]
/opt/physicell-venv/bin/python -c 'import flatbuffers,sys; assert flatbuffers.__version__ == sys.argv[1]' "$pin"
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
cat > "$scratch/smoke.cu" <<'CUDA'
#include <cuda_runtime.h>
__global__ void verify(int* result) { *result = 86; }
int main() {
    int* result = nullptr;
    int host = 0;
    if (cudaMalloc(&result, 32 * 1024 * 1024) != cudaSuccess) return 1;
    verify<<<1, 1>>>(result);
    if (cudaMemcpy(&host, result, sizeof(host), cudaMemcpyDeviceToHost) != cudaSuccess) return 2;
    return cudaFree(result) == cudaSuccess && host == 86 ? 0 : 3;
}
CUDA
nvcc -arch=sm_86 "$scratch/smoke.cu" -o "$scratch/smoke"
"$scratch/smoke"
echo 'CUDA allocation and kernel passed'
if curl -fsS --retry 2 --max-time 15 'https://api.crossref.org/works?rows=0' \
  | /usr/bin/python3.12 -c 'import json,sys; assert json.load(sys.stdin)["status"] == "ok"'; then
  echo 'Read-only Crossref lookup passed'
else
  echo 'Crossref unavailable. Checking OpenClaw web search.'
  timeout 25 openclaw infer web search --query 'PhysiCell simulation' --limit 3 --json \
    | /usr/bin/python3.12 -c 'import json,sys; result=json.load(sys.stdin); assert result["ok"] and result["outputs"][0]["result"]["results"]'
fi
SANDBOX_CHECK
}

restore_compiler_cache() {
  [[ -n "$compiler_cache_dir" ]] || return 0
  local dir="$compiler_cache_dir/$project"
  if ! mkdir -p -m 700 "$dir" || [[ -L "$dir" || ! -O "$dir" || ! $(stat -c %a "$dir") =~ ^2?700$ ]]; then
    echo 'Compiler cache directory unavailable or not private. Building locally.' >&3
    return 0
  fi
  compiler_archive="$dir/$image_id.tar"
  [[ -s "$compiler_archive" && ! -L "$compiler_archive" ]] || return 0
  # OpenShell limits piped exec input to 4 MiB. Upload the archive as a file.
  if timeout 90 "${openshell[@]}" sandbox upload --no-git-ignore "$ARC_OPENCLAW_SANDBOX" \
        "$compiler_archive" /sandbox/arc-ccache-input.tar </dev/null &&
    timeout 60 "${sandbox_exec[@]}" bash -ec '
      tmp=$(mktemp -d /sandbox/ccache.XXXXXXXX)
      trap "rm -rf -- $tmp /sandbox/arc-ccache-input.tar" EXIT
      tar --no-same-owner -xf /sandbox/arc-ccache-input.tar -C "$tmp"
      mkdir -p "$(dirname "$CCACHE_DIR")"
      mv -T "$tmp" "$CCACHE_DIR"
      ccache --cleanup
    ' </dev/null; then
    echo 'Restored the private compiler cache' >&3
  else
    echo 'Compiler cache restore failed. Building locally.' >&3
  fi
}

save_compiler_cache() {
  [[ -n "$compiler_archive" ]] || return 0
  local pending
  pending=$(mktemp "$compiler_archive.XXXXXXXX") || return 0
  # Transfer only ccache manifests and results. Never unpack sandbox files on the host.
  if timeout 90 "${sandbox_exec[@]}" bash -euo pipefail -c '
      cd "$CCACHE_DIR"
      entries=$(mktemp)
      trap "rm -f -- $entries" EXIT
      find . -regextype posix-extended -type f -regex "[.]/([a-f0-9]/)+[a-z0-9]+[MR]" -print0 > "$entries"
      test -s "$entries"
      tar --null --no-recursion -cf - -T "$entries"
    ' </dev/null > "$pending" &&
    mv -fT "$pending" "$compiler_archive"; then
    echo 'Saved the private compiler cache' >&3
  else
    rm -f -- "$pending" || true
    echo 'Skipped compiler cache update' >&3
  fi
}

verify_physicell_build() {
  # Build and exercise the selected revision in the same image the agent uses.
  # Keep the smoke receipt separate from the paper's benchmark catalog.
  local engine_probe=/sandbox/.openclaw/engine-check
  if timeout 1200 "${sandbox_exec[@]}" env PYTHONPATH=/sandbox/.openclaw/research \
      /opt/physicell-venv/bin/python - "$engine_probe/baseline" <<'PY'
from pathlib import Path
import sys
from verified_cuda import run_cuda

record = Path(sys.argv[1])
sys.exit(run_cuda(Path.cwd(), "examples/cell_collision/model.yaml", record, record / "output",
                  work_id="engine-check", check_engine=True, timeout=90))
PY
  then
    echo 'PhysiCell check-kokkos and example passed on the assigned A40'
    "${sandbox_exec[@]}" ccache --show-stats </dev/null || true
    save_compiler_cache
  elif [[ "$mode" == smoke ]]; then
    echo 'The selected PhysiCell revision failed its CUDA example' >&2
    exit 1
  else
    echo 'The research goal will start with diagnosis of the failed PhysiCell CUDA baseline'
  fi
}

start_temporal_study() {
  local python="$HOME/.local/share/arc-reproduction/temporal-venv/bin/python"
  [[ -x "$python" ]] || { echo 'Install the Temporal worker environment before submitting --temporal.' >&2; return 1; }
  python3 - "$job_dir" "$source" "$title" "$revision" "$temporal_budget" "${sandbox_exec[@]}" <<'PY'
import json
import sys
from pathlib import Path

directory, source, title, revision, budget, *command = sys.argv[1:]
directory = Path(directory)
prefix = directory / "temporal-command.json"
prefix.write_text(json.dumps(command))
endpoint = {"command_file": str(prefix)}
(directory / "temporal-profile.json").write_text(json.dumps(
    {"research": [endpoint], "simulation": endpoint, "analysis": endpoint, "share_gpu": True}))
(directory / "temporal-study.json").write_text(json.dumps(
    {"source": source, "title": title, "revision": revision,
     "budget_seconds": int(budget)}))
PY
  local -a resume=()
  if [[ -n "$ARC_RESUME_JOB" ]]; then resume=(--resume); fi
  "$python" "$submission_dir/temporal/arc_temporal.py" worker "$project" \
    --allocation "arc-$SLURM_JOB_ID" --epoch "$SLURM_JOB_ID" \
    --profile "$job_dir/temporal-profile.json" --request "$job_dir/temporal-study.json" "${resume[@]}" \
    > "$job_dir/logs/temporal.log" 2>&1 &
  temporal_pid=$!
}

start_openclaw_study() {
  local session_params goal_params action name argv
  manager="agent:manager:$project"
  session_params=$(python3 - "$manager" "$title" "$project" <<'PY'
import json, sys
key, title, project = sys.argv[1:]
print(json.dumps(dict(key=key, agentId="manager", displayName=title, idempotencyKey=project + "-manager")))
PY
  )
  "${sandbox_exec[@]}" openclaw gateway call sessions.create --json --params "$session_params" >/dev/null
  if [[ "$mode" == smoke ]]; then
    "${sandbox_exec[@]}" openclaw agent --session-key "$manager" --timeout 120 --json \
      --message 'Reply with exactly ARC_MODEL_OK.' | python3 -c '
import json, sys
data = json.load(sys.stdin)
assert any(p.get("text", "").strip() == "ARC_MODEL_OK" for p in data.get("result", data).get("payloads", [])), data'
    exit
  fi

  goal_params=$(python3 - "$manager" "$project" "$title" "$source" "$revision" "$backup_at" "$ARC_RESUME_JOB" <<'PY'
import json, sys, time
key, project, title, source, revision, stop_at, resume_job = sys.argv[1:]
next_step = (
    "Resume from research/paper-reference-goals-status.md and refs/reproduction/evidence."
    if resume_job else "Start the first research task now."
)
message = (
    f"Reproduce {title} ({source}) in PhysiCell, starting from {revision}. "
    "Own the joint reproduction and choose the next decision using /sandbox/.openclaw/research/study-guide.md. "
    f"Stop scheduling experiments before UNIX time {stop_at} for the Slurm backup. "
    f"{next_step}"
)
print(json.dumps(dict(sessionKey=key, message=message, idempotencyKey=project + "-goal",
                      intent=dict(kind="session-goal-start", version=1, issuedAtMs=int(time.time()*1000)))))
PY
  )
  "${sandbox_exec[@]}" openclaw gateway call chat.send --json --params "$goal_params" > "$job_dir/native-goal.json"
  python3 -c 'import json,sys; assert json.load(sys.stdin).get("runId"), "Goal start did not return a run ID"' < "$job_dir/native-goal.json"
  for action in "$manager" --disk-reserve; do
    name="Recover idle research goal"
    [[ "$action" != --disk-reserve ]] || name="Maintain workspace disk reserve"
    argv=$(python3 -c 'import json,sys; print(json.dumps(sys.argv[1:]))' \
      /usr/bin/python3.12 /sandbox/.openclaw/research/resume-goal.py "$action" "$backup_at")
    "${sandbox_exec[@]}" openclaw automations add --name "$name" --every 5m \
      --command-argv "$argv" --command-cwd /sandbox/workspace \
      --timeout-seconds 75 --no-deliver --json >/dev/null
  done
  printf '%s\n' "$manager" > "$job_dir/native-session.key"
  printf 'Running native OpenClaw research for %s on %s\n' "$project" "$gpu" >&3
}

run_study
