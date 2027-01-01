#!/usr/bin/env bash
set -euo pipefail

job=
check=false
status=false
while [[ $# -gt 0 ]]; do
  case "$1" in
    --check) check=true; shift ;;
    --status) status=true; shift ;;
    --job) job=${2:?Supply an ARC job ID}; shift 2 ;;
    *) echo "Usage: $0 [--job JOB_ID] [--check | --status]" >&2; exit 2 ;;
  esac
done

arc=${ARC_SSH_TARGET:-$(id -un)@arc.ohsu.edu}
node_user=${arc%@*}
connection=(ssh -q)
jump=(-J "$arc")
if [[ -n ${ARC_SSH_ADDRESS:-} ]]; then
  [[ "$ARC_SSH_ADDRESS" =~ ^[0-9.]+$ && "$arc" =~ ^[A-Za-z0-9_.-]+@[A-Za-z0-9.-]+$ ]] || {
    echo 'Supply an IPv4 ARC_SSH_ADDRESS and a user@host ARC_SSH_TARGET.' >&2
    exit 2
  }
  connection+=(-o "HostName=$ARC_SSH_ADDRESS" -o "HostKeyAlias=${arc#*@}" -o StrictHostKeyChecking=yes)
  jump=(-o "ProxyCommand=ssh -o HostName=$ARC_SSH_ADDRESS -o HostKeyAlias=${arc#*@} -o StrictHostKeyChecking=yes -W %h:%p $arc")
fi
umask 077
if [[ -z "$job" ]]; then
  job=$("${connection[@]}" "$arc" 'squeue -h -u "$USER" -t RUNNING -o "%i %j"' | awk '$2 ~ /^repro-/ {print $1}')
  if [[ -z "$job" || "$job" == *$'\n'* ]]; then
    echo "Expected one running ARC study. Supply --job JOB_ID to select one." >&2
    exit 2
  fi
fi
if [[ "$job" =~ ^[0-9]+_[0-9]+$ ]]; then
  job=$("${connection[@]}" "$arc" "scontrol show job -o $job" | awk 'NR==1 { sub(/^JobId=/, "", $1); print $1 }')
fi
[[ "$job" =~ ^[0-9]+$ ]] || { echo "Invalid ARC job ID" >&2; exit 1; }
node_setup='
base="/tmp/arc-openshell-$USER-$SLURM_JOB_ID"
configure_openshell() {
  export XDG_CONFIG_HOME="$base/config" XDG_DATA_HOME="$base/data"
  export XDG_STATE_HOME="$base/state" XDG_RUNTIME_DIR="$base/run"
  export OPENSHELL_TELEMETRY_ENABLED=false
  openshell=("$base/bin/openshell" -g arc)
  sandbox="repro-$SLURM_JOB_ID"
  if [[ -s "$base/sandbox.name" ]]; then read -r sandbox < "$base/sandbox.name"; fi
  sandbox_exec=("${openshell[@]}" sandbox exec --name "$sandbox"
    --no-login-shell --no-tty --workdir /sandbox/workspace --)
}
source /dev/stdin
'
step="srun --jobid=$job --overlap --nodes=1 --ntasks=1 bash -ec '$node_setup'"
if [[ "$status" == true ]]; then
  "${connection[@]}" "$arc" "$step" <<'REMOTE'
if [[ ! -s "$base/native-session.key" ]]; then
  printf 'ARC job %s is starting. ' "$SLURM_JOB_ID"
  if [[ -s "$base/startup.stage" ]]; then cat "$base/startup.stage"; else echo 'Waiting for startup.'; fi
  exit 0
fi
configure_openshell
exec "${sandbox_exec[@]}" openclaw gateway call sessions.list --json --params '{"includeGlobal":true}' </dev/null
REMOTE
  exit
fi

temp_dir=$(mktemp -d)
relay_pid=
tunnel_pid=
cleanup() {
  local step_id
  for pid in "$tunnel_pid" "$relay_pid"; do
    if [[ -n "$pid" ]]; then kill "$pid" 2>/dev/null || true; fi
  done
  # Closing the login SSH connection alone can leave the Slurm relay behind.
  if [[ -f "$temp_dir/relay.log" ]]; then
    step_id=$(sed -n 's/^relay-step=//p' "$temp_dir/relay.log")
    if [[ "$step_id" =~ ^[0-9]+\.[0-9]+$ && "${step_id%%.*}" == "$job" ]]; then
      "${connection[@]}" -o BatchMode=yes -o ConnectTimeout=5 "$arc" "scancel --quiet $step_id" </dev/null || true
    fi
  fi
  rm -f "$temp_dir/known_hosts" "$temp_dir/relay.log" "$temp_dir/ssh.log"
  rmdir "$temp_dir"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

"${connection[@]}" "$arc" "$step" > "$temp_dir/relay.log" 2>&1 <<'REMOTE' &
printf 'relay-step=%s.%s\n' "$SLURM_JOB_ID" "$SLURM_STEP_ID"
if ! test -s "$base/native-session.key"; then
  echo "ARC job $SLURM_JOB_ID is starting. Check status --job $SLURM_JOB_ID." >&2
  exit 1
fi
configure_openshell
printf 'browser=%s %s %s\n' "$(< "$base/browser.local-port")" "$(hostname -s)" "$(cut -d' ' -f1-2 /etc/ssh/ssh_host_ed25519_key.pub)"
exec "${openshell[@]}" forward service "$sandbox" --target-port 18789 --local 127.0.0.1:0 --color never
REMOTE
relay_pid=$!
# Let OpenShell allocate a fresh relay port for each attachment.
for ((attempt=0; attempt<120; attempt++)); do
  node_port=$(sed -n 's/.*Forwarding 127\.0\.0\.1:\([0-9]*\) -> .*/\1/p' "$temp_dir/relay.log")
  if [[ -n "$node_port" ]] || ! kill -0 "$relay_pid" 2>/dev/null; then break; fi
  sleep 0.25
done
if [[ -z "$node_port" ]]; then
  tail -n 6 "$temp_dir/relay.log" >&2
  exit 1
fi
read -r local_port node key_type key < <(sed -n 's/^browser=//p' "$temp_dir/relay.log")
[[ "$node" =~ ^[a-zA-Z0-9][a-zA-Z0-9.-]*$ && "$key_type" == ssh-ed25519 && "$node_port" =~ ^[0-9]{4,5}$ && "$local_port" =~ ^[0-9]{4,5}$ ]] || {
  echo "Could not verify the ARC node's SSH host key" >&2
  exit 1
}
printf '%s %s %s\n' "$node" "$key_type" "$key" > "$temp_dir/known_hosts"
if python3 -c 'import socket, sys; socket.create_connection(("127.0.0.1", int(sys.argv[1])), timeout=1).close()' "$local_port" 2>/dev/null; then
  echo "Local port $local_port is in use. Close the previous browser tunnel with Ctrl+C before reconnecting." >&2
  exit 1
fi

ssh -N "${jump[@]}" -o BatchMode=yes -o ExitOnForwardFailure=yes \
  -o StrictHostKeyChecking=yes -o HostKeyAlgorithms=ssh-ed25519 \
  -o UserKnownHostsFile="$temp_dir/known_hosts" -o ServerAliveInterval=20 \
  -L "127.0.0.1:$local_port:127.0.0.1:$node_port" "$node_user@$node" \
  > "$temp_dir/ssh.log" 2>&1 &
tunnel_pid=$!

ready=false
for ((attempt=0; attempt<20; attempt++)); do
  if ! kill -0 "$relay_pid" 2>/dev/null || ! kill -0 "$tunnel_pid" 2>/dev/null; then break; fi
  if curl --noproxy '*' -fsS --max-time 2 "http://127.0.0.1:$local_port/chat" >/dev/null 2>&1; then
    ready=true
    break
  fi
  sleep 1
done
if [[ "$ready" != true ]]; then
  echo "Could not connect to the ARC Control UI." >&2
  tail -n 6 "$temp_dir/relay.log" "$temp_dir/ssh.log" >&2
  exit 1
fi

python3 - "$local_port" <<'PY'
import base64
import os
import socket
import sys

port = int(sys.argv[1])
key = base64.b64encode(os.urandom(16)).decode()
with socket.create_connection(("127.0.0.1", port), timeout=5) as connection:
    request = (
        f"GET / HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
        f"Origin: http://127.0.0.1:{port}\r\n"
        "Upgrade: websocket\r\nConnection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
    )
    connection.sendall(request.encode())
    with connection.makefile("rb") as stream:
        status = stream.readline().split()
    if len(status) < 2 or status[1] != b"101":
        sys.exit("The OpenClaw WebSocket upgrade failed.")
PY

browser_url=$("${connection[@]}" "$arc" "$step" <<'REMOTE' | python3 -c '
import json, sys, urllib.parse
data = json.load(sys.stdin)
url = data.get("browserUrl", "")
parsed = urllib.parse.urlsplit(url)
if not data.get("ok") or parsed.netloc != "127.0.0.1:18789" or parsed.scheme != "http":
    sys.exit("OpenClaw did not return a local browser pairing link.")
session = data.get("arcSession", "")
if session.startswith(("agent:main:", "agent:manager:")):
    # The gateway serves a public viewer on direct requests to /chat/<agent>/<key>.
    query = [(k, v) for k, v in urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
             if k not in ("session", "face")]
    query.append(("session", session))
    parsed = parsed._replace(path="/chat", query=urllib.parse.urlencode(query))
# The browser bootstrap has its own WebSocket destination in the URL fragment.
local = f"127.0.0.1:{sys.argv[1]}"
fragment = urllib.parse.parse_qs(parsed.fragment, keep_blank_values=True)
if not fragment.get("bootstrapToken", [""])[0]:
    sys.exit("OpenClaw did not return a browser bootstrap token.")
fragment["gatewayUrl"] = [f"ws://{local}"]
print(parsed._replace(netloc=local, fragment=urllib.parse.urlencode(fragment, doseq=True)).geturl())
' "$local_port"
configure_openshell
"${sandbox_exec[@]}" openclaw dashboard --json --browser-only --no-open </dev/null | \
  python3 -c '
import json, pathlib, sys
data = json.load(sys.stdin)
data["arcSession"] = (pathlib.Path(sys.argv[1]) / "native-session.key").read_text().strip()
print(json.dumps(data))
' "$base"
REMOTE
)
if [[ "$check" == true ]]; then
  printf 'ARC Control UI HTTP, WebSocket and pairing URL verified on http://127.0.0.1:%s/chat\n' "$local_port"
  exit 0
fi
case $(uname -s) in
  Darwin) open "$browser_url" ;;
  Linux) xdg-open "$browser_url" ;;
  *) echo 'Opening a browser requires macOS or Linux.' >&2; exit 1 ;;
esac
unset browser_url
printf 'ARC OpenClaw is open in your browser. Keep this terminal open. Ctrl+C disconnects the browser tunnel.\n'
while kill -0 "$tunnel_pid" 2>/dev/null && kill -0 "$relay_pid" 2>/dev/null; do sleep 2; done
