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
  job=$("${connection[@]}" "$arc" 'read -r job _ < "$HOME/.local/share/arc-muse-openclaw/location"; printf "%s\n" "$job"')
fi
if [[ "$job" =~ ^[0-9]+_[0-9]+$ ]]; then
  job=$("${connection[@]}" "$arc" "scontrol show job -o $job" | awk 'NR==1 { sub(/^JobId=/, "", $1); print $1 }')
fi
[[ "$job" =~ ^[0-9]+$ ]] || { echo "Invalid ARC job ID" >&2; exit 1; }
step="srun --jobid=$job --overlap --nodes=1 --ntasks=1 bash -s"
if [[ "$status" == true ]]; then
  "${connection[@]}" "$arc" "$step" <<'REMOTE'
set -eu
export ARC_OPENCLAW_BASE="/tmp/arc-openshell-$USER-$SLURM_JOB_ID"
legacy_controller="$ARC_OPENCLAW_BASE/controller/gateway_loop.py"
if [[ ! -f "$legacy_controller" ]]; then legacy_controller="$ARC_OPENCLAW_BASE/visible-work-loop.py"; fi
export PYTHONPATH="$ARC_OPENCLAW_BASE/research"
if [[ ! -s "$ARC_OPENCLAW_BASE/native-session.key" ]]; then
  exec python3 "$legacy_controller" --status
fi
base="$ARC_OPENCLAW_BASE"
export XDG_CONFIG_HOME="$base/config" XDG_DATA_HOME="$base/data"
export XDG_STATE_HOME="$base/state" XDG_RUNTIME_DIR="$base/run"
export OPENSHELL_TELEMETRY_ENABLED=false
exec "$base/bin/openshell" -g arc sandbox exec --name "$(< "$base/sandbox.name")" \
  --no-login-shell --no-tty --workdir /sandbox/workspace -- \
  openclaw gateway call sessions.list --json --params '{"includeGlobal":true}' </dev/null
REMOTE
  exit
fi

temp_dir=$(mktemp -d)
relay_pid=
tunnel_pid=
cleanup() {
  for pid in "$tunnel_pid" "$relay_pid"; do
    if [[ -n "$pid" ]]; then kill "$pid" 2>/dev/null || true; fi
  done
  rm -f "$temp_dir/known_hosts" "$temp_dir/relay.log" "$temp_dir/ssh.log"
  rmdir "$temp_dir"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

"${connection[@]}" "$arc" "$step" > "$temp_dir/known_hosts" <<'REMOTE'
set -e
base="/tmp/arc-openshell-$USER-$SLURM_JOB_ID"
if test -s "$base/sandbox.name" && ! test -s "$base/visible-work-state.json" && ! test -s "$base/native-session.key"; then
  echo "ARC job $SLURM_JOB_ID is still starting. See $base/logs/bootstrap.log." >&2
  exit 1
fi
if test -s "$base/browser.port"; then cat "$base/browser.port"; else echo 28789; fi
if test -s "$base/browser.local-port"; then cat "$base/browser.local-port"; else echo 18789; fi
printf '%s ' "$(hostname -s)"
cut -d' ' -f1-2 /etc/ssh/ssh_host_ed25519_key.pub
REMOTE
{ read -r node_port; read -r local_port; read -r node key_type key; } < "$temp_dir/known_hosts"
[[ "$node" =~ ^[a-zA-Z0-9][a-zA-Z0-9.-]*$ && "$key_type" == ssh-ed25519 && "$node_port" =~ ^[0-9]{4,5}$ && "$local_port" =~ ^[0-9]{4,5}$ ]] || {
  echo "Could not verify the ARC node's SSH host key" >&2
  exit 1
}
printf '%s %s %s\n' "$node" "$key_type" "$key" > "$temp_dir/known_hosts"

"${connection[@]}" "$arc" "$step" > "$temp_dir/relay.log" 2>&1 <<'REMOTE' &
set -e
base="/tmp/arc-openshell-$USER-$SLURM_JOB_ID"
export XDG_CONFIG_HOME="$base/config" XDG_DATA_HOME="$base/data"
export XDG_STATE_HOME="$base/state" XDG_RUNTIME_DIR="$base/run"
export OPENSHELL_TELEMETRY_ENABLED=false
sandbox=pr76-live
port=28789
if test -s "$base/sandbox.name"; then read -r sandbox < "$base/sandbox.name"; fi
if test -s "$base/browser.port"; then read -r port < "$base/browser.port"; fi
exec "$base/bin/openshell" -g arc forward service "$sandbox" \
  --target-port 18789 --local "127.0.0.1:$port"
REMOTE
relay_pid=$!

ssh -N "${jump[@]}" -o BatchMode=yes -o ExitOnForwardFailure=yes \
  -o StrictHostKeyChecking=yes -o HostKeyAlgorithms=ssh-ed25519 \
  -o UserKnownHostsFile="$temp_dir/known_hosts" -o ServerAliveInterval=20 \
  -L "127.0.0.1:$local_port:127.0.0.1:$node_port" "$node_user@$node" \
  > "$temp_dir/ssh.log" 2>&1 &
tunnel_pid=$!

ready=false
for ((attempt=0; attempt<20; attempt++)); do
  if ! kill -0 "$relay_pid" "$tunnel_pid" 2>/dev/null; then break; fi
  if curl -fsS --max-time 2 "http://127.0.0.1:$local_port/chat" >/dev/null 2>&1; then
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

if [[ "$check" == true ]]; then
  printf 'ARC Control UI HTTP and WebSocket verified on http://127.0.0.1:%s/chat\n' "$local_port"
  exit 0
fi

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
print(urllib.parse.urlunsplit(parsed._replace(netloc=f"127.0.0.1:{sys.argv[1]}")))
' "$local_port"
set -e
base="/tmp/arc-openshell-$USER-$SLURM_JOB_ID"
export XDG_CONFIG_HOME="$base/config" XDG_DATA_HOME="$base/data"
export XDG_STATE_HOME="$base/state" XDG_RUNTIME_DIR="$base/run"
export OPENSHELL_TELEMETRY_ENABLED=false
sandbox=pr76-live
if test -s "$base/sandbox.name"; then read -r sandbox < "$base/sandbox.name"; fi
"$base/bin/openshell" -g arc sandbox exec --name "$sandbox" \
  --no-login-shell --no-tty --workdir /sandbox/workspace -- \
  openclaw dashboard --json --browser-only --no-open </dev/null | \
  python3 -c '
import json, pathlib, sys
data = json.load(sys.stdin)
base = pathlib.Path(sys.argv[1])
native = base / "native-session.key"
legacy = base / "visible-work-state.json"
if native.is_file():
    data["arcSession"] = native.read_text().strip()
elif legacy.is_file():
    data["arcSession"] = json.loads(legacy.read_text()).get("session_key", "")
print(json.dumps(data))
' "$base"
REMOTE
)
open "$browser_url"
unset browser_url
printf 'ARC OpenClaw is open in your browser. Keep this terminal open. Ctrl+C disconnects the browser tunnel.\n'
wait "$tunnel_pid"
