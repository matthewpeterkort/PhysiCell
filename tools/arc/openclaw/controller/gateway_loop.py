#!/usr/bin/env python3
"""Connect the allocation's experiment scheduler to OpenShell, OpenClaw and the CUDA runner."""
import argparse
import errno
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import uuid

from experiment_store import ExperimentStore

BASE = Path(os.environ["ARC_OPENCLAW_BASE"])
SANDBOX = os.environ.get("ARC_OPENCLAW_SANDBOX", "pr76-live")
RESEARCH = Path(__file__).resolve().parents[1] / "research"
STATE = BASE / "visible-work-state.json"
STORE = ExperimentStore(BASE)
STATUS = BASE / "research-status.json"
STOP = BASE / "visible-work-loop.stop"
COMPACT_REQUEST = BASE / "compact.request"
RECOVERY_RESERVE = BASE / "disk-recovery.reserve"
ALLOCATION_END = os.environ.get("SLURM_JOB_END_TIME", "")
ALLOCATION_END = int(ALLOCATION_END) if ALLOCATION_END.isdecimal() else 0
BACKUP_TIME = ALLOCATION_END - 600
MIB = 1024 ** 2
SESSION = "agent:main:main"
COMPACTION_CONTEXT_PERCENT = 70
COMPACTION_RPC_TIMEOUT = 3600
COMPACTION_RETRY_SECONDS = 60
SMOKE_REPLY = "ARC_REPRODUCTION_READY"
DISK_RECOVERY_MESSAGE = (
    "Recover workspace NVMe space under the retention rules in research/overnight-handoff.md. "
    "Preserve the active decision, cache, code and evidence. Remove only disposable files. "
    "Set disk_recovery to continue or exhausted in handoff.json."
)
PUBLISH_BRIEF = """
import json, os, sys, tempfile
from pathlib import Path
target = Path('/sandbox/.openclaw/research/current-work.json')
payload = ''.join(sys.argv[1:])
with tempfile.NamedTemporaryFile(mode='w', dir=target.parent, delete=False) as f:
    f.write(payload)
os.replace(f.name, target)
print('true')
"""
BATCH_PYTHON = "/opt/physicell-venv/bin/python"
INITIALIZE_SANDBOX = """
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

base = Path('/sandbox/.openclaw')
research = base / 'research'
project, files = json.loads(''.join(sys.argv[1:]))
revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
if revision != project['revision']:
    raise ValueError(f'Checkout is at {revision}, expected {project["revision"]}')
gpus = subprocess.check_output(
    ['nvidia-smi', '--query-gpu=uuid,name', '--format=csv,noheader'], text=True
).strip().splitlines()
if gpus != [project['gpu_uuid'] + ', NVIDIA A40']:
    raise ValueError(f'Expected the assigned NVIDIA A40, found {gpus}')

manifest = base / 'reproduction-project.json'
if manifest.exists():
    if json.loads(manifest.read_text()) != project:
        raise ValueError('Sandbox is assigned to a different reproduction')
elif any((base / name).exists() for name in files):
    raise ValueError('Sandbox already contains reproduction state')

research.mkdir(parents=True, exist_ok=True)
for name, content in {manifest.name: json.dumps(project, indent=2) + '\\n', **files}.items():
    destination = base / name
    if destination.exists():
        continue
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=destination.parent,
                                     delete=False) as output:
        output.write(content)
    os.replace(output.name, destination)
print(json.dumps({'initialized': True}))
"""
READ_STATUS = """
import fcntl
import json
from pathlib import Path
import shutil
import subprocess

research = Path('/sandbox/.openclaw/research')
path = research / 'handoff.json'
try:
    recovery = json.loads(path.read_text()) if path.stat().st_size <= 16384 else {}
except (OSError, ValueError, RecursionError):
    recovery = {}
if not isinstance(recovery, dict):
    recovery = {}
def cuda_runner_active():
    try:
        with Path('build/.verified-cuda.lock').open('rb') as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except FileNotFoundError:
        pass
    for command in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            args = command.read_bytes().split(bytes((0,)))
        except OSError:
            continue
        if any(arg.rsplit(b'/', 1)[-1] == b'run-verified-cuda.py' for arg in args[:3]):
            return True
        if b'--execute' in args[:4] and any(arg.endswith(b'/research-batch.py') for arg in args[:3]):
            return True
    return False

attempts = {'fresh': 0, 'reused': 0, 'failed': 0, 'cached_builds': 0}
latest = None
verified = 0
for result in research.glob('*/result.json'):
    try:
        record = json.loads(result.read_text())
        if not isinstance(record, dict) or not record.get('work_id'):
            continue
        attempts['cached_builds'] += int(record.get('build_reused') is True)
        attempts['reused'] += int(record.get('status') == 'reused')
        attempts['failed'] += int(record.get('status') in ('simulation-failed', 'build-failed', 'inputs-changed'))
        if record.get('build_exit') == 0 and record.get('simulation_exit') == 0 and record.get('binary_sha256'):
            verified += 1
            attempts['fresh'] += 1
            stamp = result.stat().st_mtime_ns
            latest = max(latest or stamp, stamp)
    except (OSError, ValueError):
        continue
print(json.dumps(dict(
    revision=subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], text=True).strip(),
    workspace_free_bytes=shutil.disk_usage(Path.cwd()).free,
    cuda_runner_active=cuda_runner_active(),
    disk_recovery=recovery.get('disk_recovery'),
    verified_runs=verified, latest_verified_run=latest, attempts=attempts,
)))
"""
CLEAN_TURN_SCRATCH = """
import json
from pathlib import Path
import shutil

scratch = Path("/sandbox/workspace/build/turn-scratch")
if scratch.resolve() != scratch:
    raise ValueError("Refusing cleanup through a symlink in the scratch path")
if scratch.exists():
    shutil.rmtree(scratch)
print(json.dumps({"cleaned": True}))
"""


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    os.chmod(tmp, 0o600)
    tmp.replace(path)


def publish_session(state):
    # Browser discovery only. Queue, outbox and recovery come exclusively from SQLite.
    pointer = {k: state[k] for k in ("session_key", "session_id", "project") if k in state}
    write_json(STATE, dict(pointer, database=STORE.path.name))


def save(state):
    STORE.save(state)
    if not STATE.exists():
        publish_session(state)


def load_state():
    current = STORE.load()
    if current is not None:
        try:
            pointer = json.loads(STATE.read_text()) if STATE.stat().st_size <= 8192 else {}
        except (OSError, ValueError):
            pointer = {}
        if (not isinstance(pointer, dict) or pointer.get("database") != STORE.path.name
                or any(pointer.get(k) != current.get(k) for k in ("session_key", "session_id", "project"))):
            publish_session(current)
        return current
    if STATE.exists():
        raise RuntimeError("Missing experiment database. Refusing to start a second session.")
    return None


def maintain_recovery_reserve():
    free = shutil.disk_usage(BASE).free
    if free < 64 * MIB:
        RECOVERY_RESERVE.unlink(missing_ok=True)
    elif free >= 256 * MIB and not RECOVERY_RESERVE.exists():
        with RECOVERY_RESERVE.open("xb") as reserve:
            try:
                os.posix_fallocate(reserve.fileno(), 0, 32 * MIB)
            except OSError as exc:
                RECOVERY_RESERVE.unlink(missing_ok=True)
                if exc.errno != errno.ENOSPC:
                    raise


def report(phase, event=None, run=None, work=None):
    try:
        status = json.loads(STATUS.read_text())
    except (OSError, ValueError):
        status = {}
    now = time.time()
    if event is None and now - status.get("evidence_observed_at", 0) >= 60:
        try:
            event = sandbox("/usr/bin/python3.12", "-c", READ_STATUS)
        except (subprocess.SubprocessError, ValueError):
            pass
    if event is not None:
        for key in ("revision", "verified_runs", "latest_verified_run", "workspace_free_bytes", "attempts"):
            status[key] = event.get(key)
        status["evidence_observed_at"] = now
    if status.get("phase") != phase:
        status["phase_since"] = now
    events = (run or {}).get("events", [])
    if events:
        latest = events[-1]
        status["last_gateway_event"] = {"stream": latest.get("stream"), "ts": latest.get("ts")}
    status.update(phase=phase, observed_at=now)
    if ALLOCATION_END:
        status["allocation"] = {
            "end": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ALLOCATION_END)),
            "backup_window": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(BACKUP_TIME)),
            "seconds_before_backup": max(0, int(BACKUP_TIME - now)),
        }
    if work is not None:
        status["work"] = work
    active_work = status.get("work") or {}
    if active_work and event and "benchmarks" in event:
        active_work["benchmarks"] = event["benchmarks"]
    if active_work.get("started_at"):
        active_work["active_seconds"] = max(0, round(now - active_work["started_at"]))
    try:
        write_json(STATUS, status)
    except OSError as exc:
        if exc.errno != errno.ENOSPC:
            raise


def sandbox(*args, timeout=30, heartbeat=None):
    # OpenShell exec inherits the gateway's node-wide affinity. Use the Slurm task's CPU set.
    affinity = []
    if os.environ.get("SLURM_JOB_ID"):
        affinity = ["taskset", "-c", ",".join(map(str, sorted(os.sched_getaffinity(0))))]
    cmd = [
        str(BASE / "bin/openshell"), "-g", "arc", "sandbox", "exec",
        "--name", SANDBOX, "--no-login-shell", "--no-tty",
        "--workdir", "/sandbox/workspace", "--", *affinity, *args,
    ]
    if heartbeat is None:
        # The relay limits the whole exec request, even with small individual arguments.
        transport = {"stdin": subprocess.DEVNULL}
        if args[0] in ("/usr/bin/python3.12", BATCH_PYTHON) and sum(map(len,args)) > 24000:
            transport = {"input": json.dumps(args[1:], ensure_ascii=True)}
            cmd[-len(args):] = [args[0], "-c", "import json,os,sys; os.execv(sys.executable, [sys.executable, *json.load(sys.stdin)])"]
        output = subprocess.check_output(cmd, **transport, stderr=subprocess.PIPE,
                                         text=True, timeout=timeout)
        event = json.loads(output)
        return event
    # Keep reporting during a single long RPC. A timed communicate call leaves
    # the same client attached to the original request.
    deadline = time.monotonic() + timeout
    with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True) as process:
        while True:
            try:
                output, errors = process.communicate(timeout=min(30, deadline - time.monotonic()))
                break
            except subprocess.TimeoutExpired:
                if time.monotonic() >= deadline:
                    process.kill()
                    process.communicate()
                    raise
                heartbeat()
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, cmd, output, errors)
        return json.loads(output)


def call(method, params):
    return sandbox("openclaw", "gateway", "call", method, "--json", "--params", json.dumps(params))


def waiting_for_command(row):
    return (bool(row.get("backgroundProcessCount")) or row.get("waitingForBackgroundProcess") is True
            or "background-command" in (row.get("yieldWaitReasons") or []))


def step(state):
    session = state.get("session_key", SESSION)
    history = call("chat.history", {"sessionKey": session, "limit": 1,
                                    "inputRunIds": [state["run_id"]]})
    if history.get("sessionId") != state["session_id"]:
        report("session-changed")
        raise RuntimeError("Session changed; waiting for operator review")
    receipt = next((r for r in history.get("inputReceipts", []) if r.get("runId") == state["run_id"]), {})
    run = history.get("inFlightRun")
    if state.get("needs_send") and receipt.get("state") in ("pending", "consumed"):
        state["needs_send"] = False
        save(state)
    if receipt.get("state") == "pending":
        report("queued", run=run)
        return
    if run is not None:
        compaction = next((e for e in reversed(run.get("events", []))
                           if e.get("stream") == "compaction"), {})
        phase = "compacting" if (compaction.get("data") or {}).get("phase") == "start" else "running"
        report(phase, run=run)
        if (phase == "running" and not STOP.exists() and run.get("runId")==state["run_id"]
                and receipt.get("state")=="consumed" and not state.get("waiting_for_disk")
                and not waiting_for_command(history.get("sessionInfo") or {})
                and state.get("compaction_inflight_until",0)<=time.time()):
            study_step(state,state.get("event") or {},{},inline=True)
        return
    if receipt.get("state") != "consumed":
        if not receipt and state.get("needs_send"):
            submit(state)
            return
        report("receipt-unavailable")
        raise RuntimeError("Continuation receipt unknown or cancelled")
    pending = history.get("pendingInputs") or {}
    if isinstance(pending, dict) and pending.get("queuedCount", 0):
        report("queued")
        return
    if waiting_for_command(history.get("sessionInfo") or {}):
        report("waiting-for-background-command")
        return
    info = call("sessions.list", {"includeGlobal": True})
    rows = info.get("sessions", [])
    row = next((row for row in rows if row.get("key") == session), {})
    if row.get("sessionId") != state["session_id"] or row.get("hasActiveRun") is not False:
        report("running" if row.get("hasActiveRun") else "session-unavailable")
        return
    if "manager_session" in state:
        from manager import capture_turn
        if capture_turn(state,history,call):
            save(state)
    if any(waiting_for_command(session_row) for session_row in rows
           if session_row.get("key") == session or session_row.get("hasActiveRun")):
        report("waiting-for-background-command")
        return
    event = sandbox("/usr/bin/python3.12", "-c", READ_STATUS)
    background_active = event.get("cuda_runner_active") or any(
        row.get("key", "").startswith("agent:main:") and row.get("hasActiveRun")
        for row in rows
    )
    if state.get("compaction_inflight_until", 0) > time.time():
        report("compacting", event)
        return
    if not background_active and state.get("last_cleanup_run_id") != state["run_id"]:
        sandbox("/usr/bin/python3.12", "-c", CLEAN_TURN_SCRATCH)
        state["last_cleanup_run_id"] = state["run_id"]
        save(state)
        if event.get("workspace_free_bytes") == 0:
            event = sandbox("/usr/bin/python3.12", "-c", READ_STATUS)
    if event.get("workspace_free_bytes") == 0 or event.get("disk_recovery") == "continue":
        previous = state.get("event") or {}
        next_recovery_step = (event.get("disk_recovery") == "continue" and
                              event.get("workspace_free_bytes", 0) > previous.get("workspace_free_bytes", 0))
        if not background_active and (not state.get("waiting_for_disk") or next_recovery_step):
            state["waiting_for_disk"] = True
            report("recovering-disk-space", event)
            dispatch(state, event, DISK_RECOVERY_MESSAGE, disk_recovery=True)
            return
        report("waiting-for-disk-space", event)
        return
    try:
        compact_request = COMPACT_REQUEST.stat().st_mtime_ns
    except FileNotFoundError:
        compact_request = 0
    if compact_request > state.get("served_compact_request", 0):
        if background_active:
            report("waiting-for-background-work", event)
        elif compact_session(state, event, on_demand=True):
            state["served_compact_request"] = compact_request
            save(state)
        return
    if background_active:
        report("waiting-for-background-work", event)
        return
    if needs_compaction(row) and not compact_session(state, event):
        return
    if state.pop("waiting_for_disk", None):
        save(state)
    study_step(state, event, row)


def needs_compaction(row):
    used, limit = row.get("totalTokens"), row.get("contextTokens")
    return type(used) is int and type(limit) is int and limit > 0 and (
        used * 100 >= limit * COMPACTION_CONTEXT_PERCENT
    )


def compact_session(state, event, *, on_demand=False):
    now = time.time()
    if now < state.get("compaction_retry_at", 0):
        report("waiting-for-compaction-retry", event)
        return False
    session = state.get("session_key", SESSION)
    state["compaction_inflight_until"] = now + COMPACTION_RPC_TIMEOUT + 60
    save(state)
    report("compacting", event)
    try:
        reply = sandbox("openclaw", "sessions", "compact", session, "--json",
                        "--timeout", str(COMPACTION_RPC_TIMEOUT * 1000),
                        timeout=COMPACTION_RPC_TIMEOUT + 30,
                        heartbeat=lambda: report("compacting", event))
    except subprocess.CalledProcessError as exc:
        state.pop("compaction_inflight_until", None)
        state["compaction_retry_at"] = time.time() + COMPACTION_RETRY_SECONDS
        save(state)
        report("waiting-for-compaction-retry", event)
        print(f"Compaction failed for {session} (exit {exc.returncode}); retaining session", flush=True)
        return False
    state.pop("compaction_inflight_until", None)
    state["compaction_retry_at"] = time.time() + COMPACTION_RETRY_SECONDS
    save(state)
    updated = next((r for r in call("sessions.list", {"includeGlobal": True})["sessions"]
                    if r["key"] == session), {})
    if updated.get("sessionId") != state["session_id"] or updated.get("hasActiveRun") is not False:
        raise RuntimeError("Waiting for the compacted session to become idle")
    result = reply.get("result") or {}
    before, after = result.get("tokensBefore"), result.get("tokensAfter")
    limit = updated.get("contextTokens")
    success = (
        reply.get("ok") is True and reply.get("compacted") is True and reply.get("key") == session
        and type(before) is int and type(after) is int and 0 <= after < before
        and (on_demand or (type(limit) is int and after * 100 < limit * COMPACTION_CONTEXT_PERCENT))
    )
    if success:
        print(f"Compacted {session} in place: {before} -> {after} tokens", flush=True)
        state.pop("compaction_retry_at", None)
        save(state)
        report("compacted", event)
    else:
        print(f"Compaction did not reclaim context for {session}; retaining session", flush=True)
        report("waiting-for-compaction-retry", event)
    return success or (on_demand and reply.get("ok") is True and reply.get("compacted") is False
                       and not needs_compaction(updated))


def dispatch(state, event, message, *, disk_recovery=False):
    run_id = f"{state['project']['id']}-visible-{uuid.uuid4()}"
    state.pop("brief", None)
    if "study" in state and not disk_recovery:
        state["brief"] = state["study"]["worker"]
    payload = {"sessionKey": state.get("session_key", SESSION), "message": message, "idempotencyKey": run_id,
               "queueMode": "followup", "timeoutMs": 3600000}
    state.update(run_id=run_id, event=event, sent_at=time.time(), payload=payload, needs_send=True)
    save(state)
    submit(state)


def publish_brief(brief):
    payload = json.dumps(brief, ensure_ascii=True, separators=(",", ":"))
    sandbox("/usr/bin/python3.12", "-c", PUBLISH_BRIEF,
            *(payload[i:i + 24000] for i in range(0, len(payload), 24000)))


def submit(state):
    if state.get("brief"):
        publish_brief(state["brief"])
    accepted = call("chat.send", state["payload"])
    if accepted.get("status") == "error" or not accepted.get("runId"):
        raise RuntimeError("Gateway did not accept the continuation")
    state["needs_send"] = False
    save(state)
    print("Submitted visible continuation", state["run_id"], flush=True)


def study_step(state, event, row, inline=False):
    from workflow import dispatch_next
    # Structured studies never import worker-authored scores or legacy plans.
    event = {k:v for k,v in event.items() if k not in ("benchmarks", "panels", "references", "targets", "queue")}
    # Drain immediately runnable transitions. Recheck the gateway before another poll.
    deadline = time.monotonic() + 8
    while not STOP.exists():
        ready = dispatch_next(state, event, row, sandbox=sandbox, save=save, report=report, dispatch=dispatch,
                              backup_time=BACKUP_TIME if ALLOCATION_END else 0,
                              publish=publish_brief if inline else None,
                              gateway=call if "manager_session" in state and not state.get("waiting_for_disk") else None)
        if not ready or time.monotonic() >= deadline:
            break


def initialize(args):
    project = {"id": args.init, "title": args.title.strip(), "source": args.source.strip(),
               "revision": args.revision, "gpu_uuid": args.gpu_uuid, "sandbox": SANDBOX}
    project["controller"] = "structured"
    state = load_state()
    if state is not None:
        if state.get("project") != project:
            raise ValueError("Controller directory is assigned to a different reproduction")
        return state
    files = {"reproduction-goal.md": (RESEARCH / "study-guide.md").read_text()}
    for name in ("study_protocol.py", "study_worker.py", "study-guide.md", "paper_sources.py",
                 "study_resume.py", "overnight-handoff.md", "build-physicell-cuda.py",
                 "decision_evidence.py", "research_ids.py", "research-batch.py",
                 "run-verified-cuda.py"):
        files["research/" + name] = (RESEARCH / name).read_text()
    # OpenShell limits each argument to 32 KiB, including multi-byte source text.
    payload = json.dumps([project, files], ensure_ascii=True)
    sandbox("/usr/bin/python3.12", "-c", INITIALIZE_SANDBOX,
            *(payload[i:i + 24000] for i in range(0, len(payload), 24000)))
    restored=None
    if os.environ.get("ARC_RESUME_JOB"):
        restored=sandbox(BATCH_PYTHON,"/sandbox/.openclaw/research/study_resume.py",
                         json.dumps(project),os.environ["ARC_RESUME_JOB"],timeout=240)
        print("Restored study",restored["resume"],flush=True)
    session = f"agent:main:{project['id']}"
    call("sessions.create", {"key": session, "agentId": "main", "displayName": project["title"],
                             "idempotencyKey": f"{project['id']}-initial-session"})
    history = call("chat.history", {"sessionKey": session, "limit": 1})
    if not history.get("sessionId") or history.get("inFlightRun") or history.get("messages"):
        raise RuntimeError("Expected an empty, idle research session")
    state = {"project": project, "session_key": session, "session_id": history["sessionId"]}
    event = sandbox("/usr/bin/python3.12", "-c", READ_STATUS)
    if getattr(args, "smoke", False):
        dispatch(state, event, f"Reply with exactly {SMOKE_REPLY}.")
    else:
        from study_protocol import new_study
        state["study"] = restored or new_study(project)
        study_step(state, event, {})
    return state


def verify_smoke(state):
    params = {"sessionKey": state["session_key"], "limit": 8, "inputRunIds": [state["run_id"]]}
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        history = call("chat.history", params)
        consumed = any(receipt.get("state") == "consumed" and receipt.get("runId") == state["run_id"]
                       for receipt in history.get("inputReceipts", []))
        if consumed and not history.get("inFlightRun"):
            for message in history.get("messages", []):
                if message.get("role") != "assistant":
                    continue
                content = message.get("content", [])
                if isinstance(content, str):
                    content = [{"type": "text", "text": content}]
                if any(block.get("type") == "text" and block.get("text", "").strip() == SMOKE_REPLY
                       for block in content):
                    print(f"Verified fresh OpenClaw session {state['session_key']} and Muse reply", flush=True)
                    return
        time.sleep(2)
    raise RuntimeError("Fresh OpenClaw session did not return the expected Muse reply")


def main(args):
    with (BASE / "visible-work-loop.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if STOP.exists():
            return
        maintain_recovery_reserve()
        state = initialize(args) if args.init is not None else load_state()
        if state is None:
            raise RuntimeError("Missing experiment store. Initialize this allocation first.")
        if state.get("project", {}).get("sandbox", SANDBOX) != SANDBOX:
            raise ValueError("ARC_OPENCLAW_SANDBOX does not match the saved project")
        if args.smoke:
            verify_smoke(state)
            return
        if "study" in state and "manager_session" not in state:
            from manager import ensure_session
            ensure_session(state,call)
            state["study"].pop("manager",None)
            save(state)
        last_error = None
        while not STOP.exists():
            try:
                maintain_recovery_reserve()
                step(state)
                last_error = None
            except Exception as exc:
                if str(exc) != last_error:
                    print("Waiting:", exc, flush=True)
                    last_error = str(exc)
                # A failed commit cannot advance an experiment or acknowledge its delivery.
                state = STORE.load() or state
            time.sleep(1 if state.get("study",{}).get("inline") else 5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--status", action="store_true")
    action.add_argument("--init", metavar="PROJECT_ID")
    action.add_argument("--compact", action="store_true", help="Queue in-place compaction of the active research chat")
    parser.add_argument("--title")
    parser.add_argument("--source", help="DOI, paper URL, or an authorized local path in the sandbox")
    parser.add_argument("--revision", help="Full Git commit of the starting checkout")
    parser.add_argument("--gpu-uuid", help="UUID of the allocated NVIDIA A40")
    parser.add_argument("--smoke", action="store_true", help="Verify a fresh chat through the model, then exit")
    args = parser.parse_args()
    if args.smoke and args.init is None:
        parser.error("--smoke requires --init")
    if args.compact:
        session = json.loads(STATE.read_text()).get("session_key", SESSION)
        COMPACT_REQUEST.touch()
        print(f"Queued in-place compaction for {session}")
    elif args.status:
        status = json.loads(STATUS.read_text())
        if (status.get("work") or {}).get("study"):
            status = {"progress": status["work"]["study"], **status}
        status["heartbeat_age_seconds"] = round(time.time() - status["observed_at"], 1)
        status["stale"] = status["heartbeat_age_seconds"] > 120
        print(json.dumps(status, indent=2))
    else:
        if args.init is not None and (
            not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,31}", args.init)
            or not all(value and value.strip() for value in (args.title, args.source))
            or not re.fullmatch(r"[0-9a-f]{40}", args.revision or "")
            or not re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", args.gpu_uuid or "")
            or SANDBOX == "pr76-live"
        ):
            parser.error("--init requires a project slug, title, source, full commit, GPU UUID, "
                         "and a fresh ARC_OPENCLAW_SANDBOX")
        main(args)
