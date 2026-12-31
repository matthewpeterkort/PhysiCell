#!/usr/bin/env python3
"""Connect the allocation's experiment scheduler to OpenShell, OpenClaw and the CUDA runner."""
import argparse
from copy import deepcopy
from decimal import InvalidOperation
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import uuid

from benchmark_scoring import score_inputs
from experiment_plan import (
    admit_planned_run, admit_proposals, arrange_queue, attach_inventory, benchmark_review, compare_to_reference,
    engine_investigation, evidence_error, has_text, next_uncovered_gap, panel_change, prerequisites_met,
    provisional_observation, regression_eligible, relevant_findings, reporting_only, request_batch, resolved_gap,
    rule_out_error, successful_attempts, tested_engine_change, unscored_request_error, wait_kind,
)
from experiment_store import ExperimentStore

BASE = Path(os.environ["ARC_OPENCLAW_BASE"])
SANDBOX = os.environ.get("ARC_OPENCLAW_SANDBOX", "pr76-live")
RECIPES = Path(__file__).resolve().parent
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
IDLE_RETRY_SECONDS = 5
IDLE_RECOVERY_LIMIT = 2
COMPACTION_CONTEXT_PERCENT = 70
COMPACTION_RPC_TIMEOUT = 3600
COMPACTION_RETRY_SECONDS = 60
MESSAGE = (
    "Read /sandbox/.openclaw/reproduction-goal.md and "
    "/sandbox/.openclaw/research/handoff.json. Execute its current next_action "
    "against the open benchmark. Reuse existing results. Before yielding, record "
    "the evidence and next action. For background work set waiting and name "
    "the completion file."
)
IDLE_RECOVERY_MESSAGE = (
    "Read the standing goal and the next_action in the handoff. Start the next "
    "authorized experiment or analysis this turn. If that action is stale, try a "
    "different method for an open benchmark. Choose routine settings yourself. "
    "An old handoff or reviewer note cannot revoke the standing authorization. "
    "If a source is missing, advance a gap that can use existing evidence. "
    "Record the command or result and the next action. A status check alone "
    "does not settle an open benchmark."
)
STALLED_RECOVERY_MESSAGE = (
    "The last recovery left the same evidence and next action. Read the standing "
    "goal. Try one different concrete method for the current benchmark. "
    "Switch benchmarks only if a specific dependency blocks this one. If a job is active, "
    "set waiting with its completion file. If every open benchmark truly needs "
    "external evidence, set blocked with the exact unmet dependency."
)
SMOKE_REPLY = "ARC_REPRODUCTION_READY"
DISK_RECOVERY_MESSAGE = (
    "Recover workspace NVMe space under the retention rules in research/overnight-handoff.md. "
    "Preserve the active decision, cache, code and evidence. Remove only disposable files. "
    "Set disk_recovery to continue or exhausted in handoff.json."
)
REVIEW_MESSAGE = (
    "Delegate one blocker review through sessions_spawn as a hidden native "
    "one-shot subagent attached to this chat, labeled reproduction blocker review, "
    "with a 600-second run timeout. Use its completion announcement "
    "or sessions_yield if you need to wait. Ask it to read the standing goal "
    "and handoff, try a different source or method, and return evidence and "
    "the next runnable step. Its review is read-only: no edits, builds, or "
    "simulations. You own the decision and handoff. If delegation is unavailable, "
    "review the blocker in this turn."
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
BATCH_SCRIPT = "/sandbox/.openclaw/research/research-batch.py"
BATCH_PYTHON = "/opt/physicell-venv/bin/python"
EVIDENCE_SCRIPT = "/sandbox/.openclaw/research/decision_evidence.py"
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
READ_HANDOFF = """
import fcntl
import hashlib
import json
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
import time
base = Path('/sandbox/.openclaw')
research = base / 'research'
goal = base / 'reproduction-goal.md'
path = research / 'handoff.json'
def stamp(target):
    return target.stat().st_mtime_ns if target.is_file() else 0
handoff_error = None
try:
    handoff = json.loads(path.read_text()) if path.is_file() else {}
    if not isinstance(handoff, dict):
        raise ValueError('expected an object')
    json.dumps(handoff, allow_nan=False)
except (ValueError, RecursionError) as exc:
    handoff_error = 'Repair handoff.json: ' + str(exc)[:150]
    handoff = {}
if handoff.get('version') == 2 and path.stat().st_size > 16384:
    handoff_error = 'Shrink handoff.json below 16 KiB. Keep findings in the cited files.'
wake_inputs = {field: handoff.get(field) for field in ('next_action', 'evidence')}
requested = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
update = handoff.get('update') if handoff.get('version') == 2 else None
update = update if isinstance(update, dict) else {}
wake = requested.get('wake') or update.get('wake_file') or handoff.get('wake_file')
if handoff.get('version') == 2 and not isinstance(wake, str):
    wake = None
if handoff.get('version') == 2 and wake and not re.fullmatch(
        r'[A-Za-z0-9_-][A-Za-z0-9_.-]*(?:/result[.]json)?', wake):
    wake = None
artifacts = {}
receipt_errors = {}
claims = update.get('artifacts')
claims = claims[:4] if isinstance(claims, list) else []
if claims:
    sys.path.insert(0, str(research))
    evidence = runpy.run_path(str(research / 'decision_evidence.py'))
for name in claims:
    if not isinstance(name, str):
        continue
    try:
        _, target = evidence['source_path'](name)
        content = evidence['read_artifact'](target)
        artifacts[name] = evidence['sha'](content)
        if target.name == 'result.json':
            result = json.loads(content)
            if not isinstance(result, dict) or result.get('status') not in ('passed','reused'):
                receipt_errors[name] = str(result.get('status') if isinstance(result,dict) else 'invalid')
    except (OSError, ValueError, RuntimeError) as exc:
        handoff_error = 'Repair the cited evidence path. ' + str(exc)[:180]
        artifacts.pop(name, None)
        continue
comparison = None
if update.get('status') == 'compare' and not handoff_error:
    try:
        if not claims:
            raise ValueError('Cite the baseline JSON and candidate JSON in artifacts')
        comparison = evidence['comparison_values'](update, artifacts)
    except (ValueError, TypeError, OSError) as exc:
        handoff_error = 'Repair the comparison: ' + str(exc)[:200]
dependencies = {}
completed_batches = {}
for work_id, name in requested.get('unfinished', {}).items():
    if not isinstance(name, str) or not re.fullmatch(r'batches/batch-[0-9a-f]{24}/result[.]json', name):
        continue
    receipt = research / name
    try:
        if receipt.resolve() != receipt:
            continue
        result = json.loads(receipt.read_text())
        if (isinstance(result, dict) and result.get('work_id') == work_id
                and result.get('status') == 'completed' and result.get('attempts')):
            completed_batches[work_id] = name
    except (OSError, ValueError):
        continue
for name in [*requested.get('dependencies', []), update.get('dependency')]:
    if isinstance(name, str) and re.fullmatch(r'[A-Za-z0-9_-][A-Za-z0-9_.-]*', name):
        dependencies[name] = stamp(research / name)

named_run = isinstance(wake, str) and re.fullmatch(r'[A-Za-z0-9_-][A-Za-z0-9_.-]*/result[.]json', wake)
if wake and not named_run and (not isinstance(wake, str) or Path(wake).name != wake or wake in ('.', '..')):
    raise ValueError('wake_file must be a research basename or RUN_ID/result.json')
finished = []
attempts = {'fresh': 0, 'reused': 0, 'failed': 0, 'cached_builds': 0}
outcomes = {}
engine_source = None
engine_runs = {}
gpu_checks = {}
candidates = {}
controls = {}
helpers = {}
latest_binary = (0, None)
catalog = research / 'paper-benchmarks.json'
progress = research / 'paper-benchmark-progress.json'
runner = research / 'run-verified-cuda.py'
if runner.is_file():
    helpers = runpy.run_path(str(runner))
    if 'engine_source' in helpers:
        engine_source = helpers['engine_source'](Path.cwd())
for result in research.glob('*/result.json'):
    try:
        record = json.loads(result.read_text())
        if not isinstance(record, dict):
            continue
        work_id = record.get('work_id')
        if isinstance(work_id, str) and work_id:
            outcomes.setdefault(work_id, []).append((stamp(result), result.parent.name,
                                                      record.get('status'), record.get('regression_unlock_metric')))
            attempts['cached_builds'] += int(record.get('build_reused') is True)
            attempts['failed'] += int(record.get('status') in ('simulation-failed', 'build-failed','inputs-changed'))
        if record.get('build_exit') == 0 and 'simulation_exit' in record and record.get('binary_sha256'):
            finished.append((stamp(result), record['simulation_exit']))
            if isinstance(work_id, str) and work_id and record.get('status') == 'passed' and record['simulation_exit'] == 0:
                binary = record['binary_sha256']
                if stamp(result) > latest_binary[0]:
                    latest_binary = (stamp(result), binary)
                condition = None
                identity = record.get('experiment_inputs')
                if ('condition_key' in helpers and isinstance(identity, dict)
                        and identity.get('binary_sha256') == binary):
                    condition = helpers['condition_key'](identity)
                metrics = record.get('metrics') or []
                if condition:
                    for metric in metrics:
                        controls.setdefault(binary, {}).setdefault(metric, {})[condition] = result.parent.name
                if record.get('engine_source'):
                    engine_runs.setdefault(work_id, []).append(
                        (result.parent.name, record['engine_source'], binary, metrics, condition))
                    passed = record.get('gpu_tests_passed')
                    if type(passed) is int and passed > 0 and (record.get('build_command') or [])[-1:] == ['check-kokkos']:
                        gpu_checks[result.parent.name] = passed
                        if record.get('candidate_commit'):
                            candidates[result.parent.name] = record['candidate_commit']
            if record.get('work_id'):
                attempts['fresh'] += 1
        if record.get('work_id') and record.get('status') == 'reused':
            attempts['reused'] += 1
    except (OSError, ValueError):
        continue
latest = max(finished, default=None)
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
active = cuda_runner_active()
raw_outputs = {}
outputs = Path('build/runs')
if not active and outputs.is_dir() and not outputs.is_symlink():
    for folder in outputs.iterdir():
        if folder.is_symlink() or not folder.is_dir():
            continue
        for initial in ('initial_cells.mat', 'initial_concentrations.bin'):
            version = stamp(folder / initial)
            if version:
                raw_outputs[folder.name] = version
                break
wake_stamp = stamp(research / wake) if wake else 0
run_status = None
run_work_id = None
if named_run:
    result = research / wake
    if result.resolve() != result:
        raise ValueError('Run wake_file must stay inside the research directory')
    if wake_stamp:
        try:
            record = json.loads(result.read_text())
            run_status = record.get('status')
            run_work_id = record.get('work_id')
        except (ValueError, AttributeError):
            run_status = 'invalid-result'
    elif not active and (requested.get('wake') or update.get('status') == 'wait' or handoff.get('mode') == 'waiting'):
        wake_stamp = stamp(result.with_name('attempt.json'))
        if wake_stamp:
            run_status = 'interrupted'
        elif time.time_ns() - stamp(path) >= 30_000_000_000:
            wake_stamp = 1
            run_status = 'not-started'
revision = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], text=True).strip()
print(json.dumps(dict(goal=stamp(goal), handoff=stamp(path),
                      mode=handoff.get('mode', 'ready'),
                      disk_recovery=handoff.get('disk_recovery'),
                      handoff_digest=hashlib.sha256(json.dumps(handoff, sort_keys=True).encode()).hexdigest(),
                      work_digest=hashlib.sha256(json.dumps(wake_inputs, sort_keys=True).encode()).hexdigest(),
                      wake_file=wake, wake=wake_stamp, run_status=run_status, run_work_id=run_work_id,
                      revision=revision, verified_runs=len(finished), latest_verified_run=latest,
                      engine_source=engine_source, latest_binary=latest_binary[1], engine_runs=engine_runs,
                      controls=controls, gpu_checks=gpu_checks, candidates=candidates,
                      comparison=comparison,
                      cuda_runner_active=active, raw_outputs=raw_outputs,
                      workspace_free_bytes=shutil.disk_usage(Path.cwd()).free,
                      queue=handoff if handoff.get('version') == 2 and path.stat().st_size <= 16384 else None,
                      handoff_error=handoff_error, receipt_errors=receipt_errors,
                      catalog_text=catalog.read_text() if catalog.is_file() else '{}',
                      progress_text=progress.read_text() if progress.is_file() else None,
                      outcomes={k:sorted(v)[-4:] for k,v in outcomes.items()},
                      artifacts=artifacts, dependencies=dependencies, attempts=attempts,
                      completed_batches=completed_batches)))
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
    if not STATE.exists():
        return None
    legacy = json.loads(STATE.read_text())
    if legacy.get("database"):
        raise RuntimeError("Missing experiment database. Refusing to start a second session.")
    work = legacy.get("work_queue")
    if work:
        pending = [key for key, item in work["deferred"].items() if item.get("batch_receipt")]
        inventory = sandbox("/usr/bin/python3.12", EVIDENCE_SCRIPT, "--inventory", json.dumps(pending), timeout=180)
        attach_inventory(work, inventory)
        arrange_queue(work, legacy.get("event") or {})
    backup = BASE / "visible-work-state.before-sqlite.json"
    if not backup.exists():
        write_json(backup, json.loads(STATE.read_text()))
    save(legacy)
    publish_session(legacy)
    return legacy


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
            event = sandbox("/usr/bin/python3.12", "-c", READ_HANDOFF)
        except (subprocess.SubprocessError, ValueError):
            pass
    if event is not None:
        for key in ("revision", "verified_runs", "latest_verified_run", "mode", "handoff",
                    "wake_file", "run_status", "workspace_free_bytes", "attempts"):
            status[key] = event.get(key)
        status.pop("disk_blockers", None)
        if "raw_outputs" in event and not event.get("cuda_runner_active"):
            status["raw_run_directories"] = len(event["raw_outputs"])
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


def score_event(event):
    """Only raw measurements and credit usage cross the sandbox boundary."""
    catalog = event.pop("catalog_text", "{}")
    progress = event.pop("progress_text", None)
    try:
        plan = score_inputs(catalog, progress, STORE.benchmark_baselines())
    except (ValueError, TypeError, RecursionError) as exc:
        plan = {"error": str(exc)[:180]}
    for key in ("panels", "targets", "references"):
        event[key] = plan.pop(key, {})
    event["benchmarks"] = plan
    return event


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
        return score_event(event) if args[1:3] == ("-c", READ_HANDOFF) else event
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


def new_wake(event, seen_wakes):
    filename = event.get("wake_file")
    return bool(filename and event["wake"] > seen_wakes.get(filename, 0))


def should_dispatch(event, previous, seen_wakes):
    if previous is None or event["goal"] != previous["goal"] or new_wake(event, seen_wakes):
        return True
    if event["mode"] == "ready":
        if "work_digest" in event and "work_digest" in previous:
            changed_work = event["work_digest"] != previous["work_digest"]
        else:
            changed_work = event.get("handoff_digest", event["handoff"]) != previous.get(
                "handoff_digest", previous["handoff"])
        if changed_work:
            return True
        if event.get("revision") and event["revision"] != previous.get("revision"):
            return True
        latest = event.get("latest_verified_run")
        prior = previous.get("latest_verified_run")
        return bool(latest and (not prior or latest[0] > prior[0]))
    if event["mode"] in {"waiting", "blocked"}:
        return False
    raise ValueError("Unknown handoff mode")


def decision(event, previous, review_episode, seen_wakes):
    if should_dispatch(event, previous, seen_wakes):
        return "continue"
    if event["mode"] != "blocked":
        return "wait"
    # Ignore edits to the blocker prose. Only a new goal, wake event, or
    # intervening ready handoff permits another review of this episode.
    if review_episode != [event["goal"], event["wake"]]:
        return "review"
    return "wait"


def record_evidence(active, update, artifacts, plan):
    record = {k: active[k] for k in ("id", "benchmark", "decision", "criterion", "score_before",
                                     "batch_receipt", "kind", "baseline_source", "baseline_binary",
                                     "engine_trial", "engine_result", "panel_change", "reference",
                                     "comparison", "requires", "resolved_gap", "baseline_point", "basis",
                                     "provisional_result") if k in active}
    record.update(status=update["status"], artifacts={name: artifacts[name] for name in update["artifacts"]},
                  metric_state=plan.get("states", {}).get(active["benchmark"]),
                  score_after=plan.get("scores", {}).get(active["benchmark"]))
    for field in ("verdict", "action_taken", "next_action", "dependency", "dependency_kind", "reason"):
        if field in update:
            record[field] = update[field]
    payload = json.dumps(record, ensure_ascii=True)
    return sandbox("/usr/bin/python3.12", EVIDENCE_SCRIPT,
                   *(payload[i:i + 24000] for i in range(0, len(payload), 24000)), timeout=90)


def release_processed_batch(active, update, artifacts, raw_outputs, evidence):
    analysis = update.get("release_after_analysis")
    if not analysis or not active.get("batch_receipt"):
        return None
    if not isinstance(analysis, str):
        return {"status": "retained", "detail": "Expected the verified analysis path"}
    name = Path(analysis).name
    allowed = (f"research/{name}", f"/sandbox/.openclaw/research/{name}")
    if not name or analysis not in allowed:
        return {"status": "retained", "detail": "Expected a reduction directly in research/"}
    citations = [key for key in allowed if key in artifacts]
    if len(citations) != 1:
        return {"status": "retained", "detail": "The reduction must be a verified decision artifact"}
    prefix = Path(active["batch_receipt"]).parent.name + "-"
    if raw_outputs is not None and not any(folder.startswith(prefix) for folder in raw_outputs):
        return {"status": "no-raw-outputs", "detail": "No fresh batch snapshots remain to release"}
    request = dict(id=active["id"], receipt=active["batch_receipt"],
                   analysis=name, sha256=artifacts[citations[0]], evidence_entry=evidence["entry"])
    return sandbox(BATCH_PYTHON, BATCH_SCRIPT, "--release", json.dumps(request), timeout=90)


def review_outputs(work, event, update, retention):
    """Review new snapshots once, or again when the analysis that needed them finishes."""
    current = event.get("raw_outputs", {})
    active = work["active"]
    seen = work.get("reviewed_outputs", {})
    pending = {name for name, version in current.items() if seen.get(name) != version}
    if retention and retention.get("status") == "released":
        batch = Path(active["batch_receipt"]).parent.name
        pending = {name for name in pending if not name.startswith(batch + "-")}
    waiting = work.setdefault("retained_for", {})
    pending.update(name for name in waiting.pop(active["id"], []) if name in current)
    next_id = update.get("retain_for")
    if active.get("batch_receipt") and any(item["id"] == next_id for item in work["ready"]):
        batch = Path(active["batch_receipt"]).parent.name
        keep = [name for name in pending if name.startswith(batch + "-")]
        if keep:
            waiting[next_id] = sorted(set(waiting.get(next_id, [])) | set(keep))
            pending.difference_update(keep)
    if pending and not active.get("retention_review"):
        active["retention_review"] = True
        return (f"Close out {len(pending)} finished outputs under the retention rules. Preserve the verdict. "
                "Set release_after_analysis or retain_for in handoff.json. Leave current batch files to the controller.")
    work["reviewed_outputs"] = current
    return None


def launch_independent_batch(state):
    """Only a submitted request from the preceding completed turn may overlap the lead."""
    work = state.get("work_queue")
    event = state.get("event") or {}
    handoff = event.get("queue") or {}
    update = handoff.get("update")
    if not work or not work.get("active") or work.get("batch") or state.get("waiting_for_disk"):
        return
    # A candidate can change the shared executable between any two tool calls.
    if work["active"].get("kind") in ("engine-test", "benchmark-review") or work["active"].get("finalize_only"):
        return
    if not isinstance(update, dict) or update.get("status") != "run":
        return
    if (update.get("id") == work["active"]["id"] or work.get("overlap_turn") == state["run_id"]
            or work.get("wake") or state.get("compaction_inflight_until")):
        return
    states = (event.get("benchmarks") or {}).get("states", {})
    admit_planned_run(work, handoff, states, event)
    entry = next((x for x in work["ready"] if x["id"] == update.get("id")), None)
    if (not entry or not entry.get("request") or not prerequisites_met(work, entry)
            or work.get("stalled", {}).get(entry["benchmark"], {}).get("unscored")
            or reporting_only(entry) or entry.get("kind") == "engine-test"
            or entry["benchmark"] == work["active"]["benchmark"]):
        return
    if states.get(entry["benchmark"]) not in ("open", "awaiting-paper-target"):
        return
    # Persist the independent intent too. A lost response must rejoin this same run.
    entry["batch_status"] = "submitting"
    save(state)
    response = sandbox(BATCH_PYTHON, BATCH_SCRIPT, json.dumps(entry["request"]))
    entry["batch_status"] = response["status"]
    if response.get("fact"):
        entry.setdefault("receipts", {})[entry["request"]["batch"]] = response["fact"]
    work["overlap_turn"] = state["run_id"]
    save(state)


def recover_empty_plan(work, plan, finish):
    """Recheck open work on an idle clock. A consumed planner turn is not a wake condition."""
    open_ids = [k for k, v in plan.get("states", {}).items() if v != "closed"]
    if plan.get("states") and not open_ids:
        work.pop("planning_retry", None)
        finish("awaiting-operator")
        return
    reasons = work["admission"]["reasons"]
    retry = work.setdefault("planning_retry", {"count": 0})
    now = time.time()
    if "due" not in retry:
        # Immediate validation feedback, then back off only across unproductive
        # plans. A valid handoff or a dependency wake bypasses this delay.
        delays = (IDLE_RETRY_SECONDS, 30, 120, 300)
        delay = 0 if reasons and not retry["count"] else delays[min(retry["count"], len(delays)-1)]
        retry["due"] = now + delay
    if now < retry["due"]:
        finish("waiting-for-plan-retry")
        return
    index = retry["count"]
    retry["count"] += 1
    retry.pop("due")
    focus = open_ids[index % len(open_ids)] if open_ids else "paper intake"
    details = " | ".join(reasons[:2]) or "No runnable proposal."
    finish("repairing-plan", f"Plan {index + 1} for {focus}. {details} "
           "Check research/current-work.json and propose a distinct action in handoff.json.")


def work_brief(work, event):
    plan = event.get("benchmarks") or {}
    active = work.get("active")
    if not active:
        cycle = work.get("dependency_cycle")
        if cycle and work.get("repairing_cycle"):
            proposals = [{k: row[k] for k in ("id", "benchmark", "decision", "criterion", "requires")}
                         for key in cycle[:-1] if (row := work["deferred"][key]).get("gate") == "prerequisite"]
            return dict(cycle=cycle, proposals=proposals,
                        action="If a test is independent, resubmit it with the same decision and criterion, "
                               "remove only cyclic requires, explain independent_because and supply next_action. "
                               "Otherwise propose a distinct independent test. Never assume a prerequisite passed.")
        return dict(open=[k for k, v in plan.get("states", {}).items() if v != "closed"],
                    scoring_gaps={k: v for k, v in plan.get("gaps", {}).items() if k in work.get("stalled", {})},
                    recent=[dict(id=d["id"], result=d["verdict"][:160])
                            for d in list(work["decided"].values())[-4:]],
                    missing_ids=work.get("missing_requirements", {}),
                    waiting={k: d.get("dependency") or d.get("reason", "")[:80]
                             for k, d in list(work["deferred"].items())[-8:]},
                    issues=work.get("admission", {}).get("reasons", [])[:5])
    fields = ("id", "benchmark", "decision", "criterion", "next_action", "kind", "reference",
              "comparison", "batch_receipt", "regression", "requires", "source_check")
    brief = {k: active[k] for k in fields if active.get(k) is not None}
    if active.get("prior_findings") and active.get("kind") == "engine-test" and not active.get("batch_receipt"):
        brief["before_edit"] = ("If analysis rules out the mechanism before any edit or run, submit decide "
                                "with outcome=ruled-out and cite the quantitative evidence. Propose the next test.")
    if active.get("previous_test"):
        brief["previous_test"] = active["previous_test"]
        brief["new_results"] = [row["finding"] for row in active["prior_findings"]]
    if active.get("requires"):
        brief["inputs"] = {key: list(work["decided"][key].get("artifacts", {}))[:2]
                           for key in active["requires"] if key in work["decided"]}
        limits = {key: work["decided"][key]["provisional_result"]["limitation"][:300]
                  for key in brief["inputs"] if work["decided"][key].get("provisional_result")}
        if limits:
            brief["provisional_inputs"] = limits
    if active["benchmark"] in work.get("stalled", {}):
        brief["scoring_gap"] = plan.get("gaps", {}).get(active["benchmark"])
        if work["stalled"][active["benchmark"]]["unscored"]:
            brief["before_run"] = "Reuse records first. A baseline requires update.point and update.artifacts supporting unit and condition alignment."
    if provisional_observation(active, plan):
        brief.pop("before_run", None)
        brief["measurement"] = ("If only the model result is known, submit decide with outcome=provisional, "
                                "limitation, verdict, action_taken and artifacts. Keep the paper score unchanged.")
    if active.get("source_check"):
        brief["prior_check"] = active.get("reason", "")[:360]
    if not active.get("reference") and active["benchmark"] in plan.get("scores", {}):
        brief["score"] = plan["scores"][active["benchmark"]]
    if active.get("comparison_review") and not active.get("comparison"):
        brief["claim_to_check"] = active["reason"][:300]
    if not active.get("batch_receipt") and not active.get("comparison"):
        prior = active.get("prior_findings") or relevant_findings(work, active)
        if prior:
            brief["related"] = [(x.get("evidence") or x.get("artifacts") or [x["id"]])[0] for x in prior]
    runs = event.get("outcomes", {}).get(active["id"], [])
    if runs:
        brief["runs"] = {name: dict(status=status, commit=event.get("candidates", {}).get(name))
                         for _, name, status, _ in runs}
    elif active.get("reviewed_runs"):
        brief["runs"] = active["reviewed_runs"]
    if ALLOCATION_END:
        brief["backup"] = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(BACKUP_TIME))
    return brief


def step_queue(state, event, row, background_active):
    event = event.copy()
    previous = state.get("work_queue")
    work = deepcopy(previous) if previous else {
        "ready": [], "deferred": {}, "decided": {}, "active": None, "evidence_names": {},
        "wake": None, "recovery": False, "planning_goal": None,
        "recoveries": 0, "completion_wakes": 0, "rejected_updates": 0,
    }
    work.setdefault("evidence_names", {})
    handoff = event.get("queue") or {}
    active = work["active"]
    if active and not active.get("baseline_source"):
        initial = state.get("event") or {}
        if initial.get("engine_source") and initial.get("latest_binary"):
            active.update(baseline_source=initial["engine_source"], baseline_binary=initial["latest_binary"])
    plan = event.get("benchmarks") or {}
    states = plan.get("states", {})
    work["admission"] = admit_proposals(work, event, state.get("event") or {}, states)

    admit_planned_run(work, (state.get("event") or {}).get("queue"), states, event)
    admit_planned_run(work, handoff, states, event)
    arrange_queue(work, event)
    outcomes = event.get("outcomes", {})
    if state.get("waiting_for_disk"):
        work["recovery"] = False

    def finish(phase, message=None):
        if message is not None and needs_compaction(row) and not compact_session(state, event):
            return
        if not work["recovery"]:
            work.pop("repair_steps", None)
            work.pop("last_issue", None)
        state["work_queue"] = work
        status = {k: work[k] for k in ("active", "wake", "recoveries", "completion_wakes",
                                       "rejected_updates", "last_decision") if k in work}
        status.update(ready=len(work["ready"]), deferred=len(work["deferred"]),
                      decided=len(work["decided"]), benchmarks=plan,
                      stalled=work["stalled"], dependency_cycle=work["dependency_cycle"],
                      missing_requirements=work["missing_requirements"], import_errors=work.get("import_errors", {}),
                      admission=work.get("admission"), planning_retry=work.get("planning_retry"),
                      engine_trials=sum(bool(item.get("engine_trial")) for item in work["decided"].values()),
                      matched_engine_trials=sum(bool(item.get("engine_trial", {}).get("control"))
                                                for item in work["decided"].values()),
                      decisions_recorded_in_git=sum(bool(item.get("evidence", {}).get("entry"))
                                                    for item in work["decided"].values()),
                      last_issue=work.get("last_issue"), started_at=work.get("started_at"),
                      batch=work.get("batch"), batches_finished=work.get("batches_finished", 0))
        tasks = [*work["decided"].values(), *work["deferred"].values(), *work["ready"]]
        if work["active"]:
            tasks.append(work["active"])
        status["experiments"] = dict(
            database=STORE.path.name, registered=len(tasks),
            completed_batches=sum(b["status"] == "completed" for r in tasks for b in r.get("receipts", {}).values()),
            waiting_with_results=sum(any(b["status"] == "completed" for b in r.get("receipts", {}).values())
                                     for r in work["deferred"].values()),
            repaired_references=sum(bool(r.get("resolved_names")) for r in tasks),
        )
        report(phase, event, work=status)
        if message is None:
            if work != previous:
                save(state)
        else:
            dispatch(state, event, message)

    def assignment(item):
        score = plan.get("scores", {}).get(item["benchmark"]) or {}
        error = plan.get("error") or score.get("error")
        if error:
            return f"Repair {item['benchmark']} in paper-benchmarks.json. {error}"
        result = item.get("comparison")
        if result:
            return (f"{item['id']} measured {result['direction']} to {result['target']}. "
                    "Check regressions and record verdict and action_taken in handoff.json.")
        if item.get("observation_review"):
            return (f"Use the saved analysis for {item['id']}. See measurement in research/current-work.json. "
                    "Report the model result and limits in handoff.json. No new runs.")
        if item.get("finalize_only"):
            return (f"Finish {item['id']} from research/{item['batch_receipt']}. "
                    "Submit decide with verdict, action_taken and artifacts. No new runs.")
        if item.get("comparison_review"):
            action = "Use the finished runs. Submit compare with the same estimator in both JSON artifacts."
        elif item.get("source_check"):
            action = "Try an independent source or a defensible calibration. Keep validation separate."
        elif item.get("kind") == "benchmark-review":
            action = f"Resolve the scoring gap for {item['benchmark']} from evidence or defer on the missing input."
        elif item.get("regression"):
            action = "Run the approved regression with --regression-reason."
        elif item.get("kind") == "engine-test":
            focus = score.get("largest_gap", item["benchmark"])
            action = (f"Use the new results to test a different engine mechanism at {focus}. Compare before rollback."
                      if item.get("previous_test") else f"Test the engine hypothesis at {focus}. Compare before rollback.")
        elif item["id"] == "paper-intake":
            action = "Read the goal and research/overnight-handoff.md. Inventory the paper's quantitative targets."
        else:
            action = item["next_action"] if len(item["next_action"]) <= 140 else "Execute the next action."
        return f"Work on {item['id']}. {action} Details in research/current-work.json. Update handoff.json."

    update = handoff.get("update")
    update = update if active and isinstance(update, dict) and update.get("id") == active["id"] else {}
    if (active and not active.get("kind") and not work.get("batch") and update.get("status") == "run"
            and update.get("configs") and active.get("baseline_source") and event.get("engine_source")
            and active["baseline_source"] != event["engine_source"]):
        # A lead can propose an implementation independently of the plateau rule.
        # Apply the same trial checks without switching assignments.
        active.update(kind="engine-test", check_engine=True, prior_findings=[],
                      reference=active.get("reference") or event.get("references", {}).get(active["benchmark"]))
    waiting = work["wake"]
    new_wait = update.get("wake_file")
    if (not waiting and update.get("status") == "wait" and isinstance(new_wait, str)
            and new_wait == event.get("wake_file") and new_wait not in state["seen_wake_files"]
            and new_wait != work.get("expired_wake")):
        waiting = work["wake"] = new_wait
        work["waiting_since"] = time.time()
    if background_active:
        finish("waiting-for-background-work")
        return
    if active and active.get("finalize_only") and update.get("status") == "run":
        event["handoff_error"] = "The batch is complete. Record its verdict and evidence without another run."
        update = {}
    if (active and not work.get("batch") and update.get("status") == "run"
            and update.get("batch") not in active.get("delivered_batches", [])):
        problem = unscored_request_error(work, active, update, event)
        if problem:
            event["handoff_error"] = problem
            update = {}
    if (active and not work.get("batch") and update.get("status") == "run"
            and (plan.get("error") or states.get(active["benchmark"]) == "invalid")):
        # Send the specific validation failure through the bounded recovery path.
        update = {}
    if active and work.get("space_review") and update.get("status") == "run":
        revised = request_batch(active, update)
        if revised.get("batch") != work["batch"].get("batch"):
            work.pop("batch")
            work.pop("space_review")
    if active and (work.get("batch") or update.get("status") == "run"):
        batch = work.get("batch") or request_batch(active, update)
        slug = batch.get("batch")
        if slug in active.get("delivered_batches", []):
            update = {}
        elif not work.get("batch") and not has_text(update.get("next_action")):
            event["handoff_error"] = "Specify the analysis to perform after this batch in update.next_action."
        else:
            if not work.get("batch"):
                active["next_action"] = update["next_action"]
                work["batch"] = batch
                # Persist the exact intent first. Replaying submit with its stable
                # key either rejoins the running process or returns the receipt.
                finish("submitting-batch")
            result = sandbox(BATCH_PYTHON, BATCH_SCRIPT, json.dumps(batch))
            if result["status"] == "running":
                work.pop("space_review", None)
                finish("waiting-for-batch")
                return
            work.pop("batch", None)
            if result["status"] == "needs-space":
                if not work.pop("space_review", None):
                    work.update(batch=batch, space_review=True)
                    finish("reviewing-storage",
                           f"The pending batch needs {result['required_bytes'] / 1024**3:.1f} GiB. "
                           f"Available: {result['available_bytes'] / 1024**3:.1f} GiB. "
                           "Apply the retention rules. Keep the request for automatic retry or submit a "
                           "smaller batch with a new name.")
                    return
                work["deferred"][active["id"]] = dict(
                    active, request=batch, gate="space", required_bytes=result["required_bytes"],
                    reason="Awaiting space for this batch", goal=event["goal"])
                work.update(active=None, started_at=None, recovery=False)
                active = None
            elif result["status"] == "invalid-request":
                work.pop("space_review", None)
                active["rejected_request"] = batch
                event["handoff_error"] = result["detail"]
            else:
                work.pop("space_review", None)
                active.pop("rejected_request", None)
                fact = result.get("fact")
                if fact:
                    if (fact["id"], fact["batch"], fact["benchmark"], fact["status"], fact["path"]) != (
                            active["id"], slug, active["benchmark"], result["status"], result["path"]):
                        raise ValueError("Receipt does not belong to the submitted experiment")
                    active.setdefault("receipts", {})[slug] = fact
                active.setdefault("delivered_batches", []).append(slug)
                active["reviewed_runs"] = successful_attempts(event, active["id"])
                active["batch_receipt"] = result["path"]
                if active.get("baseline_point") and result["status"] == "completed" and batch.get("configs"):
                    active["baseline_finished"] = True
                work["batches_finished"] = work.get("batches_finished", 0) + 1
                work["recovery"] = False
                if result["status"] == "analysis-failed":
                    action = "Fix the analyzer. Reuse records."
                elif result["status"] != "completed":
                    action = "Inspect the failure and reuse the successful runs."
                elif active.get("kind") == "engine-test" and active.get("reference"):
                    action = "Submit compare in handoff.json. Use the locked point in research/current-work.json."
                else:
                    action = (active["next_action"] if len(active["next_action"]) <= 120
                              else "Analyze using research/current-work.json.")
                finish("processing-results", f"{active['id']} {result['status']}. Read research/{result['path']}. {action}")
                return
    if waiting:
        completed = new_wake(event, state["seen_wake_files"]) and event["wake_file"] == waiting
        if not completed and time.time() - work.get("waiting_since", time.time()) < 1200:
            finish("waiting-for-result")
            return
        work.update(wake=None, recovery=False, completion_wakes=work["completion_wakes"] + int(completed))
        outcome = (event.get("run_status") or "artifact-ready") if completed else "completion deadline expired"
        if not completed:
            work["expired_wake"] = waiting
        if completed and waiting.endswith("/result.json") and outcome not in {"interrupted", "not-started"}:
            if event.get("run_work_id") != active["id"]:
                outcome = "result belongs to a different assignment or lacks a work ID"
        finish("resuming", f"Resume {active['id']}. Check research/{waiting} ({outcome}). "
               "Use the result to update handoff.json.")
        return

    if active:
        receipts = outcomes.get(active["id"], [])
        declined = (receipts and receipts[-1][2] in ("benchmark-closed", "regression-deferred")
                    and not regression_eligible(active, plan))
        if declined and not any(status == "passed" and unlock for _, _, status, unlock in receipts):
            work["deferred"][active["id"]] = dict(active, gate="benchmark", goal=event["goal"],
                                                    reason=receipts[-1][2])
            work.update(active=None, started_at=None, recovery=False)
            active = None
    if active:
        action = update.get("status")
        claimed = update.get("artifacts")
        artifacts = event.get("artifacts", {})
        measured = {}
        if action == "compare" and active.get("kind") == "engine-test" and not event.get("handoff_error"):
            reference, values = active.get("reference"), event.get("comparison")
            trial = tested_engine_change(active, event, values["run"]) if values else None
            if not reference or not trial:
                event["handoff_error"] = "Use the registered reference and a verified candidate run for this assignment."
            else:
                try:
                    measurement = compare_to_reference(reference, values)
                except (ValueError, InvalidOperation) as exc:
                    event["handoff_error"] = str(exc)
                else:
                    measurement["path"] = update["path"]
                    measured = dict(comparison=measurement, engine_trial=trial)
                    action = "continue"
                    update = dict(update, status=action, next_action=(
                        f"The result is classified as {measurement['direction']} based on absolute error "
                        f"({measurement['before_error']} to {measurement['after_error']}). "
                        "Correct any conflicting verdict. Check the controls. Preserve promising code for "
                        "replication unless a specific regression or scientific conflict rules it out. "
                        "Record a decision and propose the next controlled test."))
        issue = evidence_error(event, work, update)
        results = successful_attempts(event, active["id"])
        if (not update and results and active.get("reviewed_runs") != results):
            active["reviewed_runs"] = results
            active["next_action"] = (
                "Use the completed outputs to finish the analysis. Check existing analysis files "
                "first and report the decision in handoff.json. Reuse the runs below."
            )
            work["recovery"] = False
            finish("processing-results", f"Analyze research/{results[-1]}/result.json for {active['id']}. "
                   "Reuse the finished runs listed in research/current-work.json. Record the decision in handoff.json.")
            return
        if action == "decide" and not issue and active.get("kind") == "engine-test":
            trial = tested_engine_change(active, event, (active.get("comparison") or {}).get("run"))
            if update.get("outcome") == "ruled-out":
                issue = rule_out_error(active, event, update, work.get("baseline_panel"))
                if not issue:
                    active["engine_result"] = "ruled-out-by-analysis"
            elif trial and active.get("reference") and not active.get("comparison"):
                issue = "Submit compare with the same observable in the baseline and candidate before deciding."
            elif trial:
                active["engine_trial"] = trial
                active["engine_result"] = "tested-change-retained" if trial["retained"] else "tested-change-reverted"
            else:
                issue = "No checked engine change. Submit a CUDA batch or defer on a specific dependency."
                if not rule_out_error(active, event, update, work.get("baseline_panel")):
                    issue += " If analysis excluded the mechanism before editing, submit decide with outcome=ruled-out."
        if not issue and action == "decide" and update.get("outcome") == "provisional":
            measured["provisional_result"] = dict(observation=provisional_observation(active, plan),
                                                  limitation=update["limitation"])
        if not issue and action in ("continue", "decide"):
            baseline = work.get("baseline_panel")
            if action == "decide" and baseline and baseline["id"] == active["id"]:
                metric = active["benchmark"]
                change = panel_change(baseline["points"], event.get("panels", {}).get(metric, {}))
                score = plan.get("scores", {}).get(metric) or {}
                change["provisional"] = bool((active.get("score_before") or {}).get("provisional")
                                             or score.get("provisional"))
                active["panel_change"] = change
                if active.get("initial_gap") and resolved_gap(work, event):
                    active["resolved_gap"] = True
            evidence = record_evidence({**active, **measured}, update, artifacts, plan)
            if evidence.get("status") != "recorded" or not evidence.get("commit") or not evidence.get("entry"):
                issue = "Evidence was not saved. Keep the raw files. " + evidence.get("detail", "Check Git storage.")
        elif not issue and action == "defer" and claimed:
            # Record a negative or inconclusive finding independently of its follow-up.
            if (not isinstance(claimed, list) or not 1 <= len(claimed) <= 4
                    or not all(isinstance(p, str) and p in artifacts for p in claimed)):
                issue = "Cite only existing evidence files or omit artifacts when waiting for an input."
            else:
                note = record_evidence(active, dict(update, dependency_kind=wait_kind(work, update)),
                                       artifacts, plan)
                if not note.get("entry"):
                    issue = "Save the finding before deferring. " + note.get("detail", "")[:180]
                else:
                    active["finding"] = note
        if action == "continue" and not issue:
            active.update(measured)
            active["next_action"] = update["next_action"]
            active.setdefault("interim_evidence", []).extend(artifacts[name] for name in claimed)
            active.setdefault("interim_records", []).append(evidence)
            work["recovery"] = False
            finish("resuming", assignment(active))
            return
        if action == "decide" and not issue:
            retention = release_processed_batch(active, update, artifacts, event.get("raw_outputs"), evidence)
            review = review_outputs(work, event, update, retention)
            if review:
                finish("reviewing-outputs", review)
                return
            result = dict(active, **measured, verdict=update["verdict"], action_taken=update["action_taken"],
                          artifacts={name: artifacts[name] for name in claimed}, decided_at=time.time(),
                          started_at=work.get("started_at"), metric_state=states.get(active["benchmark"]),
                          retention=retention, evidence=evidence,
                          score_after=plan.get("scores", {}).get(active["benchmark"]))
            work["decided"][active["id"]] = work["last_decision"] = result
            for name, proof in evidence.get("names", {}).items():
                work["evidence_names"].setdefault(name, {})[active["id"]] = proof
        else:
            name = update.get("dependency")
            defer = action == "defer" and not issue
            # A fixed dependency and a rejected run are different steps. Give
            # each one repair until new evidence resets the assignment.
            step = action if action in ("defer", "run", "compare", "continue", "wait", "decide") else "handoff"
            if not defer and step not in work.setdefault("repair_steps", []):
                work["repair_steps"].append(step)
                work["rejected_updates"] += 1
                work["recovery"] = True
                work["recoveries"] += 1
                work["last_issue"] = issue
                finish("recovering-decision", f"Repair {active['id']} in handoff.json. {issue} Reuse finished work.")
                return
            work["deferred"][active["id"]] = dict(
                active, dependency=name if defer else None, goal=event["goal"],
                dependency_kind=wait_kind(work, update) if defer else None,
                reviewed_runs=results,
                dependency_stamp=event.get("dependencies", {}).get(name, 0) if defer else 0,
                reason=update["reason"] if defer else (issue or "No new evidence after targeted recovery."))
        work.update(active=None, started_at=None, recovery=False, last_issue=None)
        work.pop("baseline_panel", None)

    arrange_queue(work, event)
    planning_key = [event["goal"], len(work["decided"]), len(work["deferred"]), plan]
    work.pop("repairing_cycle", None)
    cycle = work["dependency_cycle"]
    pending = any(item.get("batch_status") or item.get("comparison_review") or item.get("finalize_only")
                  for item in work["ready"])
    if cycle and not pending and cycle not in work.setdefault("reported_cycles", []):
        work["reported_cycles"].append(cycle)
        work["repairing_cycle"] = True
        finish("repairing-dependencies", "Resolve the circular dependency in research/current-work.json. "
               "Submit an independent proposal in handoff.json without assuming prior success.")
        return
    review = None if pending else benchmark_review(work, plan)
    if review:
        work["ready"].insert(0, review)
    elif not pending and not any(item.get("request") or item.get("kind") == "engine-test" for item in work["ready"]):
        investigation = engine_investigation(work, event)
        if investigation:
            work["ready"].insert(0, investigation)
    if not work["ready"] and work["planning_goal"] == planning_key:
        fallback = next_uncovered_gap(work, plan)
        if fallback:
            work["ready"].append(fallback)
    if work["ready"]:
        work.pop("planning_retry", None)
        work["active"] = work["ready"].pop(0)
        metric = work["active"]["benchmark"]
        if metric in plan.get("gaps", {}):
            work["active"]["initial_gap"] = plan["gaps"][metric]
        reference = event.get("references", {}).get(work["active"]["benchmark"])
        if reference:
            work["active"].setdefault("reference", reference)
        work["active"]["score_before"] = plan.get("scores", {}).get(work["active"]["benchmark"])
        if "panels" in event:
            work["baseline_panel"] = dict(id=work["active"]["id"], points=event["panels"].get(metric, {}),
                                          targets=event.get("targets", {}).get(metric, []))
        work["started_at"] = time.time()
        request = work["active"].pop("request", None)
        submission = work["active"].pop("batch_status", None)
        if (request and not submission and not request.get("records")
                and work["stalled"].get(metric, {}).get("unscored")):
            work["active"]["next_action"] = ("Establish a comparable baseline before running. "
                                            "Read before_run and scoring_gap in research/current-work.json.")
            request = None
        if request and not plan.get("error") and states.get(work["active"]["benchmark"]) != "invalid":
            work["batch"] = request
            finish("submitting-batch")
        else:
            finish("dispatching-decision", assignment(work["active"]))
    elif work["planning_goal"] != planning_key:
        work["planning_goal"] = planning_key
        work.pop("planning_retry", None)
        unresolved = [name for name, status in states.items() if status != "closed"]
        if states and not unresolved:
            finish("awaiting-operator")
            return
        finish("planning-decisions", "Read research/current-work.json. Propose the next distinct test in "
               "handoff.json. Name the decision it could change. Use requires for prerequisites.")
    else:
        recover_empty_plan(work, plan, finish)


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
        if state.pop("idle_since", None) is not None:
            save(state)
        phase = "compacting" if (compaction.get("data") or {}).get("phase") == "start" else "running"
        report(phase, run=run)
        if phase == "running" and not STOP.exists():
            if "study" in state:
                if (run.get("runId")==state["run_id"] and receipt.get("state")=="consumed"
                        and not state.get("waiting_for_disk") and not waiting_for_command(history.get("sessionInfo") or {})
                        and state.get("compaction_inflight_until",0)<=time.time()):
                    study_step(state,state.get("event") or {},{},inline=True)
            else:
                launch_independent_batch(state)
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
    if "manager_session" in state and not state.get("waiting_for_disk"):
        from study_manager import capture_turn
        if capture_turn(state,history,call):
            save(state)
    queue = state.get("work_queue")
    watches = {} if not queue else {
        "wake": queue.get("wake"),
        "unfinished": {k: d["batch_receipt"] for k, d in queue["deferred"].items()
                       if d.get("batch_receipt") and not d.get("dependency") and not d.get("gate")
                       and not d.get("finalize_only")},
        "dependencies": list({item["dependency"] for item in queue["deferred"].values()
                              if item.get("dependency")}),
    }
    if any(waiting_for_command(session_row) for session_row in rows
           if session_row.get("key") == session or session_row.get("hasActiveRun")):
        report("waiting-for-background-command")
        return
    event = sandbox("/usr/bin/python3.12", "-c", READ_HANDOFF, json.dumps(watches))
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
            event = sandbox("/usr/bin/python3.12", "-c", READ_HANDOFF)
    if event.get("workspace_free_bytes") == 0 or event.get("disk_recovery") == "continue":
        previous = state.get("event") or {}
        next_recovery_step = (event.get("disk_recovery") == "continue" and
                              event.get("handoff_digest") != previous.get("handoff_digest"))
        if not background_active and (not state.get("waiting_for_disk") or next_recovery_step):
            state["waiting_for_disk"] = True
            state.setdefault("seen_wake_files", {})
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
    if "seen_wake_files" not in state:
        previous = state.get("event", {})
        state["seen_wake_files"] = ({previous["wake_file"]: previous["wake"]}
                                    if previous.get("wake_file") else {})
    if "study" in state:
        if background_active:
            report("waiting-for-background-work", event)
            return
        if needs_compaction(row) and not compact_session(state, event):
            return
        study_step(state, event, row)
        return
    if queue is not None or event.get("queue") is not None:
        step_queue(state, event, row, background_active)
        return
    action = ("continue" if state.get("waiting_for_disk") else
              decision(event, state.get("event"), state.get("review_episode"), state["seen_wake_files"]))
    if background_active and action in {"review", "continue"}:
        report("waiting-for-background-work", event)
        return
    # Bound recovery turns on unchanged evidence. New work bypasses this gate.
    idle_recoveries = state.get("idle_recoveries", 0)
    if (action == "wait" and event["mode"] in {"ready", "blocked"}
            and not background_active and idle_recoveries < IDLE_RECOVERY_LIMIT):
        now = time.time()
        if "idle_since" not in state:
            state["idle_since"] = now
            save(state)
        retry_delay = IDLE_RETRY_SECONDS * 4 ** idle_recoveries
        if now - state["idle_since"] >= retry_delay:
            action = "recover"
    elif state.pop("idle_since", None) is not None:
        save(state)
    phase = {
        "ready": "waiting-for-background-work" if background_active else "idle-unchanged-handoff",
        "waiting": "waiting-for-result",
        "blocked": "waiting-for-background-work" if background_active else "blocked-after-review",
    }
    if idle_recoveries and event["mode"] in {"ready", "blocked"} and not background_active:
        phase[event["mode"]] = ("waiting-for-new-evidence" if idle_recoveries >= IDLE_RECOVERY_LIMIT
                                else "waiting-after-no-progress")
    report(phase[event["mode"]] if action == "wait" else
           "reviewing-blocker" if action == "review" else "resuming", event)
    if action == "wait":
        return
    if action == "recover":
        message = STALLED_RECOVERY_MESSAGE if idle_recoveries else IDLE_RECOVERY_MESSAGE
        dispatch(state, event, message, row, idle_recovery=True)
        return
    if action == "review":
        dispatch(state, event, MESSAGE + "\n\n" + REVIEW_MESSAGE, row, blocker_review=True)
        return
    if new_wake(event, state["seen_wake_files"]) and event.get("run_status"):
        wake_file = event["wake_file"]
        status = event["run_status"]
        if status in {"interrupted", "not-started"}:
            message = (f"The awaited run at research/{wake_file} ended without a result record. "
                       "Check its logs or launch error before deciding whether to retry. " + MESSAGE)
        else:
            message = (f"The awaited run recorded an outcome at research/{wake_file}. "
                       "Read the record and any referenced original result. Use that evidence "
                       "to decide and start the next experiment or analysis. Update the handoff.")
        dispatch(state, event, message, row)
        return
    dispatch(state, event, MESSAGE, row)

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


def dispatch(state, event, message, row=None, *, disk_recovery=False, blocker_review=False,
             idle_recovery=False):
    if row is not None and needs_compaction(row) and not compact_session(state, event):
        return
    state.pop("idle_since", None)
    if idle_recovery:
        state["idle_recoveries"] = state.get("idle_recoveries", 0) + 1
    else:
        state.pop("idle_recoveries", None)
    if not disk_recovery:
        state.pop("waiting_for_disk", None)
    state.pop("blocker_review", None)
    if blocker_review:
        state["review_episode"] = [event["goal"], event["wake"]]
    elif event["mode"] == "ready":
        state.pop("review_episode", None)
    if new_wake(event, state["seen_wake_files"]):
        state["seen_wake_files"][event["wake_file"]] = event["wake"]
    project_id = state.get("project", {}).get("id", "pr76")
    run_id = f"{project_id}-visible-{uuid.uuid4()}"
    state.pop("brief", None)
    if "study" in state and not disk_recovery:
        state["brief"] = state["study"]["worker"]
    elif state.get("work_queue") and not disk_recovery:
        brief = work_brief(state["work_queue"], event)
        if len(message) > 360:
            brief["notice"] = message
            message = f"Resume {brief.get('id', 'planning')}. Read the notice in research/current-work.json. Update handoff.json."
        state["brief"] = brief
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
    from study_control import dispatch_next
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
    structured = os.environ.get("ARC_STUDY_MODE") == "structured"
    if structured:
        project["controller"] = "structured"
    state = load_state()
    if state is not None:
        if state.get("project") != project:
            raise ValueError("Controller directory is assigned to a different reproduction")
        return state
    handoff = {"version": 2, "proposals": [{
        "id": "paper-intake", "benchmark": "paper-intake",
        "decision": "Choose the first reproducible paper benchmark.",
        "criterion": "Cite its source and record conditions, units, target, and first baseline command.",
        "next_action": "Verify the source and choose the first paper benchmark.",
    }]}
    if os.environ.get("ARC_ENGINE_STARTUP_FAILURE") == "1":
        handoff["proposals"].insert(0, {
            "id": "engine-startup", "benchmark": "runtime",
            "decision": "Which build or runtime defect prevents the checkout from running the reference example?",
            "criterion": "Establish a passing CUDA example on the assigned A40 and record the minimal fix, "
                         "or isolate the precise remaining dependency and advance independent paper intake.",
            "next_action": "Inspect /sandbox/.openclaw/engine-check/baseline/ and the build and simulation logs. "
                           "Reproduce the failure on examples/cell_collision/model.yaml. Use the engine-check "
                           "runner with a fresh record and output directory for each corrected attempt. "
                           "Validate the fix with focused tests before using simulation results.",
        })
    files = {
        "reproduction-goal.md": (RECIPES / "reproduction-goal-template.md").read_text(),
        "research/handoff.json": json.dumps(handoff, indent=2) + "\n",
        "research/paper-benchmarks.json": "{}\n",
        "research/overnight-handoff.md": (RECIPES / "overnight-handoff.md").read_text(),
        "research/build-physicell-cuda.py": (RECIPES / "build-physicell-cuda.py").read_text(),
        "research/decision_evidence.py": (RECIPES / "decision_evidence.py").read_text(),
        "research/research_ids.py": (RECIPES / "research_ids.py").read_text(),
        "research/research-batch.py": (RECIPES / "research-batch.py").read_text(),
        "research/benchmark_scoring.py": (RECIPES / "benchmark_scoring.py").read_text(),
        "research/run-verified-cuda.py": (RECIPES / "run-verified-cuda.py").read_text(),
    }
    if structured:
        files.pop("research/paper-benchmarks.json")
        files.pop("research/handoff.json")
        files.pop("research/overnight-handoff.md")
        files["reproduction-goal.md"] = (RECIPES / "study-guide.md").read_text()
        for name in ("study_protocol.py", "study_worker.py", "study-guide.md", "paper_sources.py","study_resume.py"):
            files["research/" + name] = (RECIPES / name).read_text()
    # OpenShell limits each argument to 32 KiB, including multi-byte source text.
    payload = json.dumps([project, files], ensure_ascii=True)
    sandbox("/usr/bin/python3.12", "-c", INITIALIZE_SANDBOX,
            *(payload[i:i + 24000] for i in range(0, len(payload), 24000)))
    restored=None
    if structured and os.environ.get("ARC_RESUME_JOB"):
        restored=sandbox(BATCH_PYTHON,"/sandbox/.openclaw/research/study_resume.py",
                         json.dumps(project),os.environ["ARC_RESUME_JOB"],timeout=240)
        print("Restored study",restored["resume"],flush=True)
    session = f"agent:main:{project['id']}"
    call("sessions.create", {"key": session, "agentId": "main", "displayName": project["title"],
                             "idempotencyKey": f"{project['id']}-initial-session"})
    history = call("chat.history", {"sessionKey": session, "limit": 1})
    if not history.get("sessionId") or history.get("inFlightRun") or history.get("messages"):
        raise RuntimeError("Expected an empty, idle research session")
    state = {"project": project, "session_key": session, "session_id": history["sessionId"],
             "seen_wake_files": {}}
    event = sandbox("/usr/bin/python3.12", "-c", READ_HANDOFF)
    if getattr(args, "smoke", False):
        dispatch(state, event, f"Reply with exactly {SMOKE_REPLY}.")
    elif structured:
        from study_protocol import new_study
        state["study"] = restored or new_study(project)
        study_step(state, event, {})
    else:
        step_queue(state, dict(event, queue=handoff), {}, False)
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
            from study_manager import ensure_session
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
        elif STORE.path.is_file():
            plan = (status.get("work") or {}).get("benchmarks") or {}
            states = plan.get("states", {})
            summary = dict(closed=sum(value == "closed" for value in states.values()),
                           registered=len(states), **STORE.progress())
            status = {"progress": summary, **status}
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
