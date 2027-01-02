"""Resume idle research without overriding a pause, completed goal or deadline."""
import errno
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

CHECKPOINT = Path("research/paper-reference-goals-status.md")
EVIDENCE_REF = "refs/reproduction/evidence"
EXTERNAL_HOLDS = {"external-input", "source-missing"}
LEGACY_FINDINGS = ("verification-unsupported", "no-distinct-test")


def call(method, **params):
    return json.loads(subprocess.check_output(
        ["openclaw", "gateway", "call", method, "--json", "--params", json.dumps(params)],
        text=True, timeout=15,
    ))


def maintain_disk_reserve(workspace):
    reserve = workspace.parent / ".disk-recovery.reserve"
    free = shutil.disk_usage(workspace).free
    if workspace.stat().st_dev == reserve.parent.stat().st_dev:
        if free < 64 * 1024**2:
            reserve.unlink(missing_ok=True)
        elif free >= 256 * 1024**2 and not reserve.exists():
            try:
                with reserve.open("xb") as stream:
                    os.posix_fallocate(stream.fileno(), 0, 32 * 1024**2)
            except FileExistsError:
                pass
            except OSError as exc:
                reserve.unlink(missing_ok=True)
                if exc.errno != errno.ENOSPC:
                    raise



def research_path(value, *, wake=False):
    path = Path(value)
    root = CHECKPOINT.parent.resolve()
    if not path.resolve().is_relative_to(root) or not path.parts or path.parts[0] != "research":
        raise ValueError("Use a workspace research/ path for recovery evidence")
    if ".." in path.parts or wake and path.resolve() == CHECKPOINT.resolve():
        raise ValueError("Use a wake file outside the current checkpoint")
    return path


def read_recovery():
    if not CHECKPOINT.is_file():
        return None
    text = CHECKPOINT.read_text()
    _, heading, body = text.partition("## Current checkpoint\n")
    fields = re.findall(r"^Recovery:[ \t]*([^\n]*)", re.split(r"^#{1,2}[ \t]+", body, 1, flags=re.M)[0], re.M)
    if not heading or not fields:
        return None
    if len(fields) != 1:
        raise ValueError("Supply one Recovery line in the current checkpoint")
    record = json.loads(fields[0])
    if (not isinstance(record, dict) or record.keys() != {"runnable", "holds"}
            or type(record["runnable"]) is not bool or not isinstance(record["holds"], list)
            or not record["runnable"] and not record["holds"]):
        raise ValueError("Recovery needs a runnable boolean and holds describing what can reopen the paper")
    comparisons = set()
    external = []
    for hold in record["holds"]:
        if isinstance(hold, dict) and hold.get("reason") in LEGACY_FINDINGS:
            continue
        if (not isinstance(hold, dict)
                or hold.keys() != {"comparison", "reason", "evidence", "wake", "sha256"}
                or not all(isinstance(hold[k], str) and hold[k].strip()
                           for k in ("comparison", "reason", "evidence", "wake"))
                or hold["comparison"] in comparisons or hold["reason"] not in EXTERNAL_HOLDS
                or hold["sha256"] is not None and
                (not isinstance(hold["sha256"], str) or not re.fullmatch(r"[a-f0-9]{64}", hold["sha256"]))):
            raise ValueError("Use Recovery holds for a specific external input, with a comparison, evidence, wake and SHA-256")
        evidence = research_path(hold["evidence"])
        wake = research_path(hold["wake"], wake=True)
        if not evidence.is_file() or evidence.resolve() == wake.resolve():
            raise ValueError("Cite existing evidence and use a separate file for the wake condition")
        comparisons.add(hold["comparison"])
        external.append(hold)
    return record["runnable"] or len(external) < len(record["holds"]), external


def recovery_note(key, session, goal):
    checkpoint_error = None
    try:
        recovery = read_recovery()
    except ValueError as error:
        recovery = None
        checkpoint_error = str(error)
    runnable, holds = recovery if recovery is not None else (True, [])
    changed = []
    for hold in holds:
        path = research_path(hold["wake"], wake=True)
        if path.is_file() and 0 < path.stat().st_size <= 4 * 1024**2:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != hold["sha256"]:
                changed.append((hold["comparison"], hold["wake"], digest))
    if not runnable and not changed:
        return None
    archive = None
    if recovery is not None and runnable:
        archive = subprocess.check_output(
            ["git", "for-each-ref", "--format=%(objectname)", EVIDENCE_REF], text=True, timeout=15,
        ).strip()
    basis = [key, session, goal, recovery is not None, archive, sorted(changed), checkpoint_error]
    operation = "idle-resume-" + hashlib.sha256(json.dumps(basis).encode()).hexdigest()[:32]
    note = (
        f"Read {CHECKPOINT} and /sandbox/.openclaw/research/study-guide.md. "
        "Reconcile the adopted model and archived results. Choose work that can change the paper decision. "
        "Check whether the matched claims share one calibrated parameter set. Resolve incompatible passing "
        "configurations as paper-level work, even when only one comparison remains open. "
        "Use decision_evidence.py --history to check prior findings before commissioning another batch. "
        "After repeated misses, compare remaining explanations using saved data. "
        "Investigate verifier gaps under the paper criterion. Record exhausted hypotheses and verifier gaps "
        "as findings. Reserve Recovery holds for specific external inputs."
    )
    if checkpoint_error:
        note += f" Repair the current Recovery line ({checkpoint_error}) while continuing runnable work."
    elif recovery is None:
        note += " Record the Recovery line for the current paper decision before yielding."
    if changed:
        note += " New evidence: " + ", ".join(f"{comparison} ({path})" for comparison, path, _ in changed) + "."
    note += f" Recovery basis: {operation}."
    return operation, note


def team(key):
    return {row["key"]: row for row in call("sessions.list", includeGlobal=True)["sessions"]
            if row["key"] == key or key in (row.get("parentSessionKey"), row.get("spawnedBy"))}


def recover(key, deadline):
    now = time.time()
    if now >= deadline:
        return
    rows = team(key)
    manager = rows.get(key)
    if manager is None:
        return
    goal = manager.get("goal") or {}
    if goal.get("status") != "active":
        return
    if any(row.get("hasActiveRun") is not False or row.get("hasActiveSubagentRun")
           or row.get("backgroundProcessCount")
           or row.get("waitingForBackgroundProcess") or row.get("yieldWaitReasons")
           for row in rows.values()):
        return
    if now * 1000 - manager["updatedAt"] < 120_000:
        return
    history = call("chat.history", sessionKey=key, limit=1)
    if (history.get("sessionId") != manager["sessionId"] or history.get("inFlightRun")
            or (history.get("pendingInputs") or {}).get("queuedCount") or time.time() >= deadline):
        return
    recovery = recovery_note(key, manager["sessionId"], goal["id"])
    if recovery is None or time.time() >= deadline:
        return
    operation, note = recovery
    if goal.get("lastStatusNote") == note:
        return
    if team(key) != rows or time.time() >= deadline:
        return
    result = call("sessions.goal.update", sessionKey=key, sessionId=manager["sessionId"],
                  goalId=goal["id"], action="resume", note=note,
                  operationId=operation, issuedAtMs=int(time.time() * 1000))
    print(f"Goal recovery from {goal['status']} returned {result.get('status')}")


if __name__ == "__main__":
    deadline = int(sys.argv[2])
    if sys.argv[1] == "--disk-reserve":
        if time.time() < deadline:
            maintain_disk_reserve(Path.cwd())
    else:
        recover(sys.argv[1], deadline)
