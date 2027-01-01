"""Resume idle research without overriding a pause, completed goal or deadline."""
import errno
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

CHECKPOINT = Path("research/paper-reference-goals-status.md")
RECHECK_SECONDS = 30 * 60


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



def continuation_note(checkpoint):
    if checkpoint and not checkpoint[0].startswith("Wait for "):
        return (
            f"Read the current checkpoint in {CHECKPOINT}. "
            "Reconcile it with the existing researcher session and receipts, then act on what changed. "
            "Use /sandbox/.openclaw/research/study-guide.md."
        )
    guide = "/sandbox/.openclaw/research/study-guide.md"
    if checkpoint:
        note = (
            f"Read {CHECKPOINT} and {guide}. A documented structural miss is still open. "
            "If the dependency is unavailable, use recent evidence to choose an independent mismatch "
            "and send the existing researcher a test of a different explanation."
        )
    else:
        note = (
            f"Continue the research using {guide}. "
            f"Write your decision in {CHECKPOINT} and send the next scientific assignment when work is available."
        )
    try:
        log = subprocess.check_output(
            ["git", "log", "-8", "--format=%h %s", "--", "research"],
            text=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return note
    checkpoints = [" ".join(line.split())[:112] for line in log.splitlines() if line.strip()]
    if checkpoints:
        note += "\nRecent research commits (inspect with git show):\n" + "\n".join(checkpoints)
    return note


def read_checkpoint():
    fields = {}
    current = None
    try:
        with CHECKPOINT.open() as stream:
            modified = os.fstat(stream.fileno()).st_mtime
            for line in stream:
                if line.strip() == "## Current checkpoint":
                    break
            for line in stream:
                if re.match(r"^ {0,3}#{1,6}(?:\s|$)", line):
                    break
                label, separator, value = line.strip().partition(":")
                if separator and label in ("Question", "Evidence", "Assignment"):
                    if label in fields:
                        return None
                    current = fields[label] = [value.strip()]
                elif current is not None:
                    current.append(line.strip())
    except (OSError, UnicodeError):
        return None
    fields = {label: " ".join(filter(None, lines)) for label, lines in fields.items()}
    if list(fields) == ["Question", "Evidence", "Assignment"] and all(fields.values()):
        return fields["Assignment"], modified
    return None


def waiting_for_dependency(checkpoint, updated_at, now):
    if not checkpoint:
        return False
    assignment, modified = checkpoint
    if not assignment.startswith("Wait for "):
        return False
    dependency = assignment.removeprefix("Wait for ")
    # Only a workspace file offers an observable wake condition. A prose
    # dependency can hold a comparison without deferring the whole study.
    if not dependency.startswith("`") or "`" not in dependency[1:]:
        return False
    name = dependency.split("`", 2)[1]
    if not name.strip():
        return False
    path = Path(name)
    try:
        if path.is_absolute() or not path.resolve().is_relative_to(Path.cwd()) or path.exists():
            return False
    except (OSError, ValueError, RuntimeError):
        return False
    return now - max(modified, updated_at / 1000) < RECHECK_SECONDS


def recover(key, deadline):
    now = time.time()
    if now >= deadline:
        return
    rows = call("sessions.list", includeGlobal=True)["sessions"]
    manager = next((row for row in rows if row["key"] == key), None)
    if manager is None:
        return
    goal = manager.get("goal") or {}
    if goal.get("status") not in ("active", "blocked"):
        return
    if any(row.get("hasActiveRun") is not False or row.get("hasActiveSubagentRun")
           or row.get("backgroundProcessCount")
           or row.get("waitingForBackgroundProcess") or row.get("yieldWaitReasons")
           for row in rows if row is manager or key in (row.get("parentSessionKey"), row.get("spawnedBy"))):
        return
    if goal["status"] == "active" and now * 1000 - manager["updatedAt"] < 120_000:
        return
    history = call("chat.history", sessionKey=key, limit=1)
    if (history.get("sessionId") != manager["sessionId"] or history.get("inFlightRun")
            or (history.get("pendingInputs") or {}).get("queuedCount") or time.time() >= deadline):
        return
    checkpoint = read_checkpoint()
    if waiting_for_dependency(checkpoint, manager["updatedAt"], time.time()):
        return
    note = continuation_note(checkpoint)
    if time.time() >= deadline:
        return
    result = call("sessions.goal.update", sessionKey=key, sessionId=manager["sessionId"],
                  goalId=goal["id"], action="resume", note=note,
                  operationId=f"idle-resume-{manager['updatedAt']}", issuedAtMs=int(time.time() * 1000))
    print(f"Goal recovery from {goal['status']} returned {result.get('status')}")


if __name__ == "__main__":
    deadline = int(sys.argv[2])
    if sys.argv[1] == "--disk-reserve":
        if time.time() < deadline:
            maintain_disk_reserve(Path.cwd())
    else:
        recover(sys.argv[1], deadline)
