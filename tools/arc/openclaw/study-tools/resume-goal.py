"""Resume idle research without overriding a pause, completed goal or deadline."""
import errno
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

CHECKPOINT = Path("research/paper-reference-goals-status.md")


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



def continuation_note():
    return (
        f"Read {CHECKPOINT} and /sandbox/.openclaw/research/study-guide.md. "
        "Reconcile the checkpoint with the researcher session and receipts. "
        "If a source is missing, follow a new public route or send an assignment that can proceed now."
    )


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
    note = continuation_note()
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
