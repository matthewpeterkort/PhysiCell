"""Resume idle research without overriding a pause, completed goal or deadline."""
import errno
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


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
    note = (
        "The study is unfinished and the researcher is idle. Read /sandbox/.openclaw/research/study-guide.md. "
        "A failed candidate leaves its paper result open. Review recent checkpoints separately, "
        "including ones before HEAD. Choose an unresolved result and dispatch the cheapest "
        "test that could change the conclusion to the existing researcher before ending this turn. "
        "For a missing input, dispatch a bounded sensitivity test or work on another open result."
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
    if any(row.get("hasActiveRun") is not False or row.get("backgroundProcessCount")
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
