#!/usr/bin/env python3
"""Poll GitHub for owner PRs labeled run-arc and submit ARC GPU jobs.

Run from a clone on a machine that can reach GitHub and submit Slurm jobs:

    python3 scripts/arc/poll_run_arc.py --once
    python3 scripts/arc/poll_run_arc.py --interval 60

The poller never checks out the owner's working tree. Each accepted PR is
fetched into a temporary git worktree at the listed head SHA. Forks and PRs
authored by anyone other than the allowed owner are skipped and logged.
The run-arc label is removed before a job starts so a failed or interrupted
run cannot loop.

Default job, matching scripts/arc/check_gpu.sbatch:

    sbatch --wait --parsable scripts/arc/check_gpu.sbatch

Override a single PR with an owner-authored directive in the PR body or in
the latest owner comment that contains one. Only allowlisted sbatch scripts
and flags are accepted; the text is never passed through a shell.

    arc-run: check_gpu.sbatch single
    arc-run: --partition=gpu --gpus=a40:1 check_gpu.sbatch single
    arc-run: run.sbatch examples/glioblastoma/model.yaml --snapshots on

    ```arc-run
    --partition=a100 --gpus=a100:2
    check_gpu.sbatch all
    ```

Allowed scripts: check_gpu.sbatch, run.sbatch, build_cuda.sbatch.
Allowed sbatch flags: --partition, --gpus, --time, --mem, --cpus-per-task,
--job-name, --export, --constraint.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OWNER = "matthewpeterkort"
DEFAULT_LABEL = "run-arc"
ALLOWED_SCRIPTS = ("check_gpu.sbatch", "run.sbatch", "build_cuda.sbatch")
VALUE_FLAGS = {
    "--partition",
    "--gpus",
    "--time",
    "--mem",
    "--cpus-per-task",
    "--job-name",
    "--export",
    "--constraint",
}
UNSAFE = re.compile(r"[;&|`$<>\\\n\r]")
FENCE = re.compile(r"(?is)```arc-run[^\n]*\n(.*?)```")
LINE = re.compile(r"(?im)^\s*arc-run:\s*(.+?)\s*$")
JOB_ID = re.compile(r"(\d+)")


class PollError(Exception):
    """A recoverable error for one pull request."""


def log(message: str) -> None:
    print(message, flush=True)


def run(
    command: list[str], *, cwd: Path | None = None, check: bool = True
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, cwd=cwd, check=check, text=True, capture_output=True)


def gh_json(args: list[str]) -> object:
    result = run(["gh", *args])
    return json.loads(result.stdout or "null")


def login_of(value: object) -> str:
    if isinstance(value, dict):
        return str(value.get("login") or "")
    return str(value or "")


def repo_info(explicit: str | None) -> tuple[str, str]:
    if explicit:
        owner, _, name = explicit.partition("/")
        if not owner or not name:
            raise SystemExit("--repo must be OWNER/NAME")
        return owner, explicit
    data = gh_json(["repo", "view", "--json", "nameWithOwner,owner"])
    if not isinstance(data, dict):
        raise SystemExit("gh repo view did not return repository metadata")
    return login_of(data.get("owner")), str(data["nameWithOwner"])


def directive_in(text: str) -> str | None:
    if not text:
        return None
    fences = FENCE.findall(text)
    if fences:
        return fences[-1].strip()
    lines = LINE.findall(text)
    if lines:
        return lines[-1].strip()
    return None


def owner_override(pr: dict, allowed_owner: str) -> str | None:
    comments = pr.get("comments") or []
    for item in reversed(comments):
        author = item.get("author") if item.get("author") is not None else item.get("user")
        if login_of(author) != allowed_owner:
            continue
        found = directive_in(str(item.get("body") or ""))
        if found:
            return found
    if login_of(pr.get("author")) == allowed_owner:
        return directive_in(str(pr.get("body") or ""))
    return None


def tokenize(spec: str) -> list[str]:
    if UNSAFE.search(spec):
        raise PollError(f"rejected arc-run text with shell metacharacters: {spec!r}")
    try:
        tokens = shlex.split(spec, posix=True)
    except ValueError as error:
        raise PollError(f"could not parse arc-run text: {error}") from error
    if not tokens:
        raise PollError("empty arc-run directive")
    return tokens


def parse_override(spec: str) -> list[str]:
    tokens = tokenize(spec.replace("\n", " "))
    if tokens[0] == "sbatch":
        tokens = tokens[1:]
    flags: list[str] = []
    index = 0
    while index < len(tokens) and tokens[index].startswith("-"):
        flag = tokens[index]
        name, equals, attached = flag.partition("=")
        if name not in VALUE_FLAGS:
            raise PollError(f"sbatch flag {name} is not allowlisted")
        if equals:
            if not attached or UNSAFE.search(attached):
                raise PollError(f"invalid value for {name}")
            flags.extend([name, attached])
            index += 1
            continue
        if index + 1 >= len(tokens):
            raise PollError(f"{name} needs a value")
        value = tokens[index + 1]
        if value.startswith("-") or UNSAFE.search(value):
            raise PollError(f"invalid value for {name}")
        flags.extend([name, value])
        index += 2
    if index >= len(tokens):
        raise PollError("arc-run directive is missing an ARC script")
    script = Path(tokens[index]).name
    if script not in ALLOWED_SCRIPTS:
        raise PollError(f"{tokens[index]} is not an allowlisted scripts/arc/*.sbatch file")
    args = tokens[index + 1 :]
    for arg in args:
        if UNSAFE.search(arg):
            raise PollError(f"rejected argument {arg!r}")
    return [*flags, f"scripts/arc/{script}", *args]


def default_command(mode: str | None, partition: str | None, gpus: str | None) -> list[str]:
    command: list[str] = []
    if partition:
        command.extend(["--partition", partition])
    if gpus:
        command.extend(["--gpus", gpus])
    command.append("scripts/arc/check_gpu.sbatch")
    if mode:
        command.append(mode)
    return command


def skip_reason(pr: dict, repo_owner: str, allowed_owner: str) -> str | None:
    author = login_of(pr.get("author"))
    head_owner = login_of(pr.get("headRepositoryOwner"))
    if pr.get("isCrossRepository"):
        return f"fork or cross-repository head ({head_owner or 'unknown'})"
    if head_owner and head_owner != repo_owner:
        return f"head repository owner {head_owner} is not {repo_owner}"
    if author != allowed_owner:
        return f"author {author or 'unknown'} is not the allowed owner {allowed_owner}"
    sha = str(pr.get("headRefOid") or "")
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        return "missing or invalid head SHA"
    return None


def remove_label(repo: str, number: int, label: str) -> None:
    run(["gh", "pr", "edit", str(number), "--repo", repo, "--remove-label", label])


def comment(repo: str, number: int, body: str) -> None:
    run(["gh", "pr", "comment", str(number), "--repo", repo, "--body", body])


def tail_text(path: Path, lines: int) -> str:
    if not path.is_file():
        return f"(no log at {path.name})"
    content = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(content[-lines:]) if content else "(empty log)"


def format_comment(
    *,
    status: str,
    sha: str,
    command: list[str],
    job: str | None,
    exit_code: int | None,
    output: str,
) -> str:
    rendered = "sbatch --wait --parsable " + " ".join(shlex.quote(part) for part in command)
    job_line = job if job else "unavailable"
    exit_line = "unavailable" if exit_code is None else str(exit_code)
    return (
        f"ARC GPU check **{status}**\n\n"
        f"- commit: `{sha}`\n"
        f"- command: `{rendered}`\n"
        f"- job: `{job_line}`\n"
        f"- exit: `{exit_line}`\n\n"
        f"```text\n{output}\n```\n"
    )


class JobWaiter:
    def __init__(self) -> None:
        self.job: str | None = None
        self.proc: subprocess.Popen[str] | None = None

    def cancel(self) -> None:
        if self.job:
            subprocess.run(["scancel", self.job], check=False, capture_output=True)
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()


WAITER = JobWaiter()


def submit_and_wait(worktree: Path, command: list[str]) -> tuple[str | None, int, str]:
    log_hint = worktree
    proc = subprocess.Popen(
        ["sbatch", "--wait", "--parsable", *command],
        cwd=worktree,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    WAITER.proc = proc
    job = None
    try:
        assert proc.stdout is not None
        first = proc.stdout.readline()
        if first:
            match = JOB_ID.search(first)
            job = match.group(1) if match else None
            WAITER.job = job
        proc.stdout.read()
        proc.wait()
    except KeyboardInterrupt:
        WAITER.cancel()
        proc.wait()
        raise
    WAITER.proc = None
    log_path = log_hint / f"slurm-{job}.out" if job else log_hint / "slurm.out"
    return job, proc.returncode if proc.returncode is not None else 1, str(log_path)


def add_worktree(repo_root: Path, number: int, sha: str) -> Path:
    run(["git", "-C", str(repo_root), "fetch", "--no-tags", "origin", f"pull/{number}/head"])
    fetched = run(["git", "-C", str(repo_root), "rev-parse", "FETCH_HEAD"]).stdout.strip()
    if fetched != sha:
        raise PollError(f"fetched {fetched} but PR head is {sha}")
    destination = Path(tempfile.mkdtemp(prefix=f"physicell-run-arc-{number}-"))
    try:
        run(["git", "-C", str(repo_root), "worktree", "add", "--detach", str(destination), sha])
        checked = run(["git", "-C", str(destination), "rev-parse", "HEAD"]).stdout.strip()
        if checked != sha:
            raise PollError(f"worktree HEAD {checked} does not match {sha}")
    except Exception:
        remove_worktree(repo_root, destination)
        raise
    return destination


def remove_worktree(repo_root: Path, destination: Path) -> None:
    subprocess.run(
        ["git", "-C", str(repo_root), "worktree", "remove", "--force", str(destination)],
        check=False,
        capture_output=True,
    )
    shutil.rmtree(destination, ignore_errors=True)
    subprocess.run(["git", "-C", str(repo_root), "worktree", "prune"], check=False, capture_output=True)


def process_pr(args: argparse.Namespace, repo_owner: str, repo: str, summary: dict) -> None:
    number = int(summary["number"])
    pr = gh_json(
        [
            "pr",
            "view",
            str(number),
            "--repo",
            repo,
            "--json",
            "number,author,body,headRefOid,isCrossRepository,headRepositoryOwner,labels",
        ]
    )
    if not isinstance(pr, dict):
        log(f"PR #{number}: could not read pull request metadata")
        return
    comments = gh_json(["api", f"repos/{repo}/issues/{number}/comments", "--paginate"])
    pr["comments"] = comments if isinstance(comments, list) else []
    labels = {str(label.get("name") or "") for label in pr.get("labels") or [] if isinstance(label, dict)}
    if args.label not in labels:
        log(f"PR #{number}: label {args.label} is no longer present")
        return

    reason = skip_reason(pr, repo_owner, args.allowed_owner)
    if reason:
        log(f"PR #{number}: skipped ({reason})")
        return

    sha = str(pr["headRefOid"])
    try:
        override = owner_override(pr, args.allowed_owner)
        command = (
            parse_override(override) if override else default_command(args.mode, args.partition, args.gpus)
        )
    except PollError as error:
        log(f"PR #{number}: invalid override ({error})")
        remove_label(repo, number, args.label)
        comment(
            repo,
            number,
            format_comment(
                status="failed",
                sha=sha,
                command=["scripts/arc/check_gpu.sbatch"],
                job=None,
                exit_code=2,
                output=str(error),
            ),
        )
        return

    log(f"PR #{number}: removing label {args.label} before checkout of {sha}")
    remove_label(repo, number, args.label)

    worktree = None
    job = None
    exit_code = None
    output = ""
    status = "failed"
    try:
        worktree = add_worktree(ROOT, number, sha)
        log(f"PR #{number}: submitting {' '.join(command)} from {worktree}")
        job, exit_code, log_path = submit_and_wait(worktree, command)
        output = tail_text(Path(log_path), args.tail)
        status = "passed" if exit_code == 0 else "failed"
        log(f"PR #{number}: job {job or 'unavailable'} exit {exit_code}")
    except PollError as error:
        output = str(error)
        log(f"PR #{number}: {error}")
    except subprocess.CalledProcessError as error:
        output = (error.stderr or error.stdout or str(error)).strip()
        log(f"PR #{number}: command failed: {output}")
    finally:
        WAITER.job = None
        if worktree is not None:
            remove_worktree(ROOT, worktree)

    comment(
        repo,
        number,
        format_comment(status=status, sha=sha, command=command, job=job, exit_code=exit_code, output=output),
    )


def poll_once(args: argparse.Namespace, repo_owner: str, repo: str) -> None:
    listed = gh_json(
        ["pr", "list", "--repo", repo, "--state", "open", "--label", args.label, "--json", "number,title"]
    )
    if not listed:
        log(f"no open PRs labeled {args.label}")
        return
    if not isinstance(listed, list):
        raise SystemExit("gh pr list did not return a list")
    for summary in listed:
        process_pr(args, repo_owner, repo, summary)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Poll owner PRs labeled run-arc and run ARC GPU checks.")
    parser.add_argument("--once", action="store_true", help="poll once and exit")
    parser.add_argument("--interval", type=int, default=60, help="seconds between polls (default: 60)")
    parser.add_argument("--label", default=DEFAULT_LABEL)
    parser.add_argument("--repo", help="OWNER/NAME (default: gh repo view)")
    parser.add_argument(
        "--allowed-owner",
        default=os.environ.get("RUN_ARC_ALLOWED_OWNER", ""),
        help="GitHub login allowed to trigger jobs (default: repo owner, else matthewpeterkort)",
    )
    parser.add_argument("--mode", choices=("all", "single", "kernels"), help="default check_gpu.sbatch mode")
    parser.add_argument("--partition", help="default Slurm partition override")
    parser.add_argument("--gpus", help="default Slurm GPU request override")
    parser.add_argument("--tail", type=int, default=40, help="log lines to post (default: 40)")
    args = parser.parse_args(argv)
    if args.interval < 1:
        parser.error("--interval must be at least 1")
    if args.tail < 1:
        parser.error("--tail must be at least 1")
    return args


def require_tools() -> None:
    missing = [name for name in ("gh", "git", "sbatch") if shutil.which(name) is None]
    if missing:
        raise SystemExit("missing required commands: " + ", ".join(missing))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    require_tools()
    repo_owner, repo = repo_info(args.repo)
    if not args.allowed_owner:
        args.allowed_owner = repo_owner or DEFAULT_OWNER

    stopping = False

    def stop(signum: int, _frame: object) -> None:
        nonlocal stopping
        stopping = True
        log(f"received signal {signum}; stopping")
        WAITER.cancel()

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    while not stopping:
        poll_once(args, repo_owner, repo)
        if args.once or stopping:
            break
        for _ in range(args.interval):
            if stopping:
                break
            time.sleep(1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
