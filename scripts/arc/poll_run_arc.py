#!/usr/bin/env python3
"""Poll GitHub for owner PRs labeled run-arc and submit ARC GPU jobs.

From a workstation that can reach GitHub and SSH to ARC:

    python3 scripts/arc/poll_run_arc.py --ssh-host <arc-ssh-host> --remote-repo ~/PhysiCell --once
    python3 scripts/arc/poll_run_arc.py --ssh-host <arc-ssh-host> --remote-repo ~/PhysiCell --interval 60

From an ARC login node with local Slurm tools:

    python3 scripts/arc/poll_run_arc.py --once
    python3 scripts/arc/poll_run_arc.py --interval 60

The poller never checks out the owner's working tree. Each accepted PR is
fetched into a temporary git worktree at the listed head SHA. Forks and PRs
authored by anyone other than the allowed owner are skipped and logged.
The run-arc label is removed before a job starts so a failed or interrupted
run cannot loop.

When --ssh-host is set, git fetch, SHA checks, the worktree, sbatch, log
tail, scancel and cleanup all run on the remote ARC host. The worktree is
created on shared storage next to --remote-repo, not in login-node /tmp,
because check_gpu.sbatch copies files from the submission directory on a
compute node.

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
import secrets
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
DEFAULT_REMOTE_REPO = "~/PhysiCell"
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
SAFE_HOST = re.compile(r"^[A-Za-z0-9._@-]+$")
SAFE_PATH = re.compile(r"^[A-Za-z0-9._~+/-]+$")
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


def require_safe_host(host: str) -> str:
    if not SAFE_HOST.fullmatch(host):
        raise SystemExit(f"unsafe --ssh-host value: {host!r}")
    return host


def remote_path_expr(path: str) -> str:
    if not path or not SAFE_PATH.fullmatch(path) or ".." in path.split("/"):
        raise PollError(f"unsafe remote path {path!r}")
    if path == "~":
        return '"$HOME"'
    if path.startswith("~/"):
        rest = path[2:]
        return '"$HOME"' if not rest else '"$HOME"/' + shlex.quote(rest)
    return shlex.quote(path)


def default_worktree_root(remote_repo: str) -> str:
    return remote_repo.rstrip("/") + "-run-arc"


def quote_remote_argv(argv: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in argv)


def ssh_script(host: str, script: str) -> list[str]:
    return ["ssh", require_safe_host(host), script]


def remote_git(repo: str, args: list[str]) -> str:
    return f"git -C {remote_path_expr(repo)} {quote_remote_argv(args)}"


class JobWaiter:
    def __init__(self) -> None:
        self.job: str | None = None
        self.proc: subprocess.Popen[str] | None = None
        self.ssh_host: str | None = None
        self.remote_repo: str | None = None
        self.worktree: str | None = None

    def cancel(self) -> None:
        if self.job:
            if self.ssh_host:
                script = f"scancel {shlex.quote(self.job)}"
                subprocess.run(ssh_script(self.ssh_host, script), check=False, capture_output=True)
            else:
                subprocess.run(["scancel", self.job], check=False, capture_output=True)
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
        if self.ssh_host and self.remote_repo and self.worktree:
            remove_remote_worktree(self.ssh_host, self.remote_repo, self.worktree)
            self.worktree = None


WAITER = JobWaiter()


def wait_for_job(proc: subprocess.Popen[str]) -> tuple[str | None, int]:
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
    return job, proc.returncode if proc.returncode is not None else 1


def submit_and_wait(worktree: Path, command: list[str]) -> tuple[str | None, int, str]:
    proc = subprocess.Popen(
        ["sbatch", "--wait", "--parsable", *command],
        cwd=worktree,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    job, exit_code = wait_for_job(proc)
    log_path = worktree / f"slurm-{job}.out" if job else worktree / "slurm.out"
    return job, exit_code, str(log_path)


def submit_and_wait_remote(
    host: str, worktree: str, command: list[str]
) -> tuple[str | None, int]:
    remote = (
        f"cd {remote_path_expr(worktree)} && "
        f"{quote_remote_argv(['sbatch', '--wait', '--parsable', *command])}"
    )
    proc = subprocess.Popen(
        ssh_script(host, remote),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    return wait_for_job(proc)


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


def ssh_checked(host: str, script: str) -> str:
    result = run(ssh_script(host, script))
    return result.stdout.strip()


def resolve_remote_path(host: str, path: str, *, create: bool = False) -> str:
    expr = remote_path_expr(path)
    script = f"mkdir -p {expr} && cd {expr} && pwd" if create else f"cd {expr} && pwd"
    resolved = ssh_checked(host, script)
    if not resolved.startswith("/") or not SAFE_PATH.fullmatch(resolved):
        raise PollError(f"could not resolve remote path {path!r}")
    return resolved


def add_remote_worktree(host: str, remote_repo: str, worktree_root: str, number: int, sha: str) -> str:
    ssh_checked(host, remote_git(remote_repo, ["fetch", "--no-tags", "origin", f"pull/{number}/head"]))
    fetched = ssh_checked(host, remote_git(remote_repo, ["rev-parse", "FETCH_HEAD"]))
    if fetched != sha:
        raise PollError(f"fetched {fetched} but PR head is {sha}")
    ssh_checked(host, f"mkdir -p {remote_path_expr(worktree_root)}")
    destination = f"{worktree_root.rstrip('/')}/pr-{number}-{sha[:12]}-{secrets.token_hex(4)}"
    try:
        ssh_checked(
            host,
            remote_git(remote_repo, ["worktree", "add", "--detach", destination, sha]),
        )
        checked = ssh_checked(host, remote_git(destination, ["rev-parse", "HEAD"]))
        if checked != sha:
            raise PollError(f"worktree HEAD {checked} does not match {sha}")
    except Exception:
        remove_remote_worktree(host, remote_repo, destination)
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


def remove_remote_worktree(host: str, remote_repo: str, destination: str) -> None:
    subprocess.run(
        ssh_script(host, remote_git(remote_repo, ["worktree", "remove", "--force", destination])),
        check=False,
        capture_output=True,
    )
    subprocess.run(
        ssh_script(host, f"rm -rf -- {remote_path_expr(destination)}"),
        check=False,
        capture_output=True,
    )
    subprocess.run(
        ssh_script(host, remote_git(remote_repo, ["worktree", "prune"])),
        check=False,
        capture_output=True,
    )


def remote_tail(host: str, worktree: str, job: str | None, lines: int) -> str:
    name = f"slurm-{job}.out" if job else "slurm.out"
    path = f"{worktree.rstrip('/')}/{name}"
    script = (
        f"if [ -f {remote_path_expr(path)} ]; then "
        f"tail -n {int(lines)} {remote_path_expr(path)}; "
        f"else printf '%s\\n' {shlex.quote(f'(no log at {name})')}; fi"
    )
    result = subprocess.run(ssh_script(host, script), check=False, text=True, capture_output=True)
    text = (result.stdout or "").strip()
    return text or f"(no log at {name})"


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

    worktree: Path | str | None = None
    job = None
    exit_code = None
    output = ""
    status = "failed"
    try:
        if args.ssh_host:
            worktree = add_remote_worktree(
                args.ssh_host, args.remote_repo, args.remote_worktree_root, number, sha
            )
            WAITER.ssh_host = args.ssh_host
            WAITER.remote_repo = args.remote_repo
            WAITER.worktree = worktree
            log(f"PR #{number}: submitting {' '.join(command)} from {args.ssh_host}:{worktree}")
            job, exit_code = submit_and_wait_remote(args.ssh_host, worktree, command)
            output = remote_tail(args.ssh_host, worktree, job, args.tail)
        else:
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
            if args.ssh_host:
                remove_remote_worktree(args.ssh_host, args.remote_repo, str(worktree))
            else:
                remove_worktree(ROOT, Path(worktree))
        WAITER.worktree = None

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
    parser.add_argument(
        "--ssh-host",
        default=os.environ.get("RUN_ARC_SSH_HOST", ""),
        help="ARC SSH host; when set, submit remotely instead of using local sbatch",
    )
    parser.add_argument(
        "--remote-repo",
        default=os.environ.get("RUN_ARC_REMOTE_REPO", DEFAULT_REMOTE_REPO),
        help="ARC checkout used for fetch and worktrees (default: ~/PhysiCell)",
    )
    parser.add_argument(
        "--remote-worktree-root",
        default=os.environ.get("RUN_ARC_REMOTE_WORKTREE_ROOT", ""),
        help="shared-storage directory for remote worktrees (default: <remote-repo>-run-arc)",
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
    if args.ssh_host:
        require_safe_host(args.ssh_host)
        remote_path_expr(args.remote_repo)
        if not args.remote_worktree_root:
            args.remote_worktree_root = default_worktree_root(args.remote_repo)
        remote_path_expr(args.remote_worktree_root)
    return args


def require_tools(ssh_host: str | None = None) -> None:
    needed = ("gh", "ssh") if ssh_host else ("gh", "git", "sbatch")
    missing = [name for name in needed if shutil.which(name) is None]
    if missing:
        raise SystemExit("missing required commands: " + ", ".join(missing))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    require_tools(args.ssh_host or None)
    repo_owner, repo = repo_info(args.repo)
    if not args.allowed_owner:
        args.allowed_owner = repo_owner or DEFAULT_OWNER
    if args.ssh_host:
        args.remote_repo = resolve_remote_path(args.ssh_host, args.remote_repo)
        args.remote_worktree_root = resolve_remote_path(
            args.ssh_host, args.remote_worktree_root, create=True
        )
    WAITER.ssh_host = args.ssh_host or None
    WAITER.remote_repo = args.remote_repo if args.ssh_host else None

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
