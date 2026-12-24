#!/usr/bin/env python3
"""Poll GitHub for owner PRs labeled run-arc and submit ARC GPU jobs.

From a workstation that can reach GitHub and SSH to ARC:

    python3 scripts/arc/poll_run_arc.py --ssh-host <arc-ssh-host> --once
    python3 scripts/arc/poll_run_arc.py --ssh-host <arc-ssh-host> --interval 60

From an ARC login node with local Slurm tools:

    python3 scripts/arc/poll_run_arc.py --once
    python3 scripts/arc/poll_run_arc.py --interval 60

The poller never checks out the owner's working tree. Each accepted PR is
fetched locally and verified against the listed head SHA. Forks and PRs
authored by anyone other than the allowed owner are skipped and logged.
The run-arc label is removed before a job starts so a failed or interrupted
run cannot loop.

When --ssh-host is set, the verified commit is streamed to a fresh directory
under $HOME on ARC with git archive. ARC does not need a git clone. sbatch,
the log tail, scancel and cleanup all run over SSH. The stage directory is
created under $HOME, or under --remote-stage-dir, so compute nodes can read
the submitted source. Login-node /tmp is not used.

Default job requests one GPU on the first free gpu or a100 partition and
runs the single-GPU suites:

    sbatch --wait --parsable --partition gpu,a100 --gpus 1 scripts/arc/check_gpu.sbatch single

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
SAFE_HOST = re.compile(r"^[A-Za-z0-9._@-]+$")
SAFE_PATH = re.compile(r"^[A-Za-z0-9._~+/-]+$")
FENCE = re.compile(r"(?is)```arc-run[^\n]*\n(.*?)```")
LINE = re.compile(r"(?im)^\s*arc-run:\s*(.+?)\s*$")
PARSABLE_JOB = re.compile(r"^(\d+)(?:;[A-Za-z0-9._-]+)?$")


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
        return ""
    content = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(content[-lines:]) if content else ""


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


def quote_remote_argv(argv: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in argv)


def ssh_script(host: str, script: str) -> list[str]:
    return ["ssh", require_safe_host(host), script]


def fetch_pr_head(repo_root: Path, number: int, sha: str) -> None:
    run(["git", "-C", str(repo_root), "fetch", "--no-tags", "origin", f"pull/{number}/head"])
    fetched = run(["git", "-C", str(repo_root), "rev-parse", "FETCH_HEAD"]).stdout.strip()
    if fetched != sha:
        raise PollError(f"fetched {fetched} but PR head is {sha}")


class JobWaiter:
    def __init__(self) -> None:
        self.job: str | None = None
        self.proc: subprocess.Popen[str] | None = None
        self.ssh_host: str | None = None
        self.stage: str | None = None

    def cancel(self) -> None:
        if self.job:
            if self.ssh_host:
                script = f"scancel {shlex.quote(self.job)}"
                subprocess.run(ssh_script(self.ssh_host, script), check=False, capture_output=True)
            else:
                subprocess.run(["scancel", self.job], check=False, capture_output=True)
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
        if self.ssh_host and self.stage:
            remove_remote_stage(self.ssh_host, self.stage)
            self.stage = None


WAITER = JobWaiter()


def parse_job_id(text: str) -> str | None:
    for line in text.splitlines():
        match = PARSABLE_JOB.fullmatch(line.strip())
        if match:
            return match.group(1)
    return None


def wait_for_job(proc: subprocess.Popen[str]) -> tuple[str | None, int, str]:
    WAITER.proc = proc
    job = None
    chunks: list[str] = []
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            chunks.append(line)
            if job is None:
                job = parse_job_id(line)
                WAITER.job = job
        proc.wait()
    except KeyboardInterrupt:
        WAITER.cancel()
        proc.wait()
        raise
    WAITER.proc = None
    output = "".join(chunks).strip()
    if job is None:
        job = parse_job_id(output)
        WAITER.job = job
    return job, proc.returncode if proc.returncode is not None else 1, output


def submit_and_wait(worktree: Path, command: list[str]) -> tuple[str | None, int, str, str]:
    proc = subprocess.Popen(
        ["sbatch", "--wait", "--parsable", *command],
        cwd=worktree,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=1,
    )
    job, exit_code, submit_output = wait_for_job(proc)
    log_path = worktree / f"slurm-{job}.out" if job else worktree / "slurm.out"
    return job, exit_code, str(log_path), submit_output


def submit_and_wait_remote(host: str, stage: str, command: list[str]) -> tuple[str | None, int, str]:
    remote = (
        f"cd {remote_path_expr(stage)} && "
        f"{quote_remote_argv(['sbatch', '--wait', '--parsable', *command])}"
    )
    proc = subprocess.Popen(
        ssh_script(host, remote),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=1,
    )
    return wait_for_job(proc)


def submit_notes(submit_output: str) -> str:
    notes = [
        line
        for line in submit_output.splitlines()
        if line.strip() and not PARSABLE_JOB.fullmatch(line.strip())
    ]
    return "\n".join(notes)


def job_output(log_tail: str, submit_output: str, *, job: str | None) -> str:
    if job is None or not log_tail:
        return submit_output or log_tail or "(no sbatch output)"
    notes = submit_notes(submit_output)
    if notes:
        return f"{notes}\n{log_tail}"
    return log_tail


def add_worktree(repo_root: Path, number: int, sha: str) -> Path:
    fetch_pr_head(repo_root, number, sha)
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


def create_remote_stage(host: str, stage_dir: str) -> str:
    if stage_dir:
        root = remote_path_expr(stage_dir)
        script = f"mkdir -p {root} && mktemp -d {root}/.physicell-run-arc-XXXXXX"
    else:
        script = 'mktemp -d "$HOME/.physicell-run-arc-XXXXXX"'
    destination = ssh_checked(host, script)
    if not destination.startswith("/") or not SAFE_PATH.fullmatch(destination):
        raise PollError(f"could not create remote stage directory: {destination!r}")
    return destination


def stream_archive(host: str, sha: str, stage: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise PollError(f"refusing to archive invalid SHA {sha!r}")
    archive = subprocess.Popen(
        ["git", "-C", str(ROOT), "archive", "--format=tar", sha],
        stdout=subprocess.PIPE,
    )
    try:
        extract = subprocess.run(
            ssh_script(host, f"tar -C {remote_path_expr(stage)} -xf -"),
            stdin=archive.stdout,
            check=False,
            capture_output=True,
        )
    finally:
        if archive.stdout is not None:
            archive.stdout.close()
        archive.wait()
    if archive.returncode:
        raise PollError(f"git archive failed for {sha}")
    if extract.returncode:
        detail = (extract.stderr or extract.stdout or b"").decode("utf-8", "replace").strip()
        raise PollError(detail or f"remote tar extract failed in {stage}")


def stage_remote_commit(host: str, stage_dir: str, number: int, sha: str) -> str:
    fetch_pr_head(ROOT, number, sha)
    destination = create_remote_stage(host, stage_dir)
    try:
        stream_archive(host, sha, destination)
    except Exception:
        remove_remote_stage(host, destination)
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


def remove_remote_stage(host: str, destination: str) -> None:
    subprocess.run(
        ssh_script(host, f"rm -rf -- {remote_path_expr(destination)}"),
        check=False,
        capture_output=True,
    )


def remote_tail(host: str, stage: str, job: str | None, lines: int) -> str:
    if not job:
        return ""
    path = f"{stage.rstrip('/')}/slurm-{job}.out"
    script = (
        f"if [ -f {remote_path_expr(path)} ]; then "
        f"tail -n {int(lines)} {remote_path_expr(path)}; "
        f"fi"
    )
    result = subprocess.run(ssh_script(host, script), check=False, text=True, capture_output=True)
    return (result.stdout or "").strip()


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
            worktree = stage_remote_commit(args.ssh_host, args.remote_stage_dir, number, sha)
            WAITER.ssh_host = args.ssh_host
            WAITER.stage = worktree
            log(f"PR #{number}: submitting {' '.join(command)} from {args.ssh_host}:{worktree}")
            job, exit_code, submit_output = submit_and_wait_remote(args.ssh_host, worktree, command)
            output = job_output(
                remote_tail(args.ssh_host, worktree, job, args.tail),
                submit_output,
                job=job,
            )
        else:
            worktree = add_worktree(ROOT, number, sha)
            log(f"PR #{number}: submitting {' '.join(command)} from {worktree}")
            job, exit_code, log_path, submit_output = submit_and_wait(worktree, command)
            output = job_output(tail_text(Path(log_path), args.tail), submit_output, job=job)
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
                remove_remote_stage(args.ssh_host, str(worktree))
            else:
                remove_worktree(ROOT, Path(worktree))
        WAITER.stage = None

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
        "--remote-stage-dir",
        default=os.environ.get("RUN_ARC_REMOTE_STAGE_DIR", ""),
        help="shared-storage parent for remote stage directories (default: $HOME)",
    )
    parser.add_argument(
        "--mode",
        choices=("all", "single", "kernels"),
        default="single",
        help="default check_gpu.sbatch mode (default: single)",
    )
    parser.add_argument(
        "--partition",
        default="gpu,a100",
        help="default Slurm partition list (default: gpu,a100)",
    )
    parser.add_argument("--gpus", default="1", help="default Slurm GPU request (default: 1)")
    parser.add_argument("--tail", type=int, default=40, help="log lines to post (default: 40)")
    args = parser.parse_args(argv)
    if args.interval < 1:
        parser.error("--interval must be at least 1")
    if args.tail < 1:
        parser.error("--tail must be at least 1")
    if args.ssh_host:
        require_safe_host(args.ssh_host)
        if args.remote_stage_dir:
            remote_path_expr(args.remote_stage_dir)
    return args


def require_tools(ssh_host: str | None = None) -> None:
    needed = ("gh", "git", "ssh") if ssh_host else ("gh", "git", "sbatch")
    missing = [name for name in needed if shutil.which(name) is None]
    if missing:
        raise SystemExit("missing required commands: " + ", ".join(missing))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    require_tools(args.ssh_host or None)
    repo_owner, repo = repo_info(args.repo)
    if not args.allowed_owner:
        args.allowed_owner = repo_owner or DEFAULT_OWNER
    WAITER.ssh_host = args.ssh_host or None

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
