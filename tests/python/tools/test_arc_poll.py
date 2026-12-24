"""Safety and command parsing for the local ARC pull-request poller."""

import os
from pathlib import Path

from scripts.arc import poll_run_arc as poll

OWNER = "matthewpeterkort"
SHA = "a" * 40


def trusted_pr(**overrides):
    pr = {
        "number": 17,
        "author": {"login": OWNER},
        "body": "",
        "comments": [],
        "headRefOid": SHA,
        "isCrossRepository": False,
        "headRepositoryOwner": {"login": OWNER},
        "labels": [{"name": "run-arc"}],
    }
    pr.update(overrides)
    return pr


def test_default_command_uses_the_existing_gpu_check():
    args = poll.parse_args(["--once"])
    assert (args.mode, args.partition, args.gpus) == ("single", "gpu,a100", "1")
    assert poll.default_command(args.mode, args.partition, args.gpus) == [
        "--partition",
        "gpu,a100",
        "--gpus",
        "1",
        "scripts/arc/check_gpu.sbatch",
        "single",
    ]
    override = poll.parse_args(["--mode", "all", "--partition", "a100", "--gpus", "a100:2"])
    assert poll.default_command(override.mode, override.partition, override.gpus) == [
        "--partition",
        "a100",
        "--gpus",
        "a100:2",
        "scripts/arc/check_gpu.sbatch",
        "all",
    ]


def test_parse_override_accepts_allowlisted_scripts_and_flags():
    assert poll.parse_override("check_gpu.sbatch single") == [
        "scripts/arc/check_gpu.sbatch",
        "single",
    ]
    assert poll.parse_override("--partition=gpu --gpus=a40:1 check_gpu.sbatch single") == [
        "--partition",
        "gpu",
        "--gpus",
        "a40:1",
        "scripts/arc/check_gpu.sbatch",
        "single",
    ]
    assert poll.parse_override("--partition=gpu,a100 --gpus=1 check_gpu.sbatch single") == [
        "--partition",
        "gpu,a100",
        "--gpus",
        "1",
        "scripts/arc/check_gpu.sbatch",
        "single",
    ]
    assert poll.parse_override("sbatch scripts/arc/run.sbatch examples/glioblastoma/model.yaml --snapshots on") == [
        "scripts/arc/run.sbatch",
        "examples/glioblastoma/model.yaml",
        "--snapshots",
        "on",
    ]
    assert poll.parse_override("--export ALL,SLOT_BITS=64\ncheck_gpu.sbatch") == [
        "--export",
        "ALL,SLOT_BITS=64",
        "scripts/arc/check_gpu.sbatch",
    ]


def test_parse_override_rejects_shell_and_unknown_targets():
    for spec in (
        "check_gpu.sbatch; rm -rf /",
        "run.sbatch $(whoami)",
        "make check",
        "scripts/evil.sbatch",
        "--wrap id check_gpu.sbatch",
        "--partition",
    ):
        try:
            poll.parse_override(spec)
        except poll.PollError:
            continue
        raise AssertionError(f"accepted unsafe override {spec!r}")


def test_owner_override_prefers_latest_owner_comment_and_ignores_others():
    pr = trusted_pr(
        body="arc-run: check_gpu.sbatch kernels",
        comments=[
            {"user": {"login": "someone"}, "body": "arc-run: run.sbatch examples/x.yaml"},
            {"user": {"login": OWNER}, "body": "please rerun\narc-run: check_gpu.sbatch single"},
            {"user": {"login": OWNER}, "body": "no directive here"},
        ],
    )
    assert poll.owner_override(pr, OWNER) == "check_gpu.sbatch single"
    pr["comments"] = [{"user": {"login": "someone"}, "body": "arc-run: check_gpu.sbatch kernels"}]
    assert poll.owner_override(pr, OWNER) == "check_gpu.sbatch kernels"
    pr["author"] = {"login": "someone"}
    assert poll.owner_override(pr, OWNER) is None


def test_fenced_override_wins_over_a_plain_line():
    text = "arc-run: check_gpu.sbatch kernels\n\n```arc-run\ncheck_gpu.sbatch single\n```\n"
    assert poll.directive_in(text) == "check_gpu.sbatch single"


def test_skip_reason_blocks_forks_and_other_authors():
    assert poll.skip_reason(trusted_pr(), OWNER, OWNER) is None
    assert "fork" in poll.skip_reason(trusted_pr(isCrossRepository=True), OWNER, OWNER)
    assert "author" in poll.skip_reason(trusted_pr(author={"login": "dependabot[bot]"}), OWNER, OWNER)
    other_head = trusted_pr(headRepositoryOwner={"login": "other"})
    assert "head repository owner" in poll.skip_reason(other_head, OWNER, OWNER)


def fake_gh(pr):
    def _gh(args):
        if args and args[0] == "api":
            return pr.get("comments") or []
        return pr

    return _gh


def test_process_pr_skips_untrusted_without_checkout(monkeypatch):
    calls = []
    monkeypatch.setattr(poll, "gh_json", fake_gh(trusted_pr(isCrossRepository=True)))
    monkeypatch.setattr(poll, "remove_label", lambda *a, **k: calls.append("label"))
    monkeypatch.setattr(poll, "add_worktree", lambda *a, **k: calls.append("worktree"))
    monkeypatch.setattr(poll, "comment", lambda *a, **k: calls.append("comment"))
    args = poll.parse_args(["--once", "--repo", f"{OWNER}/PhysiCell", "--allowed-owner", OWNER])
    poll.process_pr(args, OWNER, f"{OWNER}/PhysiCell", {"number": 17})
    assert calls == []


def test_process_pr_runs_trusted_override_and_posts_the_command(monkeypatch, tmp_path):
    posted = {}
    worktree = tmp_path / "wt"
    worktree.mkdir()
    (worktree / "slurm-4242.out").write_text("GPU_CHECK job=4242 source=abc exit=0 mode=single slots=32\n")

    monkeypatch.setattr(
        poll,
        "gh_json",
        fake_gh(trusted_pr(body="arc-run: --partition=gpu --gpus=a40:1 check_gpu.sbatch single")),
    )
    monkeypatch.setattr(poll, "remove_label", lambda repo, number, label: posted.setdefault("unlabeled", True))
    monkeypatch.setattr(poll, "add_worktree", lambda root, number, sha: worktree)
    monkeypatch.setattr(poll, "remove_worktree", lambda root, destination: posted.setdefault("cleaned", True))
    def fake_submit(destination, command):
        posted["command"] = command
        return "4242", 0, str(worktree / "slurm-4242.out"), "4242"

    monkeypatch.setattr(poll, "submit_and_wait", fake_submit)
    monkeypatch.setattr(poll, "comment", lambda repo, number, body: posted.setdefault("body", body))

    args = poll.parse_args(["--once", "--repo", f"{OWNER}/PhysiCell", "--allowed-owner", OWNER])
    poll.process_pr(args, OWNER, f"{OWNER}/PhysiCell", {"number": 17})

    assert posted["unlabeled"] is True
    assert posted["cleaned"] is True
    assert posted["command"] == [
        "--partition",
        "gpu",
        "--gpus",
        "a40:1",
        "scripts/arc/check_gpu.sbatch",
        "single",
    ]
    assert "passed" in posted["body"]
    assert SHA in posted["body"]
    assert "4242" in posted["body"]
    assert "scripts/arc/check_gpu.sbatch single" in posted["body"]
    assert "GPU_CHECK job=4242" in posted["body"]


def test_failed_job_still_comments_after_the_label_is_removed(monkeypatch, tmp_path):
    posted = {}
    worktree = tmp_path / "wt"
    worktree.mkdir()
    monkeypatch.setattr(poll, "gh_json", fake_gh(trusted_pr()))
    monkeypatch.setattr(poll, "remove_label", lambda *a, **k: posted.setdefault("unlabeled", True))
    monkeypatch.setattr(poll, "add_worktree", lambda *a, **k: worktree)
    monkeypatch.setattr(poll, "remove_worktree", lambda *a, **k: None)
    monkeypatch.setattr(
        poll, "submit_and_wait", lambda *a, **k: ("7", 1, str(worktree / "missing.out"), "sbatch: error: Batch job failed")
    )
    monkeypatch.setattr(poll, "comment", lambda repo, number, body: posted.setdefault("body", body))
    args = poll.parse_args(["--once", "--allowed-owner", OWNER])
    poll.process_pr(args, OWNER, f"{OWNER}/PhysiCell", {"number": 17})
    assert posted["unlabeled"] is True
    assert "failed" in posted["body"]
    assert "scripts/arc/check_gpu.sbatch single" in posted["body"]
    assert "gpu,a100" in posted["body"]
    assert "--gpus 1" in posted["body"]
    assert "sbatch: error: Batch job failed" in posted["body"]


def test_process_pr_uses_owner_comment_override(monkeypatch, tmp_path):
    posted = {}
    worktree = tmp_path / "wt"
    worktree.mkdir()
    pr = trusted_pr(
        body="arc-run: check_gpu.sbatch kernels",
        comments=[{"user": {"login": OWNER}, "body": "arc-run: run.sbatch examples/glioblastoma/model.yaml"}],
    )
    monkeypatch.setattr(poll, "gh_json", fake_gh(pr))
    monkeypatch.setattr(poll, "remove_label", lambda *a, **k: None)
    monkeypatch.setattr(poll, "add_worktree", lambda *a, **k: worktree)
    monkeypatch.setattr(poll, "remove_worktree", lambda *a, **k: None)

    def fake_submit(destination, command):
        posted["command"] = command
        return "9", 0, str(worktree / "missing.out"), "9"

    monkeypatch.setattr(poll, "submit_and_wait", fake_submit)
    monkeypatch.setattr(poll, "comment", lambda repo, number, body: posted.setdefault("body", body))
    args = poll.parse_args(["--once", "--allowed-owner", OWNER])
    poll.process_pr(args, OWNER, f"{OWNER}/PhysiCell", {"number": 17})
    assert posted["command"] == ["scripts/arc/run.sbatch", "examples/glioblastoma/model.yaml"]
    assert "scripts/arc/run.sbatch" in posted["body"]


def test_parse_args_reads_ssh_flags_and_env(monkeypatch):
    monkeypatch.setenv("RUN_ARC_SSH_HOST", "arc.example")
    monkeypatch.setenv("RUN_ARC_REMOTE_STAGE_DIR", "~/arc-stage")
    args = poll.parse_args(["--once"])
    assert args.ssh_host == "arc.example"
    assert args.remote_stage_dir == "~/arc-stage"
    args = poll.parse_args(["--ssh-host", "user@arc", "--remote-stage-dir", "/home/me/arc-stage"])
    assert args.ssh_host == "user@arc"
    assert args.remote_stage_dir == "/home/me/arc-stage"
    assert not hasattr(args, "remote_repo")


def test_require_tools_ssh_mode_needs_git_and_skips_local_sbatch(monkeypatch):
    monkeypatch.setattr(
        poll.shutil, "which", lambda name: "/usr/bin/" + name if name in {"gh", "git", "ssh"} else None
    )
    poll.require_tools("arc.example")
    try:
        poll.require_tools(None)
    except SystemExit as error:
        assert "sbatch" in str(error)
    else:
        raise AssertionError("local mode accepted a missing sbatch")
    monkeypatch.setattr(poll.shutil, "which", lambda name: "/usr/bin/" + name if name in {"gh", "ssh"} else None)
    try:
        poll.require_tools("arc.example")
    except SystemExit as error:
        assert "git" in str(error)
    else:
        raise AssertionError("ssh mode accepted a missing git")


def test_ssh_mode_quotes_remote_sbatch_and_archive_extract():
    assert poll.remote_path_expr("~/arc-stage") == '"$HOME"/arc-stage'
    command = poll.parse_override("--partition=gpu --gpus=a40:1 check_gpu.sbatch single")
    remote = (
        f"cd {poll.remote_path_expr('/home/me/.physicell-run-arc-abc123')} && "
        f"{poll.quote_remote_argv(['sbatch', '--wait', '--parsable', *command])}"
    )
    argv = poll.ssh_script("arc.example", remote)
    assert argv[:2] == ["ssh", "arc.example"]
    assert "sbatch --wait --parsable --partition gpu --gpus a40:1 scripts/arc/check_gpu.sbatch single" in argv[2]
    extract = poll.ssh_script(
        "arc.example", f"tar -C {poll.remote_path_expr('/home/me/.physicell-run-arc-abc123')} -xf -"
    )
    assert extract[2] == "tar -C /home/me/.physicell-run-arc-abc123 -xf -"
    assert "/tmp" not in argv[2]


def test_process_pr_ssh_mode_stages_locally_fetched_commit(monkeypatch):
    posted = {}
    stage = "/home/me/.physicell-run-arc-abc123"
    monkeypatch.setattr(poll, "gh_json", fake_gh(trusted_pr()))
    monkeypatch.setattr(poll, "remove_label", lambda *a, **k: posted.setdefault("unlabeled", True))

    def fake_stage(host, stage_dir, number, sha):
        posted["stage"] = (host, stage_dir, number, sha)
        return stage

    def fake_local_worktree(*_args, **_kwargs):
        raise AssertionError("local checkout")

    def fake_remote_submit(host, destination, command):
        posted["submit"] = (host, destination, command)
        return "88", 0, "88"

    monkeypatch.setattr(poll, "stage_remote_commit", fake_stage)
    monkeypatch.setattr(poll, "add_worktree", fake_local_worktree)
    monkeypatch.setattr(poll, "submit_and_wait_remote", fake_remote_submit)
    monkeypatch.setattr(poll, "remote_tail", lambda host, destination, job, lines: "GPU_CHECK job=88 exit=0")
    monkeypatch.setattr(poll, "remove_remote_stage", lambda host, destination: posted.setdefault("cleaned", destination))
    monkeypatch.setattr(poll, "comment", lambda repo, number, body: posted.setdefault("body", body))
    args = poll.parse_args(["--once", "--allowed-owner", OWNER, "--ssh-host", "arc.example"])
    poll.process_pr(args, OWNER, f"{OWNER}/PhysiCell", {"number": 17})
    assert posted["unlabeled"] is True
    assert posted["stage"] == ("arc.example", "", 17, SHA)
    assert posted["submit"][1] == stage
    assert posted["cleaned"] == stage
    assert "passed" in posted["body"]
    assert "88" in posted["body"]
    assert "GPU_CHECK job=88" in posted["body"]


def test_parse_job_id_accepts_only_parsable_numeric_ids():
    text = (
        "Warning: Permanently added 'arc.example' (ED25519) to the list of known hosts.\n"
        "4242;arc\n"
    )
    assert poll.parse_job_id(text) == "4242"
    assert poll.parse_job_id("sbatch: error: invalid partition gpu2 requested\n") is None
    rejected = "sbatch: error: Batch job submission failed: Requested node configuration is not available\n"
    assert poll.parse_job_id(rejected) is None
    assert poll.parse_job_id("Submitted batch job 12345\n") is None
    assert poll.job_output("", "sbatch: error: invalid partition", job=None) == "sbatch: error: invalid partition"


def test_submit_and_wait_captures_sbatch_error_without_a_job_id(tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    sbatch = bindir / "sbatch"
    sbatch.write_text(
        "#!/bin/sh\n"
        "echo 'sbatch: error: invalid partition specified: gpu,a100' >&2\n"
        "exit 2\n"
    )
    sbatch.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}:{os.environ.get('PATH', '')}")
    worktree = tmp_path / "wt"
    worktree.mkdir()
    job, code, log_path, output = poll.submit_and_wait(worktree, ["scripts/arc/check_gpu.sbatch", "single"])
    assert job is None
    assert code == 2
    assert "invalid partition specified: gpu,a100" in output
    assert log_path.endswith("slurm.out")


def test_process_pr_posts_sbatch_error_when_no_job_id(monkeypatch, tmp_path):
    posted = {}
    worktree = tmp_path / "wt"
    worktree.mkdir()
    monkeypatch.setattr(poll, "gh_json", fake_gh(trusted_pr()))
    monkeypatch.setattr(poll, "remove_label", lambda *a, **k: None)
    monkeypatch.setattr(poll, "add_worktree", lambda *a, **k: worktree)
    monkeypatch.setattr(poll, "remove_worktree", lambda *a, **k: None)
    monkeypatch.setattr(
        poll,
        "submit_and_wait",
        lambda *a, **k: (None, 2, str(worktree / "slurm.out"), "sbatch: error: invalid gpu specification"),
    )
    monkeypatch.setattr(poll, "comment", lambda repo, number, body: posted.setdefault("body", body))
    args = poll.parse_args(["--once", "--allowed-owner", OWNER])
    poll.process_pr(args, OWNER, f"{OWNER}/PhysiCell", {"number": 17})
    assert "failed" in posted["body"]
    assert "job: `unavailable`" in posted["body"]
    assert "exit: `2`" in posted["body"]
    assert "sbatch: error: invalid gpu specification" in posted["body"]
    assert "no log at slurm.out" not in posted["body"]


def test_process_pr_ssh_posts_submit_error_when_no_job_id(monkeypatch):
    posted = {}
    stage = "/home/me/.physicell-run-arc-abc123"
    monkeypatch.setattr(poll, "gh_json", fake_gh(trusted_pr()))
    monkeypatch.setattr(poll, "remove_label", lambda *a, **k: None)
    monkeypatch.setattr(poll, "stage_remote_commit", lambda *a, **k: stage)
    monkeypatch.setattr(poll, "remove_remote_stage", lambda *a, **k: None)
    monkeypatch.setattr(
        poll,
        "submit_and_wait_remote",
        lambda *a, **k: (None, 2, "ssh: connect to host arc.example port 22: Connection refused"),
    )
    monkeypatch.setattr(poll, "remote_tail", lambda *a, **k: "")
    monkeypatch.setattr(poll, "comment", lambda repo, number, body: posted.setdefault("body", body))
    args = poll.parse_args(["--once", "--allowed-owner", OWNER, "--ssh-host", "arc.example"])
    poll.process_pr(args, OWNER, f"{OWNER}/PhysiCell", {"number": 17})
    assert "ssh: connect to host arc.example port 22: Connection refused" in posted["body"]
    assert "no log at slurm.out" not in posted["body"]


def test_script_compiles():
    source = Path(__file__).resolve().parents[3] / "scripts/arc/poll_run_arc.py"
    compile(source.read_text(encoding="utf-8"), str(source), "exec")
