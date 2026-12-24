"""Safety and command parsing for the local ARC pull-request poller."""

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
    assert poll.default_command(None, None, None) == ["scripts/arc/check_gpu.sbatch"]
    assert poll.default_command("single", "gpu", "a40:1") == [
        "--partition",
        "gpu",
        "--gpus",
        "a40:1",
        "scripts/arc/check_gpu.sbatch",
        "single",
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
        return "4242", 0, str(worktree / "slurm-4242.out")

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
    monkeypatch.setattr(poll, "submit_and_wait", lambda *a, **k: ("7", 1, str(worktree / "missing.out")))
    monkeypatch.setattr(poll, "comment", lambda repo, number, body: posted.setdefault("body", body))
    args = poll.parse_args(["--once", "--allowed-owner", OWNER])
    poll.process_pr(args, OWNER, f"{OWNER}/PhysiCell", {"number": 17})
    assert posted["unlabeled"] is True
    assert "failed" in posted["body"]
    assert "scripts/arc/check_gpu.sbatch" in posted["body"]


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
        return "9", 0, str(worktree / "missing.out")

    monkeypatch.setattr(poll, "submit_and_wait", fake_submit)
    monkeypatch.setattr(poll, "comment", lambda repo, number, body: posted.setdefault("body", body))
    args = poll.parse_args(["--once", "--allowed-owner", OWNER])
    poll.process_pr(args, OWNER, f"{OWNER}/PhysiCell", {"number": 17})
    assert posted["command"] == ["scripts/arc/run.sbatch", "examples/glioblastoma/model.yaml"]
    assert "scripts/arc/run.sbatch" in posted["body"]


def test_parse_args_reads_ssh_flags_and_env(monkeypatch):
    monkeypatch.setenv("RUN_ARC_SSH_HOST", "arc.example")
    monkeypatch.setenv("RUN_ARC_REMOTE_REPO", "~/PhysiCell")
    args = poll.parse_args(["--once"])
    assert args.ssh_host == "arc.example"
    assert args.remote_repo == "~/PhysiCell"
    assert args.remote_worktree_root == "~/PhysiCell-run-arc"
    args = poll.parse_args(
        [
            "--ssh-host",
            "user@arc",
            "--remote-repo",
            "/home/me/PhysiCell",
            "--remote-worktree-root",
            "/home/me/arc-wt",
        ]
    )
    assert args.ssh_host == "user@arc"
    assert args.remote_worktree_root == "/home/me/arc-wt"


def test_require_tools_ssh_mode_skips_local_sbatch(monkeypatch):
    monkeypatch.setattr(poll.shutil, "which", lambda name: "/usr/bin/" + name if name in {"gh", "ssh"} else None)
    poll.require_tools("arc.example")
    try:
        poll.require_tools(None)
    except SystemExit as error:
        assert "sbatch" in str(error)
        assert "git" in str(error)
    else:
        raise AssertionError("local mode accepted a missing sbatch")


def test_ssh_mode_quotes_remote_sbatch_and_uses_shared_worktree():
    assert poll.remote_path_expr("~/PhysiCell") == '"$HOME"/PhysiCell'
    assert poll.default_worktree_root("~/PhysiCell") == "~/PhysiCell-run-arc"
    command = poll.parse_override("--partition=gpu --gpus=a40:1 check_gpu.sbatch single")
    remote = (
        f"cd {poll.remote_path_expr('/home/me/PhysiCell-run-arc/pr-17')} && "
        f"{poll.quote_remote_argv(['sbatch', '--wait', '--parsable', *command])}"
    )
    argv = poll.ssh_script("arc.example", remote)
    assert argv[:2] == ["ssh", "arc.example"]
    assert "sbatch --wait --parsable --partition gpu --gpus a40:1 scripts/arc/check_gpu.sbatch single" in argv[2]
    assert "/tmp" not in argv[2]
    fetch = poll.remote_git("~/PhysiCell", ["fetch", "--no-tags", "origin", "pull/17/head"])
    assert fetch == 'git -C "$HOME"/PhysiCell fetch --no-tags origin pull/17/head'


def test_process_pr_ssh_mode_uses_remote_helpers(monkeypatch):
    posted = {}
    worktree = "/home/me/PhysiCell-run-arc/pr-17-aaaaaaaaaaaa-abcd"
    monkeypatch.setattr(poll, "gh_json", fake_gh(trusted_pr()))
    monkeypatch.setattr(poll, "remove_label", lambda *a, **k: posted.setdefault("unlabeled", True))
    def fake_remote_worktree(host, repo, root, number, sha):
        posted["remote"] = (host, repo, root, number, sha)
        return worktree

    def fake_local_worktree(*_args, **_kwargs):
        raise AssertionError("local checkout")

    def fake_remote_submit(host, destination, command):
        posted["submit"] = (host, destination, command)
        return "88", 0

    monkeypatch.setattr(poll, "add_remote_worktree", fake_remote_worktree)
    monkeypatch.setattr(poll, "add_worktree", fake_local_worktree)
    monkeypatch.setattr(poll, "submit_and_wait_remote", fake_remote_submit)
    monkeypatch.setattr(poll, "remote_tail", lambda host, destination, job, lines: "GPU_CHECK job=88 exit=0")
    monkeypatch.setattr(
        poll, "remove_remote_worktree", lambda host, repo, destination: posted.setdefault("cleaned", destination)
    )
    monkeypatch.setattr(poll, "comment", lambda repo, number, body: posted.setdefault("body", body))
    args = poll.parse_args(
        ["--once", "--allowed-owner", OWNER, "--ssh-host", "arc.example", "--remote-repo", "~/PhysiCell"]
    )
    poll.process_pr(args, OWNER, f"{OWNER}/PhysiCell", {"number": 17})
    assert posted["unlabeled"] is True
    assert posted["remote"][0] == "arc.example"
    assert posted["submit"][1] == worktree
    assert posted["cleaned"] == worktree
    assert "passed" in posted["body"]
    assert "88" in posted["body"]
    assert "GPU_CHECK job=88" in posted["body"]


def test_script_compiles():
    source = Path(__file__).resolve().parents[3] / "scripts/arc/poll_run_arc.py"
    compile(source.read_text(encoding="utf-8"), str(source), "exec")
