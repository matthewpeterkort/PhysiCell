import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest


RECOVERY = Path(__file__).resolve().parents[3] / "tools/arc/openclaw/study-tools/resume-goal.py"
KEY = "agent:manager:berg-brown-pilot"


@pytest.fixture
def supervisor(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    module = runpy.run_path(str(RECOVERY))
    recover = module["recover"]
    clock = [1_000]
    archive = ["old"]
    requests = []
    goal = {"id": "paper", "status": "active"}
    manager = {"key": KEY, "sessionId": "session", "hasActiveRun": False, "updatedAt": 0, "goal": goal}

    def call(method, **params):
        if method == "sessions.list":
            return {"sessions": [manager]}
        if method == "chat.history":
            return {"sessionId": "session"}
        assert method == "sessions.goal.update"
        requests.append(params)
        goal["lastStatusNote"] = params["note"]
        return {"status": "active"}

    monkeypatch.setitem(recover.__globals__, "call", call)
    monkeypatch.setitem(recover.__globals__, "time", SimpleNamespace(time=lambda: clock[0]))
    monkeypatch.setitem(recover.__globals__, "subprocess",
                        SimpleNamespace(check_output=lambda *args, **kwargs: archive[0]))
    note = module["CHECKPOINT"]
    note.parent.mkdir()

    def tick():
        recover(KEY, 10_000)
        manager["updatedAt"] = clock[0] * 1000
        clock[0] += 180

    return SimpleNamespace(tick=tick, note=note, archive=archive, requests=requests, goal=goal)


def checkpoint(note, runnable, holds):
    note.write_text(
        "# Paper status\n\n## Current checkpoint\n"
        "Question: Which comparison can change the paper decision?\n"
        "Assignment: Keep the joint calibration.\n"
        f"Recovery: {json.dumps(dict(runnable=runnable, holds=holds))}\n\n"
        "## Previous results\nRecovery: malformed old record\n"
    )


def test_chat_activity_cannot_requeue_unchanged_figure6_evidence(supervisor):
    # The ARC manager was repeatedly prompted at 6/8 after the field and K
    # scans. A newer chat timestamp did not supply another experiment.
    checkpoint(supervisor.note, True, [])
    supervisor.tick()
    supervisor.tick()
    assert len(supervisor.requests) == 1

    supervisor.archive[0] = "paired-twiddle-test"
    supervisor.tick()
    assert len(supervisor.requests) == 2
    assert supervisor.requests[0]["operationId"] != supervisor.requests[1]["operationId"]


def test_legacy_checkpoint_gets_one_reconciliation(supervisor):
    supervisor.note.write_text("## Current checkpoint\nAssignment: Check prior Figure 6 tests.\n")
    supervisor.tick()
    supervisor.archive[0] = "new-screen-receipt"
    supervisor.tick()
    assert len(supervisor.requests) == 1
    assert "Record the Recovery line" in supervisor.requests[0]["note"]


def test_capillary_verifier_and_figure6_exhausted_tests_leave_replanning_open(supervisor):
    Path("research/capillary-review-package-note.md").write_text("Equation (4) requires computation review.")
    Path("research/figure6-level-response.md").write_text("Residuals trade off; no distinct next test.")
    holds = [
        {"comparison": "capillary", "reason": "verification-unsupported",
         "evidence": "research/capillary-review-package-note.md",
         "wake": "research/capillary-computation-review.json", "sha256": None},
        {"comparison": "figure6", "reason": "no-distinct-test",
         "evidence": "research/figure6-level-response.md",
         "wake": "research/figure6-new-evidence.md", "sha256": None},
    ]
    checkpoint(supervisor.note, True, holds[:1])
    supervisor.tick()
    assert len(supervisor.requests) == 1

    checkpoint(supervisor.note, False, holds)
    supervisor.archive[0] = "figure6-axis-closed"
    supervisor.tick()
    assert len(supervisor.requests) == 2
    assert "Investigate verifier gaps" in supervisor.requests[-1]["note"]
    assert supervisor.goal["status"] == "active"


def test_external_source_hold_waits_for_named_evidence(supervisor):
    Path("research/source-attempts.md").write_text("An original methods appendix is unavailable.")
    hold = {"comparison": "capillary", "reason": "source-missing", "evidence": "research/source-attempts.md",
            "wake": "research/capillary-source.md", "sha256": None}
    checkpoint(supervisor.note, False, [hold])
    supervisor.tick()
    assert not supervisor.requests
    supervisor.archive[0] = "unrelated-evidence"
    supervisor.tick()
    assert not supervisor.requests

    Path(hold["wake"]).write_text("Source retrieved.")
    supervisor.tick()
    assert "New evidence: capillary" in supervisor.requests[-1]["note"]
    supervisor.tick()
    assert len(supervisor.requests) == 1


def test_live_figure6_checkpoint_citation_still_dispatches_paper_work(supervisor):
    checkpoint(supervisor.note, False, [{
        "comparison": "figure6-run-duration-distributions",
        "reason": "no-distinct-test",
        "evidence": str(supervisor.note),
        "wake": "research/fig6-mechanism-note.md",
        "sha256": None,
    }])
    supervisor.tick()
    assert len(supervisor.requests) == 1
    assert "one calibrated parameter set" in supervisor.requests[0]["note"]


def test_legacy_exhaustion_cannot_wait_on_an_invented_wake_file(supervisor):
    checkpoint(supervisor.note, False, [{
        "comparison": "figure6", "reason": "no-distinct-test",
        "evidence": "research/obsolete-note.md", "wake": str(supervisor.note), "sha256": None,
    }])
    supervisor.tick()
    assert len(supervisor.requests) == 1
    assert "Reserve Recovery holds for specific external inputs" in supervisor.requests[0]["note"]
    assert "Repair the current Recovery line" not in supervisor.requests[0]["note"]


def test_invalid_recovery_field_requests_one_repair_instead_of_stopping(supervisor):
    checkpoint(supervisor.note, False, [{
        "comparison": "figure6-run-duration-distributions",
        "reason": "source-missing",
        "evidence": str(supervisor.note),
        "wake": str(supervisor.note),
        "sha256": None,
    }])
    supervisor.tick()
    supervisor.tick()
    assert len(supervisor.requests) == 1
    assert "Repair the current Recovery line" in supervisor.requests[0]["note"]


@pytest.mark.parametrize("state", ["paused", "blocked", "completed"])
def test_recovery_preserves_operator_state(supervisor, state):
    supervisor.goal["status"] = state
    supervisor.tick()
    assert not supervisor.requests
