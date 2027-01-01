import runpy
from pathlib import Path

RECOVERY = Path(__file__).resolve().parents[3] / "tools/arc/openclaw/study-tools/resume-goal.py"


def test_wrapped_checkpoint_preserves_wake_condition(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    recovery = runpy.run_path(str(RECOVERY))
    note = recovery["CHECKPOINT"]
    note.parent.mkdir()
    note.write_text(
        "# Study status\n\n"
        "## Current checkpoint\n\n"
        "Question: What anchors the concentration\n"
        "level for the joint calibration?\n"
        "Evidence: The proxy reproduces steepness\n"
        "but leaves the absolute level unresolved.\n"
        "Assignment: Wait for\n"
        "`research/source.pdf` before reopening the comparison.\n\n"
        "## Earlier results\n\n"
        "Assignment: Launch the original sweep.\n"
    )

    checkpoint = recovery["read_checkpoint"]()
    assert checkpoint is not None
    assignment, modified = checkpoint
    assert assignment == "Wait for `research/source.pdf` before reopening the comparison."
    assert recovery["waiting_for_dependency"](checkpoint, modified * 1000, modified + 60)
    Path("research/source.pdf").touch()
    assert not recovery["waiting_for_dependency"](checkpoint, modified * 1000, modified + 60)


def test_historical_assignment_cannot_complete_an_incomplete_checkpoint(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    recovery = runpy.run_path(str(RECOVERY))
    note = recovery["CHECKPOINT"]
    note.parent.mkdir()
    note.write_text(
        "## Current checkpoint\n\nQuestion: Current question.\nEvidence: Current evidence.\n\n"
        "## Earlier results\n\nAssignment: Wait for an old source.\n"
    )
    assert recovery["read_checkpoint"]() is None


def test_prose_source_wait_keeps_independent_work_eligible(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    recovery = runpy.run_path(str(RECOVERY))
    note = recovery["CHECKPOINT"]
    note.parent.mkdir()
    note.write_text(
        "## Current checkpoint\n\nQuestion: What explains a mismatch?\n"
        "Evidence: The other comparison needs a missing source.\n"
        "Assignment: Wait for a paper from the operator.\n"
    )
    checkpoint = recovery["read_checkpoint"]()
    assert checkpoint is not None
    _, modified = checkpoint
    assert not recovery["waiting_for_dependency"](checkpoint, modified * 1000, modified + 180)
