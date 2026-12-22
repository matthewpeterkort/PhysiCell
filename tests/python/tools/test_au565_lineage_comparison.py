import importlib
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parents[3] / "examples" / "flat_well"


@pytest.fixture
def comparison(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    return importlib.import_module("au565_lineage_comparison")


def test_division_counts_both_daughters_and_censoring_keeps_the_last_image(comparison):
    track = [("g1", 0, 1, "advance", True), ("sg2", 1, 2, "advance", False),
             ("g1", 2, 3, "censor", False), ("g1", 2, 3, "death", False)]
    assert comparison.visible(track, 1) == {"sg2": 1}
    assert comparison.visible(track, 2) == {"g1": 2}
    assert comparison.visible(track, 3) == {"g1": 1}
    assert comparison.visible(track, 4) == {}
    assert comparison.event_counts(track, 1, 3) == (0, 1, 1, 0, 1)


def test_phase_exits_separate_founders_and_keep_slow_cells_in_the_denominator(comparison):
    track = [("g1", 0, 10, "advance", True), ("g1", 2, 5, "advance", False),
             ("g1", 4, 35, "advance", False), ("g1", 4, 10, "censor", False),
             ("g1", 24, 25, "advance", False)]
    exits = {(group, h): counts for group, h, *counts in comparison.phase_exits(track, 40)}
    assert exits["initial_g1", 12] == [1, 1, 0]
    assert exits["g1", 6] == [3, 1, 0]
    assert exits["g1", 12] == [3, 1, 1]


def test_sister_comparison_excludes_relatives_and_unmatched_groups(comparison):
    from au565_sisters import contrasts

    pairs = [
        ("plate", "field", 0, 2, "A", (3, 4)),
        ("plate", "field", 1, 2, "A", (4, 3)),
        ("plate", "field", 3, 2, "B", (18, 19)),
        ("plate", "other", 3, 2, "C", (3, 17)),
        ("plate", "field", 7, 2, "D", (3, 17)),
        ("plate", "field", 1, 1, "E", (3, 17)),
    ]
    result = contrasts(pairs, width=6, age=12)["plate"]
    assert result["pairs"] == 6 and result["matched"] == 3
    assert result["sisters"] == 0 and result["unrelated"] == 3


def test_daughter_followup_uses_birth_time_and_distinguishes_death_from_delay(comparison):
    g1 = ("g1", 25, 50, "advance")
    assert comparison.daughter_outcome([g1, ("sg2", 50, 73, "advance")], 48) == "divided"
    assert comparison.daughter_outcome([g1, ("sg2", 50, 74, "advance")], 48) == "sg2"
    assert comparison.daughter_outcome([("g1", 25, 74, "death")], 48) == "g1"
    assert comparison.daughter_outcome([("g1", 25, 60, "death")], 48) == "dead"
    assert comparison.daughter_outcome([("g1", 25, 60, "censor")], 48) == "unknown"


def test_compare_sisters_legacy_call_keeps_explicit_dose_and_output_path(comparison, tmp_path):
    import csv

    intervals = tmp_path / "intervals.csv"
    with intervals.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("dose_nM", "plate", "file", "lineage", "founder", "phase", "duration_hours",
                         "outcome", "phase_entry_hours", "generation", "recorded_daughters", "cell_index",
                         "parent_index"))
        writer.writerows(((0, "P", "F", "L", 1, "G1", 1, "advance", 0, 0, 0, 0, ""),
                          (0, "P", "F", "L", 0, "G1", 5, "advance", 1, 1, 0, 1, 0),
                          (0, "P", "F", "L", 0, "G1", 30, "censor", 1, 1, 0, 2, 0),
                          (10, "P", "F", "L", 1, "G1", 9, "advance", 0, 0, 0, 0, "")))
    native = tmp_path / "native"
    native.mkdir()
    (native / "lineage.csv").write_text("event,time,cell_id,daughter_id\n", encoding="utf-8")
    (native / "cell_fate.csv").write_text("event,time,cell_id,phase_index\n", encoding="utf-8")
    output = tmp_path / "out"
    output.mkdir()

    comparison.compare_sisters(intervals, native, output, dose_nM=0)

    assert (output / "sisters.csv").is_file()
