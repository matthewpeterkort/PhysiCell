"""Frozen HCT116 ratio test against eLife Figure 3—figure supplement 1B."""

import json
from pathlib import Path

import pytest

from examples.metabolism.elife107123_hct116 import FREEZE, WORKBOOK, parse_values, read_sheet_b


def test_elife_freeze_and_independent_hct116_ratio_failures():
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    assert freeze["source"]["sheet"] == "B only"
    assert freeze["source"]["cell_labels"]["row_expected"] == "HCT116"
    assert freeze["existing_hct116_predictions"]["model"] == pytest.approx(1.6499, abs=1e-4)
    assert freeze["existing_hct116_predictions"]["simpler_comparator"] == pytest.approx(2.0)
    # The small input preserves the reported measurements and merged headers.
    fixture = Path(__file__).parent / "fixtures/metabolism/exchange_cells.json"
    inputs = json.loads(fixture.read_text(encoding="utf-8"))["elife_sheet_b"]
    if WORKBOOK.is_file():
        sheet = read_sheet_b()
        assert {key: sheet["cells"][key] for key in inputs["cells"]} == inputs["cells"]
        assert set(inputs["merges"]) <= set(sheet["merges"])
    result = parse_values(inputs, freeze)
    assert result["checks"]["eligible"] is True
    assert result["checks"]["row_label"] == "HCT116"
    plus = result["conditions"]["+serine"]
    minus = result["conditions"]["-serine"]
    assert plus["values"] == pytest.approx([1.175524652, 0.849589874, 0.759738347], abs=1e-8)
    assert minus["values"] == pytest.approx([0.669461862, 0.57669833, 0.658719655], abs=1e-8)
    assert plus["mean"] == pytest.approx(0.928284291, abs=1e-6)
    assert minus["mean"] == pytest.approx(0.634959949, abs=1e-6)
    assert result["comparison"]["+serine"]["passes_frozen_condition"] is False
    assert result["comparison"]["-serine"]["passes_frozen_condition"] is False
    assert result["overall_pass"] is False
    assert result["comparison"]["+serine"]["model_beats_comparator"] is True
    assert result["comparison"]["-serine"]["model_beats_comparator"] is True
