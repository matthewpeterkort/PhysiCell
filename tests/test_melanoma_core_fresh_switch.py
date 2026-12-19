"""Endpoint-consistency checks for the repaired adaptation mapping."""

import math

import pytest

import json
from pathlib import Path

from examples.tumor_biology.melanoma_core_fresh_switch import (
    critical_radius,
    decision_text,
    memory_at,
    switched_core,
)


def test_memory_direction_and_repaired_endpoint_mapping():
    assert memory_at(0.0, 0.5, True) == 0.0
    assert memory_at(0.0, 0.5, False) == 1.0
    assert memory_at(100.0, 0.5, True) == 1.0
    assert memory_at(100.0, 0.5, False) == 0.0

    rc_n, rc_h, alpha = 290.0, 258.0, 0.12
    assert critical_radius(rc_n, rc_h, alpha, 0.0, "legacy") == rc_n
    assert critical_radius(rc_n, rc_h, alpha, 0.0, "repaired") == rc_n
    assert critical_radius(rc_n, rc_h, alpha, 1.0, "repaired") == rc_h
    assert not math.isclose(critical_radius(rc_n, rc_h, alpha, 1.0, "legacy"), rc_h)


def test_fresh_switch_predictions_use_repaired_mapping():
    normoxia = (0.29, 0.0, 290.0, 285.0)
    hypoxia = (0.37, 0.94, 258.0, 236.0)
    alpha = 0.12
    legacy = switched_core(normoxia, hypoxia, alpha, 0.5, 289.0, 2, [3, 4],
                           mapping="legacy", rising=True)
    repaired = switched_core(normoxia, hypoxia, alpha, 0.5, 289.0, 2, [3, 4],
                             mapping="repaired", rising=True)
    assert legacy[3]["hypoxic"] < repaired[3]["hypoxic"]
    assert repaired[3]["inhibited"] > legacy[3]["inhibited"]


def test_decision_uses_actual_cell_line_and_preserves_wm983_failure():
    text = decision_text("WM983", "deoxygenation")
    assert "WM983" in text
    assert "WM164" not in text
    assert "no engine mechanism is promoted" in text
    assert "failed predictions are preserved" in text
    assert "not scored" in text
    saved = Path("output/tumor-biology/melanoma-core-fresh-switch-wm983.json")
    if saved.exists():
        result = json.loads(saved.read_text())
        assert result["cell_line"] == "WM983"
        assert result["decision"].startswith("Fresh WM983")
        assert result["candidates"]["repaired_endpoint_mapping"]["aggregate_rmse_um"] == pytest.approx(40.6162, abs=1e-3)
        assert all(result["candidates"]["repaired_endpoint_mapping"]["passes_tolerance"].values()) is False
