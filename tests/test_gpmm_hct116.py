"""Diagnostic frozen-prediction check against GPMM Table S3 CO_HCT_116."""

import json
from pathlib import Path

import pytest

from examples.metabolism.gpmm_hct116 import FREEZE, WORKBOOK, compare, read_table_s3


def test_frozen_manifest_predictions_exist_before_target_comparison():
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    assert freeze["source"]["column_cell"] == "P2"
    assert freeze["source"]["column_header_expected"] == "CO_HCT_116"
    pred = freeze["existing_hct116_predictions"]
    assert pred["lactate_release_per_glucose_uptake"]["model"] == pytest.approx(1.6499, abs=1e-4)
    assert pred["lactate_release_per_glucose_uptake"]["simpler_comparator"] == pytest.approx(2.0)
    assert pred["glutamine_uptake_per_glucose_uptake"]["model"] == pytest.approx(0.4867, abs=1e-4)
    assert freeze["tolerance"]["verdict"].startswith("diagnostic-only")


def test_gpmm_table_s3_checks_and_diagnostic_ratios():
    fixture = Path(__file__).parent / "fixtures/metabolism/exchange_cells.json"
    inputs = json.loads(fixture.read_text(encoding="utf-8"))["gpmm_table_s3"]
    if WORKBOOK.is_file():
        sheet = read_table_s3()
        assert {key: sheet[key] for key in inputs} == inputs
    result = compare(inputs, json.loads(FREEZE.read_text(encoding="utf-8")))
    checks = result["checks"]
    assert checks["header_ok"] and checks["labels_ok"] and checks["unit_ok"]
    assert checks["missing"] == [] and checks["censoring_flags"] == []
    assert checks["sign_convention_verified_by_core_exchanges"] is True
    assert checks["sign_ok"]["glycine"] is False
    assert result["ratios"]["lactate_release_per_glucose_uptake"] == pytest.approx(1.28485, abs=1e-4)
    assert result["ratios"]["glutamine_uptake_per_glucose_uptake"] == pytest.approx(0.22808, abs=1e-4)
    assert result["ratios"]["glutamate_release_per_glutamine_uptake"] == pytest.approx(0.05834, abs=1e-4)
    assert result["ratios"]["glycine_net_exchange_per_glutamine_uptake"] == pytest.approx(-0.02729, abs=1e-4)
    assert result["errors"]["lactate_release_per_glucose_uptake"]["absolute_error"] == pytest.approx(0.36505, abs=1e-4)
    assert result["errors"]["glutamine_uptake_per_glucose_uptake"]["inside_model_bounds"] is False
    assert result["errors"]["glutamate_release_per_glutamine_uptake"]["inside_model_bounds"] is False
    assert any("glycine" in item and "sign" in item.lower() for item in result["assumption_failures"])
    assert "diagnostic-only" in result["decision"].lower()
