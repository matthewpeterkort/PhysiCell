"""Checks for Murphy snapshot observation-model sensitivity."""

import json
from pathlib import Path

import pytest

from examples.tumor_biology import section_observation_sensitivity as sensitivity


def test_saved_wm983b_day8_prediction_matches_frozen_values():
    path = Path(__file__).parent / "fixtures/metabolism/wm983_predictions.csv"
    result = sensitivity.read_saved_prediction(path=path)
    if sensitivity.PREDICTIONS.is_file():
        assert sensitivity.read_saved_day8_prediction() == result
    assert result["predicted"]["outer"] == pytest.approx(311.0016, abs=1e-3)
    assert result["observed"]["outer"] == pytest.approx(297.6525, abs=1e-3)
    assert result["observed"]["inhibited"] == pytest.approx(204.3632, abs=1e-3)


def test_wm983b_held_out_prediction_preserves_failed_transfer():
    path = Path(__file__).parent / "fixtures/metabolism/wm983_predictions.csv"
    result = sensitivity.read_saved_prediction("held_out", "hypoxia", 6, path=path)
    if sensitivity.PREDICTIONS.is_file():
        assert sensitivity.read_saved_prediction("held_out", "hypoxia", 6) == result
    assert result["predicted"]["outer"] == pytest.approx(182.6550, abs=1e-3)
    assert result["predicted"]["inhibited"] == 0
    assert result["observed"]["inhibited"] > 170


def test_sensitivity_output_quantifies_section_uncertainty_if_present():
    path = Path("output/tumor-biology/observation-section/sensitivity.json")
    if not path.exists():
        pytest.skip("sensitivity output not generated")
    result = json.loads(path.read_text())
    section = result["synthetic_wm983b_day8"]
    assert section["nominal_murphy_10um_slab_minus_projection_um"]["outer"] == pytest.approx(-2.45, abs=0.1)
    assert section["nominal_murphy_10um_slab_minus_projection_um"]["inhibited"] > 170.0
    plausible = section["section_selection_can_explain_residual_with_5_to_40um_centered_slice"]
    assert plausible == {"outer": False, "inhibited": False, "necrotic": False}
    extreme = section["section_selection_can_explain_residual_across_extreme_tests"]
    assert extreme == {"outer": True, "inhibited": False, "necrotic": False}
    held = result["synthetic_wm983b_hypoxia_day6"]
    assert held["geometry"]["residuals_model_minus_observed_um"]["outer"] == pytest.approx(-59.28, abs=0.1)
    assert held["geometry"]["residuals_model_minus_observed_um"]["inhibited"] == pytest.approx(-174.11, abs=0.1)
    assert held["plausible_centered_slice_5_to_40um"]["outer"]["can_explain_residual"] is False
    assert held["plausible_centered_slice_5_to_40um"]["inhibited"]["can_explain_residual"] is False
    assert held["section_selection_can_explain_residual_across_extreme_tests"]["inhibited"] is False
    assert held["section_selection_can_explain_residual_across_extreme_tests"]["outer"] is False
    day8_def = result["synthetic_wm983b_day8"]["necrotic_definition_sensitivity"]["10.0"]
    assert day8_def["area_equivalent_um"] == pytest.approx(136.57, abs=0.05)
    assert day8_def["residual_area_equivalent_um"] == pytest.approx(23.13, abs=0.1)
    held_def = held["necrotic_definition_sensitivity"]["10.0"]
    assert held_def["residual_area_equivalent_um"] == pytest.approx(0.18, abs=0.1)
    outer = section["outer_definition_sensitivity"]["10.0"]
    assert outer["area_equivalent_um"] == pytest.approx(304.94, abs=0.1)
    assert outer["max_extent_baseline_um"] == pytest.approx(310.92, abs=0.1)
    assert outer["residual_area_equivalent_um"] == pytest.approx(7.29, abs=0.1)
    for item in result["existing_engine_snapshot_check"]:
        assert item["outer_difference_um"] == pytest.approx(0.0)
        assert item["z_range_um"] == [0.0, 0.0]
