"""Synthetic checks for section/definition observation sensitivity."""

import pytest
from physicell import Snapshot

from examples.tumor_biology import section_observation_sensitivity as sensitivity
from examples.tumor_biology.spheroid_readout import read_snapshot


def build_radii_snapshot(tmp_path, radii, *, day=4):
    sensitivity.build_snapshot(tmp_path, radii, day=day, n_cells=5000, seed=7)
    return Snapshot(tmp_path / "initial.json")


def test_sensitivity_summary_tracks_section_selection_and_residuals(tmp_path):
    radii = {"outer": 200.0, "inhibited": 140.0, "necrotic": 80.0, "hypoxic": 110.0}
    snapshot = build_radii_snapshot(tmp_path, radii)
    projected = read_snapshot(snapshot, radial_bins=40)
    assert projected["outer_radius_um"] > 0
    predicted = dict(radii)
    observed = {name: value + 10.0 for name, value in radii.items()}
    result = sensitivity.summarize_sensitivity(
        snapshot, predicted, observed, condition="synthetic check", day=4)
    assert result["geometry"]["residuals_model_minus_observed_um"] == pytest.approx(
        {name: -10.0 for name in radii})
    by_width = result["by_slice_half_width_um"]
    assert by_width["1.0"]["selected_cell_count"] < by_width["40.0"]["selected_cell_count"]
    assert by_width["10.0"]["selected_cell_count"] <= by_width["20.0"]["selected_cell_count"]
    assert set(result["by_section_center_offset_um_at_half_width_10"]) == {
        "0.0", "10.0", "20.0", "40.0", "80.0"}
    for readout in ("outer", "inhibited", "necrotic"):
        assert result["range_across_section_selection_um"][readout]["range_um"] >= 0.0
        assert isinstance(
            result["section_selection_can_explain_residual_with_5_to_40um_centered_slice"][readout],
            bool)
    oxygen = result["oxygen_normoxia_conversion_sensitivity_um"]
    assert oxygen["0.18"] <= oxygen["0.20"] <= oxygen["0.22"]
    assert result["outer_definition_sensitivity"]["10.0"]["area_equivalent_um"] > 0
    assert result["necrotic_definition_sensitivity"]["10.0"]["area_equivalent_um"] > 0


def test_sensitivity_summary_and_area_equivalence_handle_absent_core(tmp_path):
    radii = {"outer": 120.0, "inhibited": 90.0, "necrotic": 0.0, "hypoxic": 0.0}
    snapshot = build_radii_snapshot(tmp_path, radii, day=2)
    predicted = dict(radii)
    result = sensitivity.summarize_sensitivity(snapshot, predicted, predicted, condition="empty core", day=2)
    assert result["geometry"]["residuals_model_minus_observed_um"] == {
        name: 0.0 for name in radii}
    assert sensitivity.necrotic_area_equivalent(snapshot) == 0.0
    assert result["by_slice_half_width_um"]["10.0"]["necrotic_radius_um"] == pytest.approx(0.0)
