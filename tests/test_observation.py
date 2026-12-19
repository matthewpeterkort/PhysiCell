"""Evidence/audit checks for observation and assay models."""

import pytest

from examples.metabolism.observation import blondeel_amounts, blondeel_vs_schmid, load_evidence, summarize


def test_observation_evidence_scope_and_missing_inputs():
    rows = load_evidence()
    assert {row["study"] for row in rows} == {"Mao 2018", "Rousset 2022", "Blondeel 2025", "Murphy 2023"}
    assert all(row["missing_inputs"] for row in rows)
    assert all(row["doi"].startswith("10.") for row in rows)
    assert any(row["study"] == "Mao 2018" and "6.56 mm" in row["resolved_inputs"] for row in rows)
    assert any(row["study"] == "Blondeel 2025" and "volume" in row["missing_inputs"] for row in rows)
    result = summarize()
    assert result["resolved_count"] == 4
    assert "no new observation model" in result["decision"].lower()
    assert result["mao_serial_sampling_bounds"]["max_zero_fresh_fractional_change"] == pytest.approx(-0.0731, abs=1e-4)
    assert result["blondeel_volume_bound"]["required_water_loss_fraction_days4_11"] == pytest.approx(0.20387, abs=1e-4)
    assert result["blondeel_storage_bound_500um"]["mass_fraction_of_spheroid"] == pytest.approx(2.68, abs=0.02)


def test_blondeel_protocol_working_volume_amounts():
    amounts = blondeel_amounts()
    assert amounts["volume_uL"] == 200.0
    assert amounts["glucose_loss_days_4_11_nmol"] == pytest.approx(585.0)
    assert amounts["lactate_gain_days_4_11_nmol"] == pytest.approx(3120.0)
    assert amounts["maximum_glucose_only_lactate_gain_nmol"] == pytest.approx(1170.0)
    assert amounts["excess_lactate_nmol"] == pytest.approx(1950.0)
    assert amounts["minimum_water_loss_fraction"] == pytest.approx(0.204, abs=1e-3)


def test_blondeel_per_spheroid_rate_vs_schmid_requires_size_normalization():
    check = blondeel_vs_schmid()
    assert check["blondeel_average_lactate_nmol_per_h_per_spheroid"] == pytest.approx(18.5714, abs=1e-3)
    assert check["schmid_reported_lactate_nmol_per_h_per_480um_spheroid"] == pytest.approx(2.21)
    assert check["ratio_blondeel_to_schmid"] == pytest.approx(8.4034, abs=1e-3)
    assert "size/cell normalization" in check["note"]
