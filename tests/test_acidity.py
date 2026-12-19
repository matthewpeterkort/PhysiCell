"""Evidence and buffer checks for the acidity/pH lever."""

import pytest

from examples.metabolism.acidity import (
    bicarbonate_capacity,
    buffer_sensitivity_check,
    hepes_capacity,
    load_evidence,
    summarize,
)


def test_acidity_evidence_is_scoped_to_hct116_papers():
    rows = load_evidence()
    assert {row["study"] for row in rows} == {"Swietach 2009", "Hulikova 2011", "Lee 2018", "Barnes 2020"}
    assert all("HCT116" in row["cell_line_or_model"] for row in rows)
    assert all(row["doi"].startswith("10.") for row in rows)
    lee = [row for row in rows if row["study"] == "Lee 2018"]
    assert any(row["readout"] == "CA9 median pHe" and row["value"] == "6.71" for row in lee)
    hulikova = [row for row in rows if row["study"] == "Hulikova 2011"]
    assert any("22 mM HCO3-" in row["assay_conditions"] for row in hulikova)


def test_bicarbonate_buffer_capacity_formula_and_evidence_summary():
    assert bicarbonate_capacity(22.0, 7.4, 6.7) == pytest.approx(10.10, abs=0.02)
    result = summarize()
    assert result["bicarbonate_capacity_check"]["beta_mM_per_pH"] == pytest.approx(10.10, abs=0.02)
    assert "no extracellular ph field" in result["decision"].lower()


def test_hepes_buffer_sensitivity_does_not_explain_observed_gradient():
    assert hepes_capacity(1.0) == pytest.approx(0.5589, abs=1e-3)
    assert hepes_capacity(40.0) == pytest.approx(22.3566, abs=1e-3)
    check = buffer_sensitivity_check()
    assert check["predicted_gradient_ratio_40_over_1_with_bicarbonate"] == pytest.approx(0.3284, abs=1e-3)
    assert check["predicted_gradient_ratio_40_over_1_without_bicarbonate"] == pytest.approx(0.025, abs=1e-3)
    assert check["observed_gradient_ratio_40_over_1"] == pytest.approx(0.774, abs=1e-3)
    assert "no ph field" in check["note"].lower()
