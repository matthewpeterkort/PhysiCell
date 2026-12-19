"""Checks for the Gaglio 2020 HCT116 glutamine flux evidence extraction."""

import pytest

from examples.metabolism.glutamine import (
    FLUXES,
    load_evidence,
    load_hao_2016,
    load_hct116_control,
    summarize,
)


def test_extracts_untreated_hct116_flux_ratios():
    result = summarize()
    assert result["fluxes"]["glucose_uptake"] == pytest.approx(0.5239)
    assert result["fluxes"]["glutamine_uptake"] == pytest.approx(0.255)
    assert result["ratios"]["lactate_per_glucose"] == pytest.approx(1.9752, rel=1e-3)
    assert result["ratios"]["glutamine_per_glucose"] == pytest.approx(0.4867, rel=1e-3)
    assert result["ratios"]["glutaminolysis_per_glutamine"] == pytest.approx(0.9769, rel=1e-3)
    assert result["ratios"]["glutamate_export_per_glutamine"] == pytest.approx(0.1639, rel=1e-3)
    assert 0.98 < result["checks"]["glycolytic_carbon_recovery_fraction"] < 1.01


def test_only_untreated_hct116_rows_are_used():
    rows = load_hct116_control(FLUXES)
    assert "GLC.E -> GLC.C" in rows
    assert len(rows) == 54
    assert rows["GLC.E -> GLC.C"]["lower_bound"] == pytest.approx(0.4552)


def test_hao_2016_second_untreated_hct116_condition():
    rows = load_hao_2016()
    assert len(rows) == 2
    vals = {row["genotype"]: row["value"] for row in rows}
    assert vals["PIK3CA_WT"] == pytest.approx(76.8)
    assert vals["PIK3CA_mutant"] == pytest.approx(97.4)
    assert all(row["units"] == "nmol/h/10^6 cells" for row in rows)
    assert summarize()["hao_2016"]["isogenic_ratio_mutant_over_wt"] == pytest.approx(97.4 / 76.8)


def test_glutamine_evidence_matrix_spans_primary_hct116_studies():
    rows = load_evidence()
    assert {row["study"] for row in rows} == {
        "Gaglio 2020", "Hao 2016", "Kandasamy 2021", "Umezaki 2026", "Frezza 2011"
    }
    assert all("HCT116" in row["cell_line"] for row in rows)
    assert all(row["doi"].startswith("10.") for row in rows)
    assert any(row["study"] == "Hao 2016" and row["units"] == "nmol/h/10^6 cells = fmol/cell/h" for row in rows)
    result = summarize()
    assert len(result["evidence"]) == 5
    assert result["literature_pass"]["status"] == "closed"
    assert "unresolved" in result["literature_pass"]["absolute_flux_units"]
