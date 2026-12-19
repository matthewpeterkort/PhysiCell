"""Evidence and stoichiometric-bound checks for respiration/ATP lever."""

import pytest

from examples.metabolism.respiration import (
    O2_FMOL_PER_CELL_H,
    carbon_to_lactate_fraction,
    load_evidence,
    stoichiometric_bound,
    summarize,
)


def test_respiration_evidence_is_scoped_and_contains_o2_reference():
    rows = load_evidence()
    assert {row["study"] for row in rows} == {
        "Mao 2018", "Grassian 2015/2016", "Barnes 2020", "Frezza 2011", "Russell 2017", "Gaglio 2020", "Alderweireldt 2026"
    }
    assert all("HCT116" in row["cell_line_or_model"] for row in rows)
    assert all(row["doi"].startswith("10.") for row in rows)
    assert any(row["study"] == "Barnes 2020" and row["doi"] == "10.1038/s41416-020-0777-y" for row in rows)
    assert any(row["study"] == "Alderweireldt 2026" and "48 spheroids/well" in row["assay_conditions"] for row in rows)
    assert O2_FMOL_PER_CELL_H == pytest.approx(228.6, abs=0.1)


def test_glucose_lactate_oxygen_bound_and_no_atp_promotion():
    assert carbon_to_lactate_fraction(506.0, 995.6) == pytest.approx(0.98379, abs=1e-4)
    barnes = stoichiometric_bound(506.0, 995.6)
    assert barnes["residual_glucose_for_oxidation"] == pytest.approx(8.2, abs=0.1)
    assert barnes["o2_for_residual_glucose_if_fully_oxidized"] == pytest.approx(49.2, abs=0.5)
    assert barnes["o2_gap_fmol_cell_h"] == pytest.approx(179.4, abs=0.5)
    assert barnes["o2_gap_fraction"] == pytest.approx(0.7848, abs=0.002)
    grassian = stoichiometric_bound(302.2, 498.6)
    assert grassian["residual_glucose_for_oxidation"] == pytest.approx(52.9, abs=0.1)
    assert grassian["o2_gap_fmol_cell_h"] < 0
    result = summarize()
    assert "no atp coupling parameter" in result["decision"].lower()
