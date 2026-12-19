"""Checks for cross-lever carbon/oxygen balance audit."""

import pytest

from examples.metabolism.cross_lever_balance import audit


def test_cross_lever_balance_names_unresolved_sinks_and_no_atp_promotion():
    result = audit()
    barnes = result["conditions"]["Barnes 2020 untreated"]
    assert barnes["glucose_carbon_to_lactate_fraction"] == pytest.approx(0.98379, abs=1e-4)
    assert barnes["o2_gap_fmol_cell_h"] == pytest.approx(179.4, abs=0.5)
    assert barnes["required_glutamine_oxidation_fraction_if_gap_positive"]["from_hao_wt_2mM"] == pytest.approx(0.519, abs=1e-3)
    assert barnes["required_glutamine_oxidation_fraction_if_gap_positive"]["from_hao_mutant_2mM"] == pytest.approx(0.409, abs=1e-3)
    assert barnes["required_glutamine_oxidation_fraction_if_gap_positive"]["from_gaglio_scaled_ratio"] == pytest.approx(0.162, abs=1e-3)
    grassian = result["conditions"]["Grassian 2016 21% O2"]
    assert grassian["o2_gap_fmol_cell_h"] == pytest.approx(-88.8, abs=0.5)
    assert grassian["required_glutamine_oxidation_fraction_if_gap_positive"]["from_hao_wt_2mM"] is None
    assert any("fatty-acid oxidation" in sink for sink in result["unresolved_sinks"])
    assert "no atp/p/o parameter" in result["decision"].lower()
