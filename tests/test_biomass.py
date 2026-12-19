"""Checks for HCT116 growth-coupled biomass-demand evidence."""

import pytest

from examples.metabolism.biomass import biomass_demand_fractions, load_evidence, summarize


def test_biomass_demand_fractions_from_gaglio_network():
    demand = biomass_demand_fractions()
    assert demand["biomass_flux"] == pytest.approx(0.00012153)
    assert demand["component_count"] == 15
    fractions = {row["metabolite"]: row["biomass_fraction_of_uptake_point"] for row in demand["fractions"]}
    assert fractions["GLN"] == pytest.approx(0.0230, abs=1e-4)
    assert fractions["ARG"] == pytest.approx(0.3197, abs=1e-3)
    assert fractions["ASN"] == pytest.approx(0.1303, abs=1e-3)
    assert fractions["CYS"] == pytest.approx(0.4263, abs=1e-3)
    assert fractions["ILE"] == pytest.approx(1.0011, abs=1e-3)
    assert fractions["LEU"] == pytest.approx(0.3024, abs=1e-3)
    assert fractions["SER"] == pytest.approx(0.6643, abs=1e-3)


def test_biomass_evidence_scope_and_no_engine_promotion():
    rows = load_evidence()
    assert {row["study"] for row in rows} == {
        "Gaglio 2020", "Moscardo Garcia 2021", "Mao 2018", "Shestov 2014"
    }
    assert all("HCT116" in row["cell_line"] for row in rows)
    assert all(row["doi"].startswith("10.") for row in rows)
    result = summarize()
    assert "no growth-coupled biomass sink" in result["decision"].lower()
    audits = result["method_audits"]
    assert set(audits) == {"Gaglio 2020", "Moscardo Garcia 2021", "Mao 2018", "Shestov 2014"}
    assert "absolute flux units" in audits["Gaglio 2020"]["missing_for_demand"]
    assert "HeLa" in audits["Moscardo Garcia 2021"]["reported"]
    assert "dry mass" in audits["Mao 2018"]["missing_for_demand"]
    search = result["literature_search"]
    assert any("macromolecular composition" in query for query in search["queries"])
    assert "no primary measurement" in search["result"].lower()
