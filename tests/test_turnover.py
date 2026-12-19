"""Checks for storage/turnover and death/lysis-release evidence."""

import pytest

from examples.metabolism.turnover import late_balance, load_evidence, summarize


def test_turnover_evidence_scope_and_blondeel_balance():
    rows = load_evidence()
    assert {row["study"] for row in rows} == {"Lin 2014", "Mao 2018", "Blondeel 2025", "Lee 2018"}
    assert all("HCT116" in row["cell_line_or_model"] for row in rows)
    assert all(row["doi"].startswith("10.") for row in rows)
    lin = [row for row in rows if row["study"] == "Lin 2014" and row["readout"] == "necrosis fraction"]
    assert len(lin) == 1
    assert "1.5 +- 0.1" in lin[0]["value"]
    balance = late_balance()
    assert balance["lactate_gain_days_4_11_mM"] == pytest.approx(15.60)
    assert balance["maximum_glucose_only_lactate_gain_mM"] == pytest.approx(5.85)
    assert balance["excess_lactate_mM"] == pytest.approx(9.75)
    assert balance["minimum_water_loss_fraction"] == pytest.approx(0.204)
    result = summarize()
    assert "no stored-carbon state or lysis release parameter" in result["decision"].lower()
    search = result["literature_search"]
    assert any("glycogen" in query for query in search["queries"])
    assert "no primary untreated hct116" in search["result"].lower()
