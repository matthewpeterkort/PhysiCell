"""Evidence checks for HCT116 lactate exchange and utilization."""

import pytest

from examples.metabolism.lactate_evidence import load_evidence, summarize


def test_lactate_evidence_matrix_sources_and_values():
    rows = load_evidence()
    studies = {row["study"] for row in rows}
    assert {"Grassian 2015/2016", "Barnes 2020", "Gaglio 2020", "Tidwell 2022",
            "Blondeel 2025", "Saoub 2026", "Schmid 2016", "Montal 2019", "Don 2018"} <= studies
    assert all(row["doi"].startswith("10.") for row in rows)
    grassian = [row for row in rows if row["study"] == "Grassian 2015/2016"]
    assert len(grassian) == 2
    assert "1.6499" in grassian[0]["value"] and "1.8820" in grassian[1]["value"]
    barnes = [row for row in rows if row["study"] == "Barnes 2020"]
    assert len(barnes) == 2
    assert "996 +/- 58" in barnes[0]["value"]
    assert "13C3 lactate" in barnes[1]["value"]
    assert any("days 4-11" in row["value"] and "15.60" in row["value"] for row in rows)


def test_lactate_evidence_preserves_no_import_promotion_decision():
    result = summarize()
    assert "no absolute lactate import/oxidation flux" in result["decision"].lower()
    assert "no lactate-import" in result["decision"].lower()
    assert "frozen proportional-yield benchmark" in result["decision"].lower()
    assert len(result["required_next_measurements"]) == 3
