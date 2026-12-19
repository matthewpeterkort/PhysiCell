"""Evidence checks for the fatty-acid lever."""

from examples.metabolism.fatty_acids import lin_depletion_flux_bound, load_evidence, summarize


def test_fatty_acid_evidence_is_scoped_to_primary_hct116_studies():
    rows = load_evidence()
    studies = {row["study"] for row in rows}
    assert studies == {"Lin 2024", "Itzenhauser 2026", "Giudetti 2026", "Zaytseva 2015"}
    assert all(row["cell_line"] == "HCT116" for row in rows)
    assert all(row["doi"].startswith("10.") for row in rows)
    lin = [row for row in rows if row["study"] == "Lin 2024"]
    depleted = [row for row in lin if row["measurement"] == "medium palmitate fraction depleted"]
    assert len(depleted) == 1
    assert depleted[0]["value"] == ">0.90"
    result = summarize()
    assert result["studies"] == sorted(studies)
    assert "no fatty-acid kinetics" in result["decision"].lower()


def test_lin_methods_audit_and_required_flux_inputs():
    result = summarize()
    audit = result["lin_2024_method_audit"]
    assert "cell count" in audit["missing_for_flux"]
    assert "medium volume" in audit["missing_for_flux"]
    bound = lin_depletion_flux_bound(1e6, 5.0)
    assert bound["depleted_amount_nmol"] == 450.0
    assert bound["fmol_per_cell_h"] == 18.75
    assert "not a reported flux" in bound["note"]
    audits = summarize()["method_audits"]
    assert set(audits) == {"Zaytseva 2015", "Itzenhauser 2026", "Giudetti 2026"}
    assert all("volume" in item["missing_for_flux"].lower() or "depletion" in item["missing_for_flux"].lower() for item in audits.values())
