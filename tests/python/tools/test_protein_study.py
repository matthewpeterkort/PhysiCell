"""The native paired fixture stays configurable through shared YAML profiles."""

from renewal_fixtures import paired_study


def test_paired_compound_inputs_share_the_protein_renewal_profile():
    resolved = {compound: next(paired_study(compound).resolve())
                for compound in ("gemcitabine", "palbociclib")}

    for compound, case in resolved.items():
        settings = case.model.settings
        fields = {row["name"] for row in settings["microenvironment_setup"]["substrates"]}
        phenotype = next(cell for cell in settings["cell_definitions"]
                         if cell["name"] == "epithelial")["phenotype"]
        program = phenotype["protein_synthesis"]
        proteins = {row["name"]: row for row in program["proteins"]}

        assert len(fields) == 8
        assert {"amino_acids", "cdp_precursor", "adenylate_precursor", "drug"} <= fields
        assert program["amino_acid_pool"] == "amino_acids"
        assert program["energy_pool"] == "ATP"
        assert program["spent_energy_pool"] == "ADP"
        assert {"CDK2", "CDC7", "RNR", "bulk_protein"} <= proteins.keys()
        assert all(protein["synthesis_fmol_per_min"] >= 0 for protein in proteins.values())

    gemcitabine = resolved["gemcitabine"].model.settings["cell_definitions"][0]["phenotype"]
    palbociclib = resolved["palbociclib"].model.settings["cell_definitions"][0]["phenotype"]
    assert "RNR_adduct" in {row["name"] for row in gemcitabine["intracellular_chemistry"]["species"]}
    assert "RNR_adduct" not in {row["name"] for row in palbociclib["intracellular_chemistry"]["species"]}
