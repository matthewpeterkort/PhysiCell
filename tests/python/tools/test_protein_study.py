from collections import defaultdict

from physicell import Model

from examples.flat_well.protein_study import (
    COMPOUNDS,
    MEDIUM,
    Renewal,
    build_case,
    control_cases,
    export_suite,
    renewal_cases,
    renewal_matrix,
)


def _cell(settings):
    return next(row for row in settings["cell_definitions"] if row["name"] == "epithelial")


def _reaction(settings, name):
    reactions = _cell(settings)["phenotype"]["intracellular_chemistry"]["reactions"]
    return next(row for row in reactions if row["name"] == name)


def test_exports_eight_matched_renewal_pairs_as_standalone_models(tmp_path):
    cases = renewal_cases(("gemcitabine",))
    paired = defaultdict(list)
    for case in cases:
        paired[case.pair].append(case)

    assert len(renewal_matrix()) == 8
    assert len(cases) == len(paired) * 2 == 16
    assert {case.renewal for case in cases} == set(renewal_matrix())
    for pair in paired.values():
        assert {case.arm for case in pair} == {"vehicle", "dose"}
        vehicle, dose = sorted(pair, key=lambda case: case.arm)
        assert vehicle.settings["options"]["random_seed"] == dose.settings["options"]["random_seed"]
        def without_drug(case):
            return [row for row in case.settings["medium_schedule"] if row["substrate"] != "drug"]

        assert without_drug(vehicle) == without_drug(dose)

    exported = export_suite(tmp_path, suite="renewal", compounds=("gemcitabine",))
    assert len(exported) == 16
    assert len(list(tmp_path.glob("*.yaml"))) == 16
    assert (tmp_path / "manifest.json").is_file()
    assert (tmp_path / "cases.csv").is_file()
    for path in tmp_path.glob("*.yaml"):
        Model.from_yaml(path)


def test_protein_tags_turnover_maturation_and_growth_follow_the_input_contract():
    case = build_case("gemcitabine", Renewal(True, True, True), size_basis="solid")
    phenotype = _cell(case.settings)["phenotype"]
    chemistry = phenotype["intracellular_chemistry"]
    species = {row["name"]: row for row in chemistry["species"]}
    program = phenotype["protein_synthesis"]
    proteins = {row["name"]: row for row in program["proteins"]}

    assert program["size_basis"] == phenotype["metabolism"]["atp"]["coupling"]["size_basis"] == "solid"
    assert program["solid_growth"] == {
        "proteins": ["bulk_protein"],
        "solid_um3_per_fmol_residue": 2,
        "nuclear_fraction": 0.25,
    }
    assert proteins["CDC7"]["immature_pool"] == "CDC7_immature"
    assert species["CDC7"]["inventory"] == species["CDC7_immature"]["inventory"] == {"CDC7": 1}
    assert proteins["p53"]["half_life_min"] > 0
    assert proteins["p53"]["turnover_regulators"][0]["source"] == "stalled_forks"
    assert proteins["p53"].get("degradation_reactions", []) == []
    assert proteins["cyclin_E"]["degradation_reactions"] == ["E_CDK_decay"]
    assert _reaction(case.settings, "E_CDK_decay")["products"] == {"CDK2": 1}
    assert "amino_acids" not in _reaction(case.settings, "E_CDK_decay")["reactants"]
    assert "amino_acids" not in _reaction(case.settings, "E_CDK_decay")["products"]
    assert species["cyclin_E_CDK2"]["inventory"] == {"cyclin_E": 1, "CDK2": 1}
    assert species["p27_bound"]["inventory"] == {"p27": 1, "cyclin_E": 1, "CDK2": 1}
    assert {"p21", "BH3", "cyclin_D_CDK46", "EMI1", "cyclin_A"} <= proteins.keys()
    assert not any(r.get("external") and proteins.keys() & r.get("products", {}).keys()
                   for r in chemistry["reactions"])
    assert _reaction(case.settings, "A_CDK_assembly")["reactants"] == {"cyclin_A": 1, "CDK2": 1}
    assert species["APC_EMI1"]["inventory"] == {"APC": 1, "EMI1": 1}
    assert species["BCL2_BH3"]["inventory"] == {"BH3": 1, "BCL2": 1}
    assert proteins["EMI1"]["turnover_regulators"][0]["name"] == "APC_Cdh1"
    assert proteins["p21"]["regulators"][0]["name"] == "p53"
    assert proteins["cyclin_D_CDK46"]["regulators"][0]["name"] == "CCND1_mRNA"
    assert _reaction(case.settings, "CCND1_transcription")["regulators"][0]["name"] == "mitogen"
    assert all(name not in {row["name"] for row in chemistry["reactions"]} for name in (
        "ATP_regeneration", "E_production", "E_turnover", "p27_production", "p27_turnover",
        "p53_synthesis", "p53_turnover",
    ))


def test_resource_switches_keep_supplies_separate_and_medium_finite():
    off = build_case("gemcitabine", Renewal(False, False, False))
    phenotype = _cell(off.settings)["phenotype"]
    program = phenotype["protein_synthesis"]
    rates = {row["name"]: row["synthesis_fmol_per_min"] for row in program["proteins"]}
    assert {rates[name] for name in ("CDK2", "CDC7", "RNR")} == {0}
    membrane = {row["substrate"]: row for row in phenotype["metabolism"]["membrane"]}
    assert membrane["cdp_precursor"]["kin"] == 0
    assert membrane["adenylate_precursor"]["kin"] == 0

    events = off.settings["medium_schedule"]
    for time in {row["time"] for row in events}:
        row = {item["substrate"]: item["concentration"] for item in events if item["time"] == time}
        assert set(row) == {item["name"] for item in off.settings["microenvironment_setup"]["substrates"]}
        assert row["amino_acids"] == MEDIUM["amino_acids"]
        assert row["cdp_precursor"] == MEDIUM["cdp_precursor"]
        assert row["adenylate_precursor"] == MEDIUM["adenylate_precursor"]
        assert row["drug"] == 0


def test_control_pairs_cover_nutrients_capacity_target_demand_and_alternate_compound():
    cases = control_cases()
    assert {case.compound for case in cases} == set(COMPOUNDS)
    pairs = defaultdict(list)
    for case in cases:
        pairs[case.pair].append(case)
    assert len(pairs) == len(COMPOUNDS) * 8
    assert all(len(pair) == 2 and {case.arm for case in pair} == {"control", "changed"}
               for pair in pairs.values())

    renewal = Renewal(True, True, True)
    gemcitabine = build_case("gemcitabine", renewal)
    palbociclib = build_case("palbociclib", renewal)
    gem_names = {row["name"] for row in _cell(gemcitabine.settings)["phenotype"]["intracellular_chemistry"]["species"]}
    palbo_names = {row["name"] for row in _cell(palbociclib.settings)["phenotype"]["intracellular_chemistry"]["species"]}
    assert "RNR_adduct" in gem_names
    assert "RNR_adduct" not in palbo_names
    assert "inhibited_D_CDK" in palbo_names
    for case in cases:
        settings = case.settings
        fields = {row["name"] for row in settings["microenvironment_setup"]["substrates"]}
        assert set(MEDIUM) <= fields


def test_total_size_basis_and_blocked_maturation_are_exportable():
    case = build_case("palbociclib", Renewal(True, True, True), size_basis="total", maturation=False)
    phenotype = _cell(case.settings)["phenotype"]
    program = phenotype["protein_synthesis"]
    coupling = phenotype["metabolism"]["atp"]["coupling"]
    assert program["size_basis"] == coupling["size_basis"] == "total"
    assert "solid_growth" not in program
    cdc7 = next(row for row in program["proteins"] if row["name"] == "CDC7")
    assert "immature_pool" not in cdc7 and "maturation_per_min" not in cdc7
