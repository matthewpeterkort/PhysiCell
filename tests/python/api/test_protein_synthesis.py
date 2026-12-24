"""Typed ATP coupling and protein synthesis configuration checks."""

from dataclasses import replace

import pytest
from physicell import (
    ATPAccounting,
    ATPCoupling,
    Conversion,
    CountedProtein,
    ExpressionCapacity,
    IntracellularChemistry,
    IntracellularReaction,
    IntracellularSpecies,
    Metabolism,
    MichaelisMenten,
    Model,
    ProteinProduction,
    ProteinSynthesis,
    ReactionRegulator,
    SolidGrowth,
    TranslationActivity,
)
from physicell.study_profiles import Evidence, Measurement, Profile, resolve_profiles
from renewal_fixtures import paired_study


def test_switching_compound_preserves_protein_supply_and_changes_the_drug_target():
    programs = []
    for drug in ("gemcitabine", "palbociclib"):
        model = next(paired_study(drug).resolve()).model
        fields = {field["name"] for field in model.settings["microenvironment_setup"]["substrates"]}
        assert len(fields) == 8
        assert {"amino_acids", "cdp_precursor", "adenylate_precursor", "drug"} <= fields
        cell = model.get_cell_type("epithelial").phenotype
        programs.append(cell.protein_synthesis)
        species = {pool.name for pool in cell.intracellular_chemistry.species}
        assert ("RNR_adduct" in species) == (drug == "gemcitabine")

    program, other = programs
    assert program == other
    assert (program.amino_acid_pool, program.energy_pool, program.spent_energy_pool) == ("amino_acids", "ATP", "ADP")
    assert {"CDK2", "CDC7", "RNR", "bulk_protein"} <= {protein.name for protein in program.proteins}
    assert all(protein.synthesis_fmol_per_min >= 0 for protein in program.proteins)


def protein(name="P", **changes):
    values = dict(
        name=name,
        synthesis_fmol_per_min=2.0,
        residues_per_protein=4,
        energy_per_protein=8.0,
    )
    values.update(changes)
    return ProteinProduction(**values)


def program(*proteins, **changes):
    values = dict(
        reference_volume_um3=1000.0,
        capacity_fmol_residues_per_min=4.0,
        amino_acid_pool="amino_acids",
        energy_pool="ATP",
        spent_energy_pool="ADP",
        proteins=proteins,
    )
    values.update(changes)
    return ProteinSynthesis(**values)


def species(*extra):
    return (
        IntracellularSpecies(name="amino_acids", initial_fmol=4),
        IntracellularSpecies(name="ATP", initial_fmol=6, inventory={"adenosine": 1}),
        IntracellularSpecies(name="ADP", initial_fmol=0, inventory={"adenosine": 1}),
        IntracellularSpecies(name="P", initial_fmol=0, inventory={"P": 1}),
        *extra,
    )


def cell_model(protein_synthesis, *, metabolism=None, chemistry=None, extra_phenotype=None):
    phenotype = {
        "intracellular_chemistry": (chemistry or IntracellularChemistry(species=species()))._settings(),
        "protein_synthesis": protein_synthesis._settings(),
    }
    if metabolism is not None:
        phenotype["metabolism"] = metabolism._settings()
    phenotype.update(extra_phenotype or {})
    return Model(settings={
        "microenvironment_setup": {"substrates": [
            {"name": "oxygen"}, {"name": "glucose"}, {"name": "lactate"},
        ]},
        "cell_definitions": [{"name": "parent", "ID": 0, "phenotype": phenotype}],
    })


def test_typed_protein_synthesis_round_trip_and_empty_list_clears(tmp_path):
    synthesis = program(
        protein(half_life_min=60, recycling_fraction=0.75, priority=2,
                regulators=(ReactionRegulator(source="species", name="ATP", effect="activate",
                                              half=1, units="mM", hill=2),)),
        protein("Q", synthesis_fmol_per_min=1),
        capacity_regulators=(ReactionRegulator(source="pressure", effect="inhibit",
                                               half=2, units="none", hill=1),),
    )
    model = cell_model(synthesis, chemistry=IntracellularChemistry(species=species(
        IntracellularSpecies(name="Q", initial_fmol=0, inventory={"Q": 1}),
    )))
    path = tmp_path / "protein.yaml"
    path.write_text(model.to_yaml())
    assert "translation_activity:" not in path.read_text()
    assert "expression_capacities:" not in path.read_text()
    restored = Model.from_yaml(path)
    observed = restored.get_cell_type("parent").phenotype.protein_synthesis
    assert observed == synthesis
    assert observed.proteins[0].priority == 2
    assert observed.proteins[0].regulators[0].name == "ATP"

    restored.get_cell_type("parent").configure(protein_synthesis=replace(synthesis, proteins=()))
    cleared_path = tmp_path / "cleared.yaml"
    cleared_path.write_text(restored.to_yaml())
    cleared = Model.from_yaml(cleared_path).get_cell_type("parent").phenotype.protein_synthesis
    assert cleared is not None
    assert cleared.proteins == ()
    assert "proteins: []" in cleared_path.read_text()


def test_translation_activity_and_expression_capacity_round_trip_from_typed_and_yaml(tmp_path):
    activity = TranslationActivity(on_rate_per_min=0.4, off_rate_per_min=0.2,
                                   initial="stationary", daughter="inherit")
    shared = ExpressionCapacity(name="housekeeping", targets=("P", "Q"), log_sigma=0.3, rho=0.65)
    synthesis = program(protein("P", translation_activity=activity), protein("Q"),
                        expression_capacities=(shared,))
    network = IntracellularChemistry(species=species(IntracellularSpecies(name="Q", inventory={"Q": 1})))
    model = cell_model(synthesis, chemistry=network)
    path = tmp_path / "typed-variation.yaml"
    path.write_text(model.to_yaml())
    loaded = Model.from_yaml(path).get_cell_type("parent").phenotype.protein_synthesis
    assert loaded == synthesis
    assert loaded.proteins[0].translation_activity == activity
    assert loaded.expression_capacities == (shared,)

    settings = cell_model(program(protein(), protein("Q")), chemistry=network).settings
    raw = settings["cell_definitions"][0]["phenotype"]["protein_synthesis"]
    raw["proteins"][0]["translation_activity"] = {
        "on_rate_per_min": "0.4", "off_rate_per_min": "0.2",
        "initial": "off", "daughter": "stationary",
    }
    raw["expression_capacities"] = [
        {"name": "shared", "targets": ["P", "Q"], "log_sigma": "0.3", "rho": "-0.5"}
    ]
    yaml_path = tmp_path / "direct-yaml.yaml"
    yaml_path.write_text(Model(settings=settings).to_yaml())
    parsed = Model.from_yaml(yaml_path).get_cell_type("parent").phenotype.protein_synthesis
    assert parsed.proteins[0].translation_activity == TranslationActivity(
        on_rate_per_min=0.4, off_rate_per_min=0.2, initial="off", daughter="stationary")
    assert parsed.expression_capacities == (
        ExpressionCapacity(name="shared", targets=("P", "Q"), log_sigma=0.3, rho=-0.5),
    )


def test_translation_activity_and_expression_capacity_reject_invalid_inputs():
    for changes in (
        {"on_rate_per_min": 0}, {"off_rate_per_min": float("inf")},
        {"initial": "paused"}, {"daughter": "random"},
    ):
        values = dict(on_rate_per_min=0.4, off_rate_per_min=0.2, initial="on", daughter="inherit")
        values.update(changes)
        with pytest.raises((TypeError, ValueError)):
            TranslationActivity(**values)

    for changes in (
        {"targets": ()}, {"targets": ("P", "P")}, {"log_sigma": -0.1},
        {"rho": -1.01}, {"rho": 1.01},
    ):
        values = dict(name="capacity", targets=("P",), log_sigma=0, rho=0)
        values.update(changes)
        with pytest.raises((TypeError, ValueError)):
            ExpressionCapacity(**values)

    with pytest.raises(ValueError, match="must not overlap"):
        program(protein("P"), protein("Q"), expression_capacities=(
            ExpressionCapacity(name="one", targets=("P",), log_sigma=0, rho=0),
            ExpressionCapacity(name="two", targets=("P", "Q"), log_sigma=0, rho=0),
        ))
    with pytest.raises(ValueError, match="unknown protein targets"):
        program(protein("P"), expression_capacities=(
            ExpressionCapacity(name="missing", targets=("Q",), log_sigma=0, rho=0),
        ))


def test_atp_coupling_round_trip_and_resource_matching(tmp_path):
    coupling = ATPCoupling(
        energy_pool="ATP", spent_energy_pool="ADP", maintenance_fmol_per_min=0.5,
        reference_volume_um3=1000, max_recharges_per_carrier_per_min=2,
    )
    metabolism = Metabolism(
        uptake=[MichaelisMenten(substrate="oxygen", max_rate=1, half_saturation=0.1),
                MichaelisMenten(substrate="glucose", max_rate=1, half_saturation=0.1)],
        conversions=[Conversion(substrate="glucose", product="lactate", yield_per_uptake=1)],
        atp=ATPAccounting(
            oxygen="oxygen", lactate="lactate", p_to_o2=1, leak_weight=0,
            atp_linked_fraction=1, leak_fraction=0, glycolytic_atp_per_lactate=0,
            coupling=coupling,
        ),
    )
    synthesis = program(protein())
    model = cell_model(synthesis, metabolism=metabolism)
    path = tmp_path / "coupled.yaml"
    path.write_text(model.to_yaml())
    loaded = Model.from_yaml(path).get_cell_type("parent").phenotype
    assert loaded.metabolism.atp.coupling == coupling
    assert loaded.protein_synthesis == synthesis

    bad = cell_model(synthesis, metabolism=metabolism)
    phenotype = bad.settings["cell_definitions"][0]["phenotype"]
    phenotype["protein_synthesis"]["energy_pool"] = "ATP2"
    phenotype["intracellular_chemistry"]["species"].append(
        {"name": "ATP2", "initial_fmol": 0, "inventory": {"adenosine": 1}}
    )
    with pytest.raises(ValueError, match="must match pools"):
        bad.validate()


def test_unassigned_protein_loss_and_indirect_production_are_rejected():
    for reaction, error in (
        (IntracellularReaction(name="free_sink", law="first_order", driver="P", rate=0.2,
                               reactants={"P": 1}, external=True), "unspecified net protein loss"),
        (IntracellularReaction(name="extra", rate=1, products={"P_Q": 1}, external=True), "explicit source"),
    ):
        chemistry = IntracellularChemistry(species=species(IntracellularSpecies(name="P_Q", inventory={"P": 1})),
                                          reactions=(reaction,))
        with pytest.raises(ValueError, match=error):
            cell_model(program(protein()), chemistry=chemistry).to_yaml()


def test_selective_turnover_checks_identity_and_partner_balance():
    bound = IntracellularSpecies(name="P_Q", inventory={"P": 1, "Q": 1})
    free_q = IntracellularSpecies(name="Q", initial_fmol=1, inventory={"Q": 1})
    reaction = IntracellularReaction(
        name="degrade_bound_P", law="first_order", driver="P_Q", rate=0.1,
        reactants={"P_Q": 1}, products={"Q": 1},
    )
    network = IntracellularChemistry(species=species(bound, free_q), reactions=(reaction,))
    model = cell_model(program(protein(recycling_fraction=0.75,
                                       degradation_reactions=("degrade_bound_P",))), chemistry=network)
    model.validate()

    imbalanced = IntracellularReaction(
        name="degrade_bound_P", law="first_order", driver="P_Q", rate=0.1,
        reactants={"P_Q": 1}, products={},
    )
    bad_network = IntracellularChemistry(species=species(bound), reactions=(imbalanced,))
    bad = cell_model(program(protein(recycling_fraction=0.75,
                                     degradation_reactions=("degrade_bound_P",))), chemistry=bad_network)
    with pytest.raises(ValueError, match="unbalanced partner tags"):
        bad.validate()


def test_counted_protein_yaml_round_trip_and_bounded_domain(tmp_path):
    counted = protein(
        synthesis_fmol_per_min=1e-8,
        half_life_min=30,
        recycling_fraction=0.5,
        counting=CountedProtein(initial_molecules=37),
    )
    model = cell_model(program(counted))
    path = tmp_path / "counted.yaml"
    path.write_text(model.to_yaml())
    loaded = Model.from_yaml(path)
    observed = loaded.get_cell_type("parent").phenotype.protein_synthesis.proteins[0]
    assert observed == counted
    assert "counting:" in path.read_text()

    with pytest.raises(ValueError, match="between 0 and 1000000"):
        CountedProtein(initial_molecules=1_000_001)
    with pytest.raises(ValueError, match="whole number"):
        CountedProtein(initial_molecules=1.5)


@pytest.mark.parametrize("edit, message", [
    (lambda data: data["intracellular_chemistry"].update(substeps=2), "requires intracellular_chemistry.substeps: 1"),
    (lambda data: data["intracellular_chemistry"].update(division_partition=[
        {"name": "unequal", "pools": ["P"], "fraction": 0.6}
    ]), "uses binomial division"),
    (lambda data: data["intracellular_chemistry"]["species"][3].update(initial_fmol=1e-8),
     "initial pool from counting.initial_molecules"),
    (lambda data: data["intracellular_chemistry"].update(reactions=[
        {"name": "bind", "rate": 1, "reactants": {"P": 1}, "products": {"P": 1}}
    ]), "must remain a free pool"),
])
def test_counted_protein_rejects_incompatible_pool_ownership(edit, message):
    counted = protein(counting=CountedProtein(initial_molecules=37))
    model = cell_model(program(counted))
    edit(model.settings["cell_definitions"][0]["phenotype"])
    with pytest.raises(ValueError, match=message):
        model.validate()


def test_solid_growth_and_maintenance_regulator_require_matching_controls():
    structural = program(
        protein(), size_basis="solid",
        solid_growth=SolidGrowth(proteins=("P",), solid_um3_per_fmol_residue=2, nuclear_fraction=0.25),
    )
    cell_model(structural).validate()
    with pytest.raises(ValueError, match="requires size_basis"):
        cell_model(replace(structural, size_basis="total")).validate()

    shortfall = ReactionRegulator(source="maintenance_shortfall", effect="inhibit",
                                  half=0.5, units="none", hill=1)
    with pytest.raises(ValueError, match="requires coupled maintenance and memory"):
        cell_model(program(protein(), capacity_regulators=(shortfall,))).validate()


def test_profile_inheritance_keeps_targets_and_empty_protein_list_clears():
    evidence = Evidence(status="synthetic", source="test", condition="test", method="test",
                        uncertainty="synthetic", conversion="native units")
    base = {
        "cell_definitions": [{
            "name": "parent", "ID": 0,
            "phenotype": {
                "intracellular_chemistry": {"species": [
                    {"name": "amino_acids", "initial_fmol": 4},
                    {"name": "ATP", "initial_fmol": 6, "inventory": {"adenosine": 1}},
                    {"name": "ADP", "initial_fmol": 0, "inventory": {"adenosine": 1}},
                    {"name": "P", "initial_fmol": 0, "inventory": {"P": 1}},
                ]},
                "protein_synthesis": {
                    "reference_volume_um3": 1000, "capacity_fmol_residues_per_min": 4,
                    "amino_acid_pool": "amino_acids", "energy_pool": "ATP", "spent_energy_pool": "ADP",
                    "proteins": [{"name": "P", "synthesis_fmol_per_min": 2,
                                  "residues_per_protein": 4, "energy_per_protein": 8}],
                },
            },
        }],
    }
    capacity = Measurement(quantity="translation capacity", compartment="cell", units="fmol_residues/min",
                           evidence=evidence, values=(4,))
    base["cell_definitions"][0]["phenotype"]["protein_synthesis"]["capacity_fmol_residues_per_min"] = {
        "parameter": "capacity", "units": "fmol_residues/min",
    }
    cell = Profile(name="cell", revision="1", evidence=evidence, settings=base,
                   parameters={"capacity": capacity})
    compound = Profile(name="compound", revision="1", evidence=evidence, settings={}, parameters={})
    clear = Profile(
        name="condition", revision="1", evidence=evidence,
        settings={"cell_definitions": [{"name": "parent", "phenotype": {
            "protein_synthesis": {"proteins": []},
        }}]}, parameters={},
    )
    resolved, *_ = next(resolve_profiles(cell, compound, clear))
    assert resolved["cell_definitions"][0]["phenotype"]["protein_synthesis"]["proteins"] == []
    assert resolved["cell_definitions"][0]["phenotype"]["protein_synthesis"]["capacity_fmol_residues_per_min"] == 4

    bad_cell = replace(cell, parameters={"capacity": replace(capacity, units="fmol/min")})
    with pytest.raises(ValueError, match="Unit conflict"):
        next(resolve_profiles(bad_cell, compound, clear))

    target = base["cell_definitions"][0]["phenotype"]["protein_synthesis"]["proteins"][0]
    for units in ("fmol_ATP/fmol_protein", "fmol_ATP/protein"):
        target["energy_per_protein"] = {"parameter": "cost", "units": units}
        cost = replace(capacity, quantity="ATP per protein", units=units, values=(8,))
        inputs = replace(cell, parameters={"capacity": capacity, "cost": cost})
        if units == "fmol_ATP/fmol_protein":
            _, coverage = next(resolve_profiles(inputs, compound, compound))
            assert coverage["resolved"]["cost"] == 8
        else:
            with pytest.raises(ValueError, match="Unit conflict"):
                next(resolve_profiles(inputs, compound, compound))


def test_expression_capacity_profile_parameters_are_dimensionless():
    evidence = Evidence(status="synthetic", source="test", condition="test", method="test",
                        uncertainty="synthetic", conversion="native units")
    settings = cell_model(program(protein())).settings
    synthesis = settings["cell_definitions"][0]["phenotype"]["protein_synthesis"]
    synthesis["expression_capacities"] = [{
        "name": "family", "targets": ["P"],
        "log_sigma": {"parameter": "spread", "units": "none"},
        "rho": {"parameter": "inheritance", "units": "none"},
    }]
    parameters = {
        "spread": Measurement(quantity="log capacity spread", compartment="cell", units="none",
                               evidence=evidence, values=(0.25,)),
        "inheritance": Measurement(quantity="capacity inheritance", compartment="cell", units="none",
                                    evidence=evidence, values=(0.75,)),
    }
    cell = Profile(name="cell", revision="1", evidence=evidence, settings=settings, parameters=parameters)
    empty = Profile(name="empty", revision="1", evidence=evidence, settings={}, parameters={})
    resolved, _ = next(resolve_profiles(cell, empty, empty))
    capacity = resolved["cell_definitions"][0]["phenotype"]["protein_synthesis"]["expression_capacities"][0]
    assert capacity["log_sigma"] == 0.25
    assert capacity["rho"] == 0.75

    synthesis["expression_capacities"][0]["log_sigma"]["units"] = "mM"
    invalid_parameters = {**parameters, "spread": replace(parameters["spread"], units="mM")}
    invalid = replace(cell, parameters=invalid_parameters)
    with pytest.raises(ValueError, match="Unit conflict"):
        next(resolve_profiles(invalid, empty, empty))


def test_model_validation_checks_inherited_protein_resources_on_final_child():
    synthesis = program(protein())
    model = cell_model(synthesis)
    model.settings["cell_definitions"].append({
        "name": "child", "ID": 1, "parent_type": "parent",
        "phenotype": {"protein_synthesis": {"proteins": []}},
    })
    model.validate()
    child = model.settings["cell_definitions"][1]
    # Omission inherits the program. The child still resolves its own chemistry.
    del child["phenotype"]["protein_synthesis"]
    child["phenotype"]["intracellular_chemistry"] = IntracellularChemistry(species=species()[1:])._settings()
    with pytest.raises(ValueError, match="unknown pool 'amino_acids'"):
        model.validate()

