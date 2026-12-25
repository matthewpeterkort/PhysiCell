"""Typed protein synthesis, inherited resources and counted pools."""

from dataclasses import replace

import pytest
from physicell import (
    CountedProtein,
    IntracellularChemistry,
    IntracellularSpecies,
    Model,
    ProteinProduction,
    ProteinSynthesis,
    ReactionRegulator,
)


def protein(name="P", *, synthesis_fmol_per_min=2, **options):
    return ProteinProduction(name=name, synthesis_fmol_per_min=synthesis_fmol_per_min,
                             residues_per_protein=4, energy_per_protein=8, **options)


def program(*proteins, **options):
    return ProteinSynthesis(
        reference_volume_um3=1000, capacity_fmol_residues_per_min=4, amino_acid_pool="amino_acids",
        energy_pool="ATP", spent_energy_pool="ADP", proteins=proteins, **options,
    )


def species(*extra):
    return (
        IntracellularSpecies(name="amino_acids", initial_fmol=4),
        IntracellularSpecies(name="ATP", initial_fmol=6, inventory={"adenosine": 1}),
        IntracellularSpecies(name="ADP", initial_fmol=0, inventory={"adenosine": 1}),
        IntracellularSpecies(name="P", initial_fmol=0, inventory={"P": 1}),
        *extra,
    )


def cell_model(protein_synthesis, *, chemistry=None):
    phenotype = {
        "intracellular_chemistry": (chemistry or IntracellularChemistry(species=species()))._settings(),
        "protein_synthesis": protein_synthesis._settings(),
    }
    return Model(settings={"cell_definitions": [{"name": "parent", "ID": 0, "phenotype": phenotype}]})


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


def test_model_validation_checks_inherited_protein_resources_on_final_child():
    synthesis = program(protein())
    model = cell_model(synthesis)
    model.settings["cell_definitions"].append({
        "name": "child", "ID": 1, "parent_type": "parent",
        "phenotype": {"protein_synthesis": {"proteins": []}},
    })
    profiles = model.inspect_chemistry(capacity=2, precision="fp32")["profiles"]
    assert profiles["parent"]["generated"] == ["synthesize_P"]
    assert profiles["child"]["generated"] == []
    child = model.settings["cell_definitions"][1]
    # Omission inherits the program. The child still resolves its own chemistry.
    del child["phenotype"]["protein_synthesis"]
    child["phenotype"]["intracellular_chemistry"] = IntracellularChemistry(species=species()[1:])._settings()
    with pytest.raises(ValueError, match="unknown pool 'amino_acids'"):
        model.validate()


@pytest.mark.parametrize(("initial", "daughter", "count"), [
    ("on", "inherit", 0), ("off", "stationary", 37), ("stationary", "inherit", 1_000_000),
])
def test_expression_messages_round_trip_model_yaml(tmp_path, initial, daughter, count):
    import yaml
    from google.protobuf.json_format import MessageToDict, ParseDict
    from physicell import TranslationActivity
    from physicell_api import expression_pb2

    activity = TranslationActivity(on_rate_per_min=0.125, off_rate_per_min=2, initial=initial, daughter=daughter)
    synthesis = program(protein(translation_activity=activity, counting=CountedProtein(initial_molecules=count)))
    document = yaml.safe_load(cell_model(synthesis).to_yaml())
    phenotype = document["cell_definitions"][0]["phenotype"]
    target = phenotype["protein_synthesis"]["proteins"][0]
    settings = target["translation_activity"]
    settings["initial"] = "INITIAL_" + settings["initial"].upper()
    settings["daughter"] = "DAUGHTER_" + settings["daughter"].upper()
    message = ParseDict(settings, expression_pb2.TranslationActivity())
    counted = ParseDict(target["counting"], expression_pb2.CountedProtein())
    assert not expression_pb2.CountedProtein().HasField("initial_molecules")
    assert counted.HasField("initial_molecules")
    assert counted.initial_molecules == count

    decoded = MessageToDict(message, preserving_proto_field_name=True)
    decoded["initial"] = decoded["initial"].removeprefix("INITIAL_").lower()
    decoded["daughter"] = decoded["daughter"].removeprefix("DAUGHTER_").lower()
    target["translation_activity"] = decoded
    target["counting"] = MessageToDict(counted, preserving_proto_field_name=True)
    path = tmp_path / "expression.yaml"
    path.write_text(yaml.safe_dump(document))
    restored = Model.from_yaml(path)
    assert restored.get_cell_type("parent").phenotype.protein_synthesis == synthesis
