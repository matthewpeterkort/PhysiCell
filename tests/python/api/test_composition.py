"""Composition edits ordinary generated objects, including unpacked byte strings."""

from copy import deepcopy

import physicell_api as api
import pytest
from mechanism_cases import one_voxel
from physicell import Model, composition


def network():
    model = one_voxel()
    cell = composition.require_cell(model, "HCT116")
    cell.phenotype.intracellularChemistry = api.IntracellularChemistry()
    return model, cell


def test_named_operations_preserve_order_and_isolation():
    model, cell = network()
    cells = model.to_object().cellDefinitions
    child = api.CellDefinition(name="child", parentType=cell.name, phenotype=api.Phenotype())
    composition.add_named(cells, child)
    child.id = 1
    assert composition.require_cell(model, "child").id is None
    composition.replace_named(cells, child)
    assert [item.id for item in cells] == [0, 1]
    with pytest.raises(ValueError, match="duplicate"):
        composition.add_named(cells, child)
    with pytest.raises(ValueError, match="Missing"):
        composition.replace_named(cells, api.CellDefinition(name="absent"))
    cells.append(child)
    with pytest.raises(ValueError, match="Ambiguous"):
        composition.require_cell(model, "child")
    with pytest.raises(ValueError, match="Ambiguous"):
        composition.replace_named(cells, child)


def test_inherited_blocks_require_explicit_copy_or_replacement():
    model, parent = network()
    child = api.CellDefinition(name="child", parentType=parent.name, phenotype=api.Phenotype())
    model.to_object().cellDefinitions.append(child)
    marker = api.IntracellularSpecies(name="marker")
    composition.extend_chemistry(model, parent, species=[marker])
    with pytest.raises(ValueError, match="inherited"):
        composition.extend_chemistry(model, child, species=[marker])
    with pytest.raises(ValueError, match="inherited"):
        composition.add_conversion(model, child, api.Conversion(substrate="glucose", product="oxygen"))
    child.phenotype.intracellularChemistry = deepcopy(parent.phenotype.intracellularChemistry)
    composition.require_species(child, "marker").initialFmol = 3
    assert composition.require_species(parent, "marker").initialFmol is None


def test_independent_fragments_round_trip(tmp_path):
    model, cell = network()
    inventory = [api.NumberEntry(key="carbon", value=1)]
    source = api.IntracellularSpecies(name="A", inventory=inventory, initialFmol=4)
    product = api.IntracellularSpecies(name="B", inventory=inventory)
    reaction = api.IntracellularReaction(
        name="transfer", reactants=[api.NumberEntry(key="A", value=1)],
        products=[api.NumberEntry(key="B", value=1)], law="constant", rate=2,
    )
    composition.extend_chemistry(model, cell, species=[source])
    composition.extend_chemistry(model, cell, species=[product], reactions=[reaction])
    inventory[0].value = 5
    reaction.reactants[0].key = "changed"
    path = tmp_path / "model.yaml"
    path.write_text(model.to_yaml())
    assert Model.from_yaml(path).to_bytes() == model.to_bytes()
    restored = Model.from_object(api.Model.InitFromPackedBuf(model.to_bytes()))
    cell = composition.require_cell(restored, "HCT116")
    assert composition.require_species(cell, "A", inventory={"carbon": 1}, compartment="cell").initialFmol == 4
    assert composition.require_reaction(cell, "transfer").reactants[0].key == b"A"
    assert composition.require_substrate(restored.to_object(), "oxygen").units == b"mM"
    assert composition.require_cell(restored.to_object(), cell.name) is cell
    with pytest.raises(ValueError, match="inventory"):
        composition.require_species(cell, "A", inventory={"carbon": 2})
    with pytest.raises(ValueError, match="compartment"):
        composition.require_species(cell, "A", compartment="nucleus")
    with pytest.raises(ValueError, match="duplicate"):
        composition.extend_chemistry(restored, cell, species=[source])
    with pytest.raises(ValueError, match="duplicate"):
        composition.extend_chemistry(restored, cell, reactions=[api.IntracellularReaction(name="transfer")])


@pytest.mark.parametrize("dependency", [
    dict(reactants=[api.NumberEntry(key="absent", value=1)]),
    dict(driver="absent"),
    dict(regulators=[api.ReactionRegulator(source="substrate", name="absent")]),
])
def test_missing_dependency_leaves_network_unchanged(dependency):
    model, cell = network()
    before = model.to_bytes()
    with pytest.raises(ValueError, match="absent"):
        composition.extend_chemistry(
            model, cell, species=[api.IntracellularSpecies(name="new")],
            reactions=[api.IntracellularReaction(name="transfer", **dependency)],
        )
    assert model.to_bytes() == before


def test_conversion_requires_uptake_and_unique_product():
    model, cell = network()
    metabolism = cell.phenotype.metabolism
    metabolism.uptake.pop()
    with pytest.raises(ValueError, match="oxygen"):
        composition.add_conversion(model, cell, api.Conversion(substrate="oxygen", product="glucose"))
    conversion = api.Conversion(substrate="glucose", product="oxygen", yieldPerUptake=2)
    composition.add_conversion(model, cell, conversion)
    conversion.yieldPerUptake = 7
    assert metabolism.conversions[0].yieldPerUptake == 2
    with pytest.raises(ValueError, match="Duplicate release"):
        composition.add_conversion(model, cell, conversion)


def test_alias_requires_a_declared_membrane():
    model, cell = network()
    alias = api.IntracellularSpecies(name="internal", substrate="glucose")
    with pytest.raises(ValueError, match="Missing substrate 'glucose'"):
        composition.extend_chemistry(model, cell, species=[alias])
    cell.phenotype.metabolism.membrane = [api.MembraneExchange(substrate="glucose", kin=1, kout=1)]
    composition.extend_chemistry(model, cell, species=[alias])
    assert composition.require_species(cell, "internal").substrate == "glucose"


def test_conversion_cannot_claim_an_oxidation_product():
    model, cell = network()
    cell.phenotype.metabolism.oxidation = api.Oxidation(product="oxygen")
    with pytest.raises(ValueError, match="Duplicate release"):
        composition.add_conversion(model, cell, api.Conversion(substrate="glucose", product="oxygen"))
