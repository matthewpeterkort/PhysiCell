"""Composition edits ordinary generated objects, including unpacked byte strings."""

import inspect
import re
from copy import deepcopy

import physicell
import physicell_api as api
import pytest
from mechanism_cases import ROOT, composed_model, explicit_model, one_voxel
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


LOOKUPS = {
    "require_cell": lambda root, cell, chemistry: (root, root.cellDefinitions),
    "require_substrate": lambda root, cell, chemistry: (root, root.microenvironmentSetup.substrates),
    "require_species": lambda root, cell, chemistry: (cell, chemistry.species),
    "require_reaction": lambda root, cell, chemistry: (cell, chemistry.reactions),
}


@pytest.mark.parametrize("name", LOOKUPS)
def test_lookup_contract(name):
    model = explicit_model()
    root = model.to_object()
    cell = root.cellDefinitions[0]
    owner, records = LOOKUPS[name](root, cell, cell.phenotype.intracellularChemistry)
    lookup = getattr(composition, name)
    before = model.to_bytes()
    assert lookup(owner, records[0].name) is records[0]
    with pytest.raises(ValueError, match="Missing"):
        lookup(owner, "absent")
    assert model.to_bytes() == before
    records.append(deepcopy(records[0]))
    before = model.to_bytes()
    with pytest.raises(ValueError, match="Ambiguous"):
        lookup(owner, records[0].name)
    assert model.to_bytes() == before


def test_composed_equivalence():
    composed, explicit = composed_model(), explicit_model()
    assert composed.settings == explicit.settings
    assert composed.to_yaml() == explicit.to_yaml()
    assert composed.to_bytes() == explicit.to_bytes()
    def decoded(model):
        return Model.from_object(api.Model.InitFromPackedBuf(model.to_bytes())).settings

    assert decoded(composed) == decoded(explicit)


def test_replace_middle_record():
    records = [api.CellDefinition(name=name) for name in ("a", "b", "c")]
    original = records.copy()
    replacement = api.CellDefinition(name="b", id=42)
    composition.replace_named(records, replacement)
    replacement.id = 0
    assert records[0] is original[0] and records[2] is original[2]
    assert records[1].id == 42 and records[1].name == "b"
    with pytest.raises(TypeError):
        composition.replace_named(records, api.Substrate(name="b"))
    with pytest.raises(TypeError):
        composition.add_named(records, api.Substrate(name="other"))


RELEASES = {
    "conversion": dict(conversions=[api.Conversion(product="oxygen")]),
    "oxidation": dict(oxidation=api.Oxidation(product="oxygen")),
    "lactate": dict(glycolysis=api.Glycolysis(lactate="oxygen")),
    "acid": dict(glycolysis=api.Glycolysis(acid="oxygen")),
}


@pytest.mark.parametrize("kind", RELEASES)
def test_duplicate_release(kind):
    model, cell = network()
    metabolism = cell.phenotype.metabolism
    for key, value in RELEASES[kind].items():
        setattr(metabolism, key, deepcopy(value))
    before = model.to_bytes()
    with pytest.raises(ValueError, match="Duplicate release"):
        composition.add_conversion(model, cell, api.Conversion(substrate="glucose", product="oxygen"))
    assert model.to_bytes() == before


def check_operations():
    contracts = {
        **dict.fromkeys(LOOKUPS, test_lookup_contract),
        "add_named": test_named_operations_preserve_order_and_isolation,
        "replace_named": test_replace_middle_record,
        "extend_chemistry": test_independent_fragments_round_trip,
        "add_conversion": test_conversion_requires_uptake_and_unique_product,
    }
    functions = {
        name: function
        for module in (composition, physicell)
        for name, function in inspect.getmembers(module, inspect.isfunction)
        if not name.startswith("_") and function is not deepcopy
    }
    for name in sorted(functions.keys() ^ contracts.keys()):
        function = functions.get(name, check_operations)
        raise pytest.UsageError(
            f"{inspect.getfile(function)}:{inspect.getsourcelines(function)[1]}: PC002 "
            f"composition contract mismatch for {name}. Fix: Pair each public helper with a "
            "behavioral test in tests/python/api/test_composition.py."
        )
    path = ROOT / "src/core/simulation/cell/metabolism/setup/producers.h"
    source = path.read_text()
    match = re.search(r"enum class Release_Kind\s*\{([^}]*)}", source)
    kinds = {item.strip() for item in match[1].split(",") if item.strip()} if match else set()
    kinds.discard("count")  # Compile-time extent, never a configured producer.
    if kinds != RELEASES.keys():
        line = source[:match.start()].count("\n") + 1 if match else 1
        raise pytest.UsageError(
            f"{path}:{line}: PC002 unpaired release kinds {kinds ^ RELEASES.keys()}. "
            "Fix: Update RELEASES in test_composition.py and duplicate checks in add_conversion."
        )


check_operations()

@pytest.mark.parametrize("module", [composition, physicell])
def test_untested_helper_fails_collection(monkeypatch, module):
    monkeypatch.setattr(module, "new_helper", composition.add_named, raising=False)
    with pytest.raises(pytest.UsageError, match=r"composition.py:\d+: PC002 .*new_helper.*Fix:"):
        check_operations()
