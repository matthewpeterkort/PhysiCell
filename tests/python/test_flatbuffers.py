from pathlib import Path

import flatbuffers
import physicell_api as api
import pytest
from physicell import Model
from physicell_api.CountedProtein import AddInitialMolecules, CountedProtein, End, Start
from physicell_api.TranslationActivity import TranslationActivity


def pack(record):
    builder = flatbuffers.Builder(0)
    builder.Finish(record.Pack(builder))
    return builder.Output()


@pytest.mark.parametrize("count", [None, 0, 1_000_000])
def test_counted_protein(count):
    builder = flatbuffers.Builder(0)
    Start(builder)
    if count is not None:
        AddInitialMolecules(builder, count)
    builder.Finish(End(builder))
    record = api.CountedProtein.InitFromPackedBuf(builder.Output())
    assert record.initialMolecules == count
    assert CountedProtein.GetRootAs(pack(record)).InitialMolecules() == count


@pytest.mark.parametrize("rate", [None, 0.0, 0.125])
def test_translation_activity(rate):
    record = api.TranslationActivity(onRatePerMin=rate, offRatePerMin=2.5, initial="on", daughter="inherit")
    table = TranslationActivity.GetRootAs(pack(record))
    assert table.OnRatePerMin() == rate
    assert table.OffRatePerMin() == 2.5
    assert table.Initial() == b"on"
    assert table.Daughter() == b"inherit"
    restored = api.TranslationActivity.InitFromObj(table)
    assert restored.onRatePerMin == rate
    assert restored.offRatePerMin == 2.5
    assert restored.initial == b"on"
    assert restored.daughter == b"inherit"


@pytest.mark.parametrize("path", [
    *sorted(Path("examples").rglob("model.yaml")),
    Path("tests/fixtures/growing/model.yaml"),
    Path("tests/fixtures/fixed-90m.yaml"),
])
def test_model_buffers(path, tmp_path):
    original = Model.from_yaml(path)
    encoded = pack(original.to_object())
    model = Model.from_object(api.Model.InitFromPackedBuf(encoded), input_root=original.input_root)
    assert pack(model.to_object()) == encoded
    exported = tmp_path / "exported.yaml"
    exported.write_text(model.to_yaml())
    assert Model.from_yaml(exported).to_bytes() == original.to_bytes()


def test_shared_input_tables(tmp_path):
    path = tmp_path / "shared.yaml"
    path.write_text("""
initial_conditions: {cell_positions: {enabled: false}}
cell_definitions:
  - phenotype:
      growth:
        crowding: {half_response: 2}
        biomass: {half_response: 3, power: 4}
      metabolism:
        biosynthesis: {stoichiometry: [{substrate: x, coefficient: 5}]}
        carbon_entry:
          reactions:
            - inputs: [{substrate: x, coefficient: 6}]
              outputs: [{substrate: y, coefficient: 7}]
      mechanics: {cell_adhesion_affinities: [{name: target, value: 0}]}
      cell_interactions: {attack_rates: [{name: target, value: 8}]}
""")
    model = api.Model.InitFromPackedBuf(Model.from_yaml(path).to_bytes())
    cell = model.cellDefinitions[0].phenotype
    curves = cell.growth.crowding, cell.growth.biomass
    assert all(isinstance(curve, api.ResponseCurve) for curve in curves)
    assert [(curve.halfResponse, curve.power) for curve in curves] == [(2, None), (3, 4)]
    reaction = cell.metabolism.carbonEntry.reactions[0]
    terms = cell.metabolism.biosynthesis.stoichiometry + reaction.inputs + reaction.outputs
    assert all(isinstance(term, api.SubstrateCoefficient) for term in terms)
    assert [(term.substrate, term.coefficient) for term in terms] == [(b"x", 5), (b"x", 6), (b"y", 7)]
    values = cell.mechanics.cellAdhesionAffinities + cell.cellInteractions.attackRates
    assert all(isinstance(item, api.NamedValue) for item in values)
    assert [(item.name, item.value) for item in values] == [(b"target", 0), (b"target", 8)]
    for parent in (api.Study, api.StudyRecord):
        study = parent.InitFromPackedBuf(pack(parent(initialConditions=model.initialConditions)))
        assert isinstance(study.initialConditions, api.InitialConditions)
        assert study.initialConditions.cellPositions.enabled is False


def test_native_object_preserves_explicit_clears_and_yaml_text(tmp_path):
    path = tmp_path / "partial.yaml"
    path.write_text("""
domain: {use_2D: false, x_min: '0.000'}
custom_metadata: {identifier: '0001'}
cell_definitions:
  - {name: inherited, phenotype: {}}
  - {name: cleared, phenotype: {metabolism: {uptake: []}}}
""")
    model = Model.from_yaml(path)
    assert model.settings["domain"] == {"use_2D": "false", "x_min": "0.000"}
    assert "0.000" in model.to_yaml()
    obj = api.Model.InitFromPackedBuf(pack(model.to_object()))
    assert obj.domain.use2D is False
    assert obj.domain.xMin == 0
    assert obj.domain.xMax is None
    assert obj.cellDefinitions[0].phenotype.metabolism is None
    assert obj.cellDefinitions[1].phenotype.metabolism.uptake == []
    obj.domain.xMin = -2
    restored = Model.from_object(obj)
    assert restored.settings["domain"]["x_min"] == -2
    assert restored.settings["custom_metadata"] == {"identifier": "0001"}


def test_nested_objects_and_named_entries():
    from physicell import messages
    data = {
        "cell_definitions": [{"phenotype": {
            "protein_synthesis": {"proteins": [{"counting": {"initial_molecules": 0},
                "translation_activity": {"initial": "on", "daughter": "inherit"}}]},
            "intracellular_chemistry": {
                "replication": {"forks": {"firing_regulators": [{"source": "pressure"}]}},
                "division_partition": [{"shares": [{"a": 0.25}]}],
            },
        }}],
        "initial_conditions": {"cell_positions": {"cells": [
            {"position_um": [0.0, 1.0, 2.0], "cell_type": "a", "pools_fmol": {"x": 4.0}}
        ]}},
        "well_fluid": {"chemistry": {"inventories": {"x": {"a": 1.0}}}},
    }
    obj = api.Model.InitFromPackedBuf(pack(messages.to_object(data)))
    assert messages.plain(messages.Settings(obj)) == data


def test_study_object():
    from physicell import messages
    data = {"protocol": "baseline", "plates": {"p": {"cells": []}},
            "arms": {"a": {"protocol": {"positions": {"plate": "p"}}}}}
    obj = api.Study.InitFromPackedBuf(pack(messages.to_object(data, "Study")))
    assert messages.plain(messages.Settings(obj)) == data


def test_study_shorthand_preserves_sibling_fields():
    from physicell import messages

    data = {"protocol": {"reference": "baseline", "positions": {"filename": "cells.csv", "seed": 0}}}
    obj = api.Study.InitFromPackedBuf(pack(messages.to_object(data, "Study")))
    assert messages.plain(messages.Settings(obj)) == data
