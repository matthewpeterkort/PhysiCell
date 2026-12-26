from pathlib import Path

import flatbuffers
import physicell_api as api
import pytest
from physicell import Model, messages
from physicell_api.CountedProtein import AddInitialMolecules, CountedProtein, End, Start
from physicell_api.TranslationActivity import TranslationActivity


def pack(record):
    builder = flatbuffers.Builder(0)
    builder.Finish(record.Pack(builder), file_identifier=messages.FILE_IDENTIFIER if isinstance(record, api.Model) else None)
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
    record = api.TranslationActivity(on_rate_per_min=rate, off_rate_per_min=2.5, initial="on", daughter="inherit")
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
initial: {enabled: false}
cells:
  cell:
      growth:
        crowding: {half_response: 2}
        biomass: {half_response: 3, power: 4}
      metabolism:
        biosynthesis: {stoichiometry: {x: 5}}
        carbon_entry:
          reactions:
            - inputs: {x: 6}
              outputs: {y: 7}
      mechanics: {affinities: {target: 0}}
      interactions: {attack: {target: 8}}
""")
    model = api.Model.InitFromPackedBuf(Model.from_yaml(path).to_bytes())
    cell = model.cells[0].traits
    curves = cell.growth.crowding, cell.growth.biomass
    assert all(isinstance(curve, api.ResponseCurve) for curve in curves)
    assert [(curve.halfResponse, curve.power) for curve in curves] == [(2, None), (3, 4)]
    reaction = cell.metabolism.carbonEntry.reactions[0]
    terms = cell.metabolism.biosynthesis.stoichiometry + reaction.inputs + reaction.outputs
    assert all(isinstance(term, api.SubstrateCoefficient) for term in terms)
    assert [(term.substrate, term.coefficient) for term in terms] == [(b"x", 5), (b"x", 6), (b"y", 7)]
    values = cell.mechanics.affinities + cell.interactions.attack
    assert all(isinstance(item, api.NamedValue) for item in values)
    assert [(item.name, item.value) for item in values] == [(b"target", 0), (b"target", 8)]
    for parent in (api.Study, api.StudyRecord):
        study = parent.InitFromPackedBuf(pack(parent(initial=model.initial)))
        assert isinstance(study.initial, api.InitialPopulation)
        assert study.initial.enabled is False


def test_native_object_preserves_explicit_clears_and_yaml_text(tmp_path):
    path = tmp_path / "partial.yaml"
    path.write_text("""
domain: {x: ['0.000', 2], y: [0, 2], spacing: '1.000', thickness: 1}
custom_metadata: {identifier: '0001'}
cells:
  inherited: {}
  cleared: {metabolism: {uptake: []}}
""")
    model = Model.from_yaml(path)
    assert list(model.settings["domain"]["x"]) == [0, 2]
    assert "1.000" in model.to_yaml()
    obj = api.Model.InitFromPackedBuf(pack(model.to_object()))
    assert obj.domain.z is None
    assert list(obj.domain.x) == [0, 2]
    assert obj.cells[0].traits is None
    assert obj.cells[1].traits.metabolism.uptake == []
    obj.domain.x[0] = -2
    restored = Model.from_object(obj)
    assert restored.settings["domain"]["x"][0] == -2
    assert restored.settings["custom_metadata"] == {"identifier": "0001"}


def test_nested_objects_and_named_entries():
    from physicell import messages
    data = {
        "cells": {"cell": {
            "protein_synthesis": {"proteins": {"protein": {"counting": {"initial_molecules": 0},
                "translation_activity": {"initial": "on", "daughter": "inherit"}}}},
            "intracellular_chemistry": {
                "replication": {"forks": {"firing_regulators": [{"source": "pressure"}]}},
                "division_partition": [{"shares": [{"a": 0.25}]}],
            },
        }},
        "initial": {"cells": [
            {"position_um": [0.0, 1.0, 2.0], "cell_type": "a", "pools_fmol": {"x": 4.0}}
        ]},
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
