from pathlib import Path

import flatbuffers
import pytest
from physicell import Model
from physicell_api import CountedProtein, CountedProteinT, TranslationActivity, TranslationActivityT
from physicell_api.CountedProtein import AddInitialMolecules, End, Start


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
    record = CountedProteinT.InitFromPackedBuf(builder.Output())
    assert record.initialMolecules == count
    assert CountedProtein.GetRootAs(pack(record)).InitialMolecules() == count


@pytest.mark.parametrize("rate", [None, 0.0, 0.125])
def test_translation_activity(rate):
    record = TranslationActivityT(onRatePerMin=rate, offRatePerMin=2.5, initial="on", daughter="inherit")
    table = TranslationActivity.GetRootAs(pack(record))
    assert table.OnRatePerMin() == rate
    assert table.OffRatePerMin() == 2.5
    assert table.Initial() == b"on"
    assert table.Daughter() == b"inherit"
    restored = TranslationActivityT.InitFromObj(table)
    assert restored.onRatePerMin == rate
    assert restored.offRatePerMin == 2.5
    assert restored.initial == b"on"
    assert restored.daughter == b"inherit"


def test_model_import():
    from physicell import CountedProtein as ModelCountedProtein

    assert Model.__module__.startswith("physicell.")
    assert ModelCountedProtein(initial_molecules=0).initial_molecules == 0


@pytest.mark.parametrize("path", [
    *sorted(Path("examples").rglob("model.yaml")),
    Path("tests/fixtures/growing/model.yaml"),
    Path("tests/fixtures/fixed-90m.yaml"),
])
def test_model_buffers(path):
    from physicell_api import ModelT

    original = Model.from_yaml(path)
    encoded = pack(original.to_object())
    model = Model.from_object(ModelT.InitFromPackedBuf(encoded), input_root=original.input_root)
    assert pack(model.to_object()) == encoded
    assert model.to_yaml()


def test_native_object_preserves_explicit_clears_and_yaml_text(tmp_path):
    from physicell_api import ModelT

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
    obj = ModelT.InitFromPackedBuf(pack(model.to_object()))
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
    from physicell_api import ModelT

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
    obj = ModelT.InitFromPackedBuf(pack(messages.to_object(data)))
    assert messages.from_object(obj) == data


def test_study_object():
    from physicell import messages
    from physicell_api import StudyT

    data = {"protocol": "baseline", "plates": {"p": {"cells": []}},
            "arms": {"a": {"protocol": {"positions": {"plate": "p"}}}}}
    obj = StudyT.InitFromPackedBuf(pack(messages.to_object(data, "Study")))
    assert messages.from_object(obj, "Study") == data
