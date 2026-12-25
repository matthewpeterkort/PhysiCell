"""Exercise the schema bridge independently of native model preparation."""

import flatbuffers
import physicell_api as api
import pytest
from physicell import Model, messages
from physicell_api._contract import CHOICES, FIELDS


@pytest.mark.parametrize("table", FIELDS)
def test_generated_fields_round_trip(table):
    # Exercise every scalar and vector, including optional zeros, false and empty clears.
    values = {"string": "on", "bool": False, "long": -1, "uint": 0, "ulong": 2**63, "double": 1.25}
    cls = getattr(api, table)
    assert not hasattr(api, cls.__name__)
    obj = cls()
    fields = messages.members(table)
    assert set(vars(obj)) == {attr for attr, _ in fields.values()}
    for key, (attr, kind) in fields.items():
        if kind.startswith("["):
            setattr(obj, attr, [])
        elif kind in values:
            setattr(obj, attr, CHOICES.get((table, key), (values[kind],))[0])
    # YamlValue represents one of three alternatives.
    if table == "YamlValue":
        obj = api.YamlValue(scalar="on")
    messages.validate(obj)
    builder = flatbuffers.Builder(0)
    builder.Finish(obj.Pack(builder))
    restored = type(obj).InitFromPackedBuf(bytes(builder.Output()))
    assert dict(messages.Settings(restored)) == dict(messages.Settings(obj))


def test_one_live_graph_for_settings_and_generated_edits():
    uptake = api.MichaelisMenten(substrate="glucose", maxRate=4, halfSaturation=2)
    phenotype = api.Phenotype(metabolism=api.Metabolism(uptake=[uptake]))
    cell = api.CellDefinition(name="parent", id=0, phenotype=phenotype)
    obj = api.Model(overall=api.Overall(maxTime=1), cellDefinitions=[cell])
    model = Model.from_object(obj)
    obj.overall.maxTime = 3
    assert model.duration == 3
    model.duration = 4
    assert obj.overall.maxTime == 4
    model.settings["cell_definitions"][0]["phenotype"]["metabolism"]["uptake"][0]["max_rate"] = 8
    assert uptake.maxRate == 8
    assert model.to_object() is obj
    unpacked = api.Model.InitFromPackedBuf(model.to_bytes())
    assert unpacked.cellDefinitions[0].phenotype.metabolism.uptake[0].maxRate == 8
    assert Model.from_object(unpacked).to_object() is unpacked


def test_plate_vectors_remain_editable():
    model = Model(settings={"initial_conditions": {"cell_positions": {
        "enabled": True, "defaults": {"cell_type": "on"}, "cells": [{"position_um": (0, 1, 2)}],
    }}})
    restored = Model.from_object(api.Model.InitFromPackedBuf(model.to_bytes()))
    rows = restored.settings["initial_conditions"]["cell_positions"]["cells"]
    rows[0]["position_um"][0] = 3
    rows.append({"position_um": [1, 1, 1], "cell_type": "off"})
    positions = api.Model.InitFromPackedBuf(restored.to_bytes()).initialConditions.cellPositions
    assert positions.defaults.cellType == b"on"
    assert positions.cells[0].positionUm[0] == 3
    assert positions.cells[1].cellType == b"off"


def test_bad_input_reports_field_paths():
    reaction = {"name": "activation", "rate": {"parameter": "rate", "units": "1/min"}}
    data = {"cell_definitions": [{"phenotype": {"intracellular_chemistry": {"reactions": [reaction]}}}]}
    with pytest.raises(ValueError, match=r"reactions\[0\]\.rate: Unresolved parameter reference 'rate'"):
        Model(settings=data)
    reaction["raet"] = reaction.pop("rate")
    with pytest.raises(ValueError, match=r"reactions\[0\]: .*raet"):
        Model(settings=data)
    model = Model(settings={"overall": {"max_time": 0}})
    model.to_object().overall.maxTime = "bad"
    with pytest.raises(ValueError, match="overall.max_time"):
        model.validate()
    with pytest.raises(ValueError, match="expected one of"):
        messages.validate(api.ReactionRegulator(source="bad"))
    with pytest.raises(ValueError, match="position_um is required"):
        messages.validate(api.PlateCell())


def test_generated_mapping_entries_cannot_disappear_during_yaml_export():
    obj = api.Model(userParameters=[
        api.UserParameterEntry(key="x", value=api.UserParameter(value="1")),
        api.UserParameterEntry(key=b"x", value=api.UserParameter(value="2")),
    ])
    with pytest.raises(ValueError, match="duplicate mapping entry"):
        Model.from_object(obj)


def test_generated_metadata_has_one_representation():
    with pytest.raises(ValueError, match="exactly one metadata value"):
        Model.from_object(api.Model(customMetadata=api.YamlValue(sequence=[], scalar="x")))
