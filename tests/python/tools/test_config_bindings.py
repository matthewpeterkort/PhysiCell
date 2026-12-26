"""Exercise the schema bridge independently of native model preparation."""

import flatbuffers
import physicell_api as api
import pytest
from physicell import Model, messages
from physicell_api._contract import CHOICES, FIELDS, VECTOR_LENGTHS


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
            width = VECTOR_LENGTHS.get((table, key), 0)
            setattr(obj, attr, [values.get(kind[1:-1])] * width)
        elif kind == "Signal":
            setattr(obj, attr, api.Signal(kind="pressure"))
        elif kind == "Behavior":
            setattr(obj, attr, api.Behavior(kind="cycle_entry"))
        elif kind in values:
            setattr(obj, attr, CHOICES.get((table, key), (values[kind],))[0])
    # YamlValue represents one of three alternatives.
    if table == "YamlValue":
        obj = api.YamlValue(scalar="on")
    messages.validate(obj)
    builder = flatbuffers.Builder(0)
    builder.Finish(obj.Pack(builder), file_identifier=messages.FILE_IDENTIFIER if isinstance(obj, api.Model) else None)
    restored = type(obj).InitFromPackedBuf(bytes(builder.Output()))
    assert dict(messages.Settings(restored)) == dict(messages.Settings(obj))


def test_one_live_graph_for_settings_and_generated_edits():
    uptake = api.MichaelisMenten( max_rate=4, half_saturation=2)
    cell = api.Cell(id=0, metabolism=api.Metabolism(uptake={"glucose": uptake}))
    obj = api.Model(overall=api.Overall(max_time=1), cells={"parent": cell})
    uptake = obj.cells[0].traits.metabolism.uptake[0]
    model = Model.from_object(obj)
    obj.overall.maxTime = 3
    assert model.duration == 3
    model.duration = 4
    assert obj.overall.maxTime == 4
    tuple(next(iter(model.settings["cells"].values()))["metabolism"]["uptake"].values())[0]["max_rate"] = 8
    assert uptake.maxRate == 8
    assert model.to_object() is obj
    unpacked = api.Model.InitFromPackedBuf(model.to_bytes())
    assert unpacked.cells[0].traits.metabolism.uptake[0].maxRate == 8
    assert Model.from_object(unpacked).to_object() is unpacked


def test_plate_vectors_remain_editable():
    model = Model.from_object(api.Model(initial=api.InitialPopulation(
        enabled=True, defaults=api.PlateDefaults(cell_type="on"), cells=[api.PlateCell(position_um=(0, 1, 2))],
    )))
    restored = Model.from_object(api.Model.InitFromPackedBuf(model.to_bytes()))
    rows = restored.settings["initial"]["cells"]
    rows[0]["position_um"][0] = 3
    rows.append({"position_um": [1, 1, 1], "cell_type": "off"})
    positions = api.Model.InitFromPackedBuf(restored.to_bytes()).initial
    assert positions.defaults.cellType == b"on"
    assert positions.cells[0].positionUm[0] == 3
    assert positions.cells[1].cellType == b"off"


def test_bad_input_reports_field_paths():
    reaction = { "rate": {"parameter": "rate", "units": "1/min"}}
    data = {"cells": {"cell": {"intracellular_chemistry": {"reactions": {"activation": reaction}}}}}
    with pytest.raises(ValueError, match=r"reactions\.activation\.rate: Unresolved parameter reference 'rate'"):
        messages.to_object(data)
    reaction["raet"] = reaction.pop("rate")
    with pytest.raises(ValueError, match=r"reactions\.activation: .*raet"):
        messages.to_object(data)
    model = Model.from_object(api.Model(overall=api.Overall(max_time=0)))
    model.to_object().overall.maxTime = "bad"
    with pytest.raises(ValueError, match="overall.max_time"):
        model.validate()
    with pytest.raises(ValueError, match="expected one of"):
        messages.validate(api.ReactionRegulator(source="bad"))
    with pytest.raises(ValueError, match="position_um is required"):
        messages.validate(api.PlateCell())


def test_generated_mapping_entries_cannot_disappear_during_yaml_export():
    obj = api.Model()
    obj.parameters = [
        api.ParameterEntry(key="x", value=api.Parameter(integer=1)),
        api.ParameterEntry(key=b"x", value=api.Parameter(integer=2)),
    ]
    with pytest.raises(ValueError, match="duplicate key"):
        Model.from_object(obj)


def test_generated_metadata_has_one_representation():
    with pytest.raises(ValueError, match="exactly one metadata value"):
        Model.from_object(api.Model(custom_metadata=api.YamlValue(sequence=[], scalar="x")))
