"""Exercise the schema bridge independently of native model preparation."""

import flatbuffers
import physicell as pc
import pytest
from physicell import messages
from physicell._generated import Model as ModelRecord
from physicell._generated._contract import CHOICES, FIELDS, VECTOR_LENGTHS


@pytest.mark.parametrize("table", FIELDS)
def test_generated_fields_round_trip(table):
    # Exercise every scalar and vector, including optional zeros, false and empty clears.
    values = {"string": "on", "bool": False, "long": -1, "uint": 0, "ulong": 2**63, "double": 1.25}
    cls = ModelRecord if table == "Model" else getattr(pc, table)
    assert not hasattr(pc, cls.__name__)
    obj = cls()
    fields = messages.members(table)
    assert set(vars(obj)) == {attr for attr, _ in fields.values()}
    for key, (attr, kind) in fields.items():
        if kind.startswith("["):
            width = VECTOR_LENGTHS.get((table, key), 0)
            setattr(obj, attr, [values.get(kind[1:-1])] * width)
        elif kind == "Signal":
            setattr(obj, attr, pc.Signal(kind="pressure"))
        elif kind == "Behavior":
            setattr(obj, attr, pc.Behavior(kind="cycle_entry"))
        elif kind in values:
            setattr(obj, attr, CHOICES.get((table, key), (values[kind],))[0])
    # YamlValue represents one of three alternatives.
    if table == "YamlValue":
        obj = pc.YamlValue(scalar="on")
    messages.validate(obj)
    builder = flatbuffers.Builder(0)
    builder.Finish(obj.Pack(builder), file_identifier=messages.FILE_IDENTIFIER if isinstance(obj, ModelRecord) else None)
    restored = type(obj).InitFromPackedBuf(bytes(builder.Output()))
    assert dict(messages.Settings(restored)) == dict(messages.Settings(obj))


def test_one_live_graph_for_settings_and_generated_edits():
    uptake = pc.MichaelisMenten( max_rate=4, half_saturation=2)
    cell = pc.Cell(id=0, metabolism=pc.Metabolism(uptake={"glucose": uptake}))
    model = pc.Model(overall=pc.Overall(max_time=1), cells={"parent": cell})
    obj = model.to_object()
    uptake = obj.cells[0].traits.metabolism.uptake[0]
    obj.overall.maxTime = 3
    assert model.duration == 3
    model.duration = 4
    assert obj.overall.maxTime == 4
    tuple(next(iter(model.settings["cells"].values()))["metabolism"]["uptake"].values())[0]["max_rate"] = 8
    assert uptake.maxRate == 8
    assert model.to_object() is obj
    unpacked = ModelRecord.InitFromPackedBuf(model.to_bytes())
    assert unpacked.cells[0].traits.metabolism.uptake[0].maxRate == 8
    assert pc.Model._from_record(unpacked).to_object() is unpacked


def test_plate_vectors_remain_editable():
    model = pc.Model(initial=pc.InitialPopulation(
        enabled=True, defaults=pc.PlateDefaults(cell_type="on"), cells=[pc.PlateCell(position_um=(0, 1, 2))],
    ))
    restored = pc.Model.from_bytes(model.to_bytes())
    rows = restored.settings["initial"]["cells"]
    rows[0]["position_um"][0] = 3
    rows.append({"position_um": [1, 1, 1], "cell_type": "off"})
    positions = ModelRecord.InitFromPackedBuf(restored.to_bytes()).initial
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
    model = pc.Model(overall=pc.Overall(max_time=0))
    model.to_object().overall.maxTime = "bad"
    with pytest.raises(ValueError, match="overall.max_time"):
        model.validate()
    with pytest.raises(ValueError, match="expected one of"):
        messages.validate(pc.ReactionRegulator(source="bad"))
    with pytest.raises(ValueError, match="position_um is required"):
        messages.validate(pc.PlateCell())


def test_generated_mapping_entries_cannot_disappear_during_yaml_export():
    obj = ModelRecord()
    obj.parameters = [
        pc.ParameterEntry(key="x", value=pc.Parameter(integer=1)),
        pc.ParameterEntry(key=b"x", value=pc.Parameter(integer=2)),
    ]
    with pytest.raises(ValueError, match="duplicate key"):
        pc.Model._from_record(obj)


def test_generated_metadata_has_one_representation():
    with pytest.raises(ValueError, match="exactly one metadata value"):
        pc.Model(custom_metadata=pc.YamlValue(sequence=[], scalar="x")).validate()
