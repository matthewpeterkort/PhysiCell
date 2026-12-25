from dataclasses import fields
from inspect import signature

import flatbuffers
import physicell as pc
import physicell_api as api
import pytest
from physicell import messages
from physicell.plating import CELL_TYPE_FIELD, GROUP_FIELDS, POSITION_FIELD, SCALAR_FIELDS
from physicell_api._contract import FIELDS


def round_trip(obj):
    builder = flatbuffers.Builder(0)
    builder.Finish(obj.Pack(builder))
    return type(obj).InitFromPackedBuf(bytes(builder.Output()))


def test_public_fields_bind_to_generated_tables():
    controls = {item.name for item in fields(pc.Phenotype)}
    assert controls == set(signature(pc.CellType.configure).parameters) - {"self"}
    assert controls <= FIELDS["Phenotype"].keys()
    assert set(FIELDS["PlateCell"]) == {CELL_TYPE_FIELD, POSITION_FIELD, *GROUP_FIELDS, *SCALAR_FIELDS}
    for table in FIELDS:
        native = getattr(api, table + "T")()
        assert set(vars(native)) == {attr for attr, _ in messages.members(table).values()}


def test_one_live_graph_for_typed_settings_and_wire_edits():
    time = pc.TimeSettings(duration=1)
    uptake = pc.MichaelisMenten(substrate="glucose", max_rate=4, half_saturation=2)
    metabolism = pc.Metabolism(uptake=[uptake])
    phenotype = pc.Phenotype(metabolism=metabolism)
    cell = pc.CellType(name="parent", id=0, phenotype=phenotype)
    model = pc.Model(time=time, cell_types=[cell])
    obj = model.to_object()
    assert isinstance(obj, api.ModelT)
    assert obj.overall is time.to_object()
    assert obj.cellDefinitions[0] is cell.to_object()
    assert obj.cellDefinitions[0].phenotype is phenotype.to_object()
    assert phenotype.to_object().metabolism is metabolism.to_object()
    assert metabolism.to_object().uptake[0] is uptake.to_object()

    obj.overall.maxTime = 3
    assert model.duration == time.duration == 3
    time.duration = 4
    assert model.settings["overall"]["max_time"] == 4
    model.settings["cell_definitions"][0]["phenotype"]["metabolism"]["uptake"][0]["max_rate"] = 8
    assert uptake.max_rate == 8
    assert model.to_object() is obj
    unpacked = round_trip(obj)
    restored = pc.Model.from_object(unpacked)
    assert restored.to_object() is unpacked
    assert restored.get_cell_type("parent").phenotype.metabolism.uptake[0].max_rate == 8
    assert restored.duration == 4


def test_nested_domain_wrappers():
    replication = pc.Replication(phase=1, exit_phase=2, nucleotide="A", target_fmol=1, rate_fmol_per_min=2)
    chemistry = pc.IntracellularChemistry(species=[pc.IntracellularSpecies(name="A")], replication=replication)
    assert chemistry.to_object().replication is replication.to_object()
    assert round_trip(chemistry.to_object()).replication.targetFmol == 1
    for record, native in (
        (pc.ReactionRegulator(source="pressure", effect="activate", half=2, units="none", hill=1),
         api.ReactionRegulatorT),
        (pc.CountedProtein(initial_molecules=0), api.CountedProteinT),
        (pc.WellFluid(initial_ml=1, events=()), api.WellFluidT),
        (pc.Domain(use_2d=True), api.DomainT),
        (pc.Cycle(model="live"), api.CycleT),
    ):
        assert isinstance(record.to_object(), native)
        assert vars(record) == {"_object": record.to_object()}
        assert messages.from_object(round_trip(record.to_object()), native.__name__[:-1]) == record._settings()


def test_plate_yaml_and_binary(tmp_path):
    path = tmp_path / "plate.yaml"
    path.write_text("defaults: {cell_type: on}\ncells: [{position_um: [0, 1, 2], volume_um3: 4}]\n")
    plate = pc.CellPlate.from_yaml(path)
    obj = plate.to_object()
    assert isinstance(obj, api.PlateT)
    assert isinstance(obj.cells[0], api.PlateCellT)
    obj.cells[0].volumeUm3 = 5
    path.write_text(plate.to_yaml())
    assert pc.CellPlate.from_yaml(path).to_object().cells[0].volumeUm3 == 5
    assert round_trip(obj).defaults.cellType == b"on"
    model = pc.Model(initial_conditions=pc.InitialConditions(positions=plate))
    restored = pc.Model.from_object(round_trip(model.to_object()))
    row = restored.settings["initial_conditions"]["cell_positions"]["cells"][0]
    row["position_um"][0] = 3
    assert restored.to_object().initialConditions.cellPositions.cells[0].positionUm[0] == 3


def test_bad_input_reports_field_paths():
    reaction = {"name": "activation", "rate": {"parameter": "rate", "units": "1/min"}}
    data = {"cell_definitions": [{"phenotype": {"intracellular_chemistry": {"reactions": [reaction]}}}]}
    with pytest.raises(ValueError, match=r"reactions\[0\]\.rate: Unresolved parameter reference 'rate'"):
        pc.Model(settings=data)
    reaction["raet"] = reaction.pop("rate")
    with pytest.raises(ValueError, match=r"reactions\[0\]: .*raet"):
        pc.Model(settings=data)
    model = pc.Model(time=pc.TimeSettings(duration=0))
    model.to_object().overall.maxTime = "bad"
    with pytest.raises(ValueError, match="overall.max_time"):
        model.validate()
    with pytest.raises(ValueError, match="expected one of"):
        messages.validate(api.ReactionRegulatorT(source="bad"))


def test_authored_vectors_remain_editable():
    cycle = pc.Cycle(model="live", durations=())
    cycle.durations.append(pc.PhaseDuration(index=0, duration=2))
    assert cycle.to_object().phaseDurations[0].value == 2
    plate = pc.CellPlate(cells=({"position_um": (0, 0, 0), "cell_type": "on"},))
    model = pc.Model(initial_conditions=pc.InitialConditions(positions=plate))
    rows = model.settings["initial_conditions"]["cell_positions"]["cells"]
    rows.append({"position_um": [1, 1, 1], "cell_type": "off"})
    assert round_trip(model.to_object()).initialConditions.cellPositions.cells[1].cellType == b"off"
