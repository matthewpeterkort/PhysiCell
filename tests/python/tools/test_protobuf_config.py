from pathlib import Path

import pytest
import yaml
from physicell import Model
from physicell.config_schema import validate_config
from physicell.protobuf_config import from_protobuf, to_protobuf
from physicell_api import (
    chemistry_pb2,
    expression_pb2,
    metabolism_pb2,
    model_pb2,
    plate_pb2,
    regulation_pb2,
    replication_pb2,
    well_pb2,
)

ROOT = Path(__file__).resolve().parents[3]
MODELS = sorted(path for folder in ("examples", "tests/fixtures") for path in (ROOT / folder).rglob("*.yaml"))


@pytest.mark.parametrize("source", MODELS, ids=[str(path.relative_to(ROOT)) for path in MODELS])
def test_corpus_round_trip(source, tmp_path):
    model = Model.from_yaml(source)
    message = model.to_protobuf()
    restored = Model.from_protobuf(model_pb2.Model.FromString(message.SerializeToString()), input_root=source.parent)
    assert [cell.name for cell in message.cell_definitions] == [cell.name for cell in model.cell_types]
    assert message.overall.max_time == model.duration
    assert restored.to_protobuf() == message
    path = tmp_path / "model.yaml"
    path.write_text(restored.to_yaml())
    # Path resolution and scalar spelling follow the existing public YAML writer.
    original = tmp_path / "original.yaml"
    original.write_text(model.to_yaml())
    assert Model.from_yaml(path).to_protobuf() == Model.from_yaml(original).to_protobuf()


@pytest.mark.parametrize(("record", "settings"), [
    (plate_pb2.Plate, {"defaults": {"cell_type": "x"}, "cells": [
        {"position_um": [0, -1, 2], "plate_traction_pN": 0, "pools_fmol": {"ATP": 0.5}}]}),
    (well_pb2.WellFluid, {"events": [{"time": 0, "fresh_mM": {"A": 2.5}, "return_sample": False}],
                          "geometry": {"center_um": [1, 2]}, "chemistry": {"inventories": {"A": {"B": 3}}}}),
    (chemistry_pb2.IntracellularChemistry, {"species": [{"name": "A", "inventory": {}}],
                                            "reactions": [{"law": "mass_action", "reactants": {"A": 1}}],
                                            "division_partition": [{"shares": [{"A": 0.2}]}]}),
    (expression_pb2.ProteinSynthesis, {"proteins": [{"name": "A", "translation_activity": {
        "initial": "off", "daughter": "stationary"}, "counting": {"initial_molecules": 0}}]}),
    (replication_pb2.Replication, {"phase": 0, "forks": {"licensed_origins": 10,
                                                        "firing_regulators": [{"effect": "inhibit"}]}}),
    (regulation_pb2.ReactionRegulator, {"source": "maintenance_shortfall", "effect": "inhibit", "hill": 1}),
    (metabolism_pb2.Metabolism, {"uptake": [], "share_voxel_response": False, "glycolysis": None}),
    (model_pb2.Model, {"custom_metadata": {"counter": 2**64 - 1, "nested": [True, None, {}, [], 2.75]},
                       "save": {"full_data": {"flux_columns": []}}, "options": {"random_seed": "system_clock"}}),
])
def test_wire_round_trip(record, settings):
    message = to_protobuf(settings, record)
    restored = from_protobuf(record.FromString(message.SerializeToString()))
    assert restored == settings
    assert to_protobuf(yaml.safe_load(yaml.safe_dump(restored)), record) == message
    with pytest.raises(ValueError, match="unexpected"):
        to_protobuf({**settings, "unexpected": 1}, record)


def test_omitted_and_empty_metabolism():
    cells = [{"name": "parent", "phenotype": {"metabolism": {"uptake": [{"substrate": "glucose"}]}}}]
    for name, phenotype in (("inherit", {}), ("clear", {"metabolism": {"uptake": []}}),
                            ("missing", {"metabolism": {}})):
        cells.append({"name": name, "parent_type": "parent", "phenotype": phenotype})
    message = to_protobuf({"cell_definitions": cells})
    parent, inherit, clear, missing = (cell.phenotype for cell in message.cell_definitions)
    assert not parent.metabolism.uptake.values[0].HasField("hypoxic_uptake_factor")
    assert not inherit.HasField("metabolism")
    assert clear.metabolism.HasField("uptake") and not clear.metabolism.uptake.values
    assert missing.HasField("metabolism") and not missing.metabolism.HasField("uptake")
    assert from_protobuf(message)["cell_definitions"] == cells


def test_partial_inputs_preserve_references_and_reject_unresolved_native_settings():
    reference = {"parameter": "rate", "units": "1/min"}
    partial = {"cell_definitions": [{"name": "x", "phenotype": {
        "intracellular_chemistry": {"reactions": [{"rate": reference}]}}}]}
    validate_config(partial, "model", "settings")
    restored = Model.from_protobuf(to_protobuf(partial))
    assert restored.settings == partial
    with pytest.raises(ValueError, match="Unresolved parameter reference"):
        validate_config(restored.settings, "model", "modelShape")


@pytest.mark.parametrize("settings", [
    {"domain": {"use2D": False}}, {"domain": {"dx": "nan"}}, {"yaml_fields": {}},
    {"well_fluid": {"events": [{"typo": 1}]}},
    {"cell_definitions": [{"phenotype": {"metabolism": {"uptake": [{"typo": 2}]}}}]},
    {"cell_definitions": [{"phenotype": {"protein_synthesis": {"size_basis": "SOLID"}}}]},
])
def test_invalid_input(settings):
    with pytest.raises(ValueError):
        to_protobuf(settings)


def test_placeholders_in_scalar_collections():
    reference = {"parameter": "weight", "units": "dimensionless"}
    fields = {"reactions": [{"products": {"A": 1, "B": reference}}],
              "division_partition": [{"shares": [{"A": reference}]}]}
    assert from_protobuf(to_protobuf(fields, chemistry_pb2.IntracellularChemistry)) == fields
    columns = {"save": {"full_data": {"flux_columns": ["first", reference]}}}
    assert from_protobuf(to_protobuf(columns)) == columns
