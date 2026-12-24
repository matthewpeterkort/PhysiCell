import json
from pathlib import Path

import yaml
from jsonschema import Draft7Validator

ROOT = Path(__file__).resolve().parents[3]


def test_plate_schema_accepts_flat_well_examples_and_rejects_misspelled_cell_field():
    schema = json.loads((ROOT / "python/physicell/schemas/plates-v1.schema.json").read_text())
    Draft7Validator.check_schema(schema)
    validator = Draft7Validator(schema)
    for path in sorted((ROOT / "examples/flat_well").rglob("*.yaml")):
        errors = [f"{list(error.path)}: {error.message}" for error in validator.iter_errors(yaml.safe_load(path.read_text()))]
        assert not errors, (path, errors)

    invalid = {"plates": {"pilot": {"defaults": {"cell_type": "epithelial"},
                                   "cells": [{"positon_um": [0, 0, 0]}]}}}
    assert any("positon_um" in error.message and list(error.path) == ["plates", "pilot", "cells", 0]
               for error in validator.iter_errors(invalid))


def test_editor_schemas_cover_experiment_and_native_yaml():
    from physicell.config_schema import validate_config

    for path in sorted((ROOT / "python/physicell/schemas").glob("*.json")):
        Draft7Validator.check_schema(json.loads(path.read_text()))
    for path in sorted((ROOT / "examples").rglob("*.yaml")):
        directive = path.read_text().splitlines()[0]
        if not directive.startswith("# yaml-language-server: $schema="):
            continue
        schema = (path.parent / directive.partition("=")[2]).resolve()
        assert schema.is_file()
        validate_config(yaml.safe_load(path.read_text()), schema.name.split("-v1")[0], source=str(path))


def test_schema_reports_misspelled_overrides_and_unresolved_parameter_references():
    import pytest
    from physicell.config_schema import validate_config

    arm = {"protocol": {"volumes_mL": [0.1]}}
    with pytest.raises(ValueError, match=r"studies.yaml#dose\.protocol: .*volumes_mL"):
        validate_config(arm, "experiment", "arm", source="studies.yaml#dose")

    model = {
        "cell_definitions": [{"name": "tumor", "phenotype": {"intracellular_chemistry": {
            "reactions": [{"name": "activation", "rate": {"parameter": "rate", "units": "1/min"}}],
        }}}],
    }
    validate_config(model, "model", "settings")
    with pytest.raises(ValueError, match=r"reactions\[0\]\.rate: Unresolved parameter reference 'rate'"):
        validate_config(model, "model", "modelShape")
    reaction = model["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]["reactions"][0]
    reaction["raet"] = reaction.pop("rate")
    with pytest.raises(ValueError, match=r"reactions\[0\]: .*raet"):
        validate_config(model, "model", "modelShape")
