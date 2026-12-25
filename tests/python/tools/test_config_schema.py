import json
from dataclasses import fields, is_dataclass
from inspect import signature
from pathlib import Path

import yaml
from jsonschema import Draft7Validator

ROOT = Path(__file__).resolve().parents[3]


def test_phenotype_controls_are_editable_and_have_a_schema():
    from physicell import CellType, Phenotype

    model = json.loads((ROOT / "src/python/physicell/schemas/model-v1.schema.json").read_text())
    groups = model["definitions"]["phenotype"]["properties"]
    controls = {item.name for item in fields(Phenotype) if item.init}
    assert controls == set(signature(CellType.configure).parameters) - {"self"}
    assert controls <= groups.keys()
    for key, group in groups.items():
        assert {"$ref", "properties", "items"} & group.keys(), (
            f"phenotype.{key} accepts arbitrary input. Define its fields and native reader or remove it."
        )


def test_plate_fields_match_generated_names():
    from physicell._plate_fields import CELL_TYPE_FIELD, GROUP_FIELDS, POSITION_FIELD, SCALAR_FIELDS

    schema = json.loads((ROOT / "src/python/physicell/schemas/plates-v1.schema.json").read_text())
    fields = schema["definitions"]["cell"]["properties"]
    assert set(fields) == {CELL_TYPE_FIELD, POSITION_FIELD, *GROUP_FIELDS, *SCALAR_FIELDS}


def test_native_schemas_match_python_records():
    import physicell
    from physicell.config_schema import validate_config

    for path in sorted((ROOT / "src/python/physicell/schemas").glob("*.json")):
        schema = json.loads(path.read_text())
        Draft7Validator.check_schema(schema)
        for name, record in schema.get("definitions", {}).items():
            public = record.get("x-python-type", name)
            cls = getattr(physicell, public, None)
            if "x-python-type" in record:
                assert is_dataclass(cls), f"{path}: missing public input type {public}"
            if is_dataclass(cls) and "properties" in record:
                python_fields = {field.name for field in fields(cls) if field.init}
                assert python_fields == set(record["properties"]), f"{path}: align the YAML and Python fields of {public}"
    for path in sorted((ROOT / "examples").rglob("*.yaml")):
        directive = path.read_text().splitlines()[0]
        if not directive.startswith("# yaml-language-server: $schema="):
            continue
        schema = (path.parent / directive.partition("=")[2]).resolve()
        assert schema.is_file()
        validate_config(yaml.safe_load(path.read_text()), schema.name.split("-v1")[0], source=str(path))

    source = ROOT / "tests/fixtures/growing/model.yaml"
    validate_config(physicell.Model.from_yaml(source).settings, "model", "completeModel", source=source)


def test_schema_reports_misspelled_overrides_and_unresolved_parameter_references():
    import pytest
    from physicell.config_schema import validate_config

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
