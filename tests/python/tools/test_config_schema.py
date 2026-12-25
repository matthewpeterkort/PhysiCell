import json
from dataclasses import FrozenInstanceError, fields, is_dataclass
from inspect import Parameter, signature
from pathlib import Path

import pytest
import yaml
from jsonschema import Draft7Validator
from physicell import CountedProtein, FiniteVoronoi, IntracellularSpecies, Metabolism, SheetAnchorage
from physicell._settings import native_settings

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


def test_public_constructor_and_nested_yaml():
    from physicell.plate import FiniteVoronoi as PlateRecord

    assert PlateRecord is FiniteVoronoi
    params = signature(FiniteVoronoi).parameters
    assert all(p.kind == Parameter.KEYWORD_ONLY for p in params.values())
    assert params["radius_um"].default is Parameter.empty
    assert params["edge_propulsion_fraction"].default == 0
    assert params["anchorage"].default is None
    settings = yaml.safe_load("""
        radius_um: "5"
        preferred_height_um: 1
        area_modulus_pN_per_um3: 0
        perimeter_modulus_pN_per_um: 0
        preferred_shape_index: 1
        drag_pN_min_per_um: 1
        alignment_per_min: 0
        anchorage: {half_area_um2: 1, area_hill: 1, crowded_drag_ratio: 0, edge_drag_ratio: 0}
    """)
    record = FiniteVoronoi.read(settings)
    assert isinstance(record.anchorage, SheetAnchorage)
    assert record.radius_um == 5.0
    with pytest.raises(FrozenInstanceError):
        record.radius_um = 4
    serialized = yaml.safe_load(yaml.safe_dump(native_settings(record)))
    assert "basal_fibers" not in serialized
    assert serialized["edge_propulsion_fraction"] == 0
    assert FiniteVoronoi.read(serialized) == record
    with pytest.raises(ValueError, match="radius_um"):
        FiniteVoronoi.read(dict(settings, radius_um=True))


def test_constructor_defaults_and_explicit_clear():
    with pytest.raises(TypeError):
        CountedProtein()
    assert CountedProtein._read({"initial_molecules": "0"}) == CountedProtein(initial_molecules=0)
    assert IntracellularSpecies(name="a").inventory is not IntracellularSpecies(name="b").inventory
    assert Metabolism()._settings() == {"uptake": []}
