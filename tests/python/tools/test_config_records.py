import json
import shutil
import subprocess
import sys
from dataclasses import FrozenInstanceError
from inspect import Parameter, signature
from pathlib import Path

import pytest
import yaml
from physicell import CountedProtein, FiniteVoronoi, IntracellularSpecies, Metabolism, SheetAnchorage
from physicell._settings import native_settings

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = Path("scripts/generate_config_records.py")


def test_generated_records_are_current():
    subprocess.run([sys.executable, ROOT / SCRIPT, "--check"], check=True)


@pytest.fixture
def generator(tmp_path):
    (tmp_path / "scripts").mkdir()
    shutil.copy(ROOT / SCRIPT, tmp_path / SCRIPT)
    package = tmp_path / "src/python/physicell"
    shutil.copytree(ROOT / "src/python/physicell", package, ignore=shutil.ignore_patterns("__pycache__"))
    return [sys.executable, tmp_path / SCRIPT], package


def test_schema_change_updates_constructor(generator):
    command, package = generator
    path = package / "schemas/expression-v1.schema.json"
    schema = json.loads(path.read_text())
    record = schema["definitions"]["CountedProtein"]
    record["properties"]["label"] = {"$ref": "model-v1.schema.json#/definitions/stringInput"}
    record["x-python-defaults"] = {"label": None}
    path.write_text(json.dumps(schema))
    assert subprocess.run([*command, "--check"]).returncode == 1
    subprocess.run(command, check=True)
    assert "initial_molecules: int\n    label: str | None = None" in (package / "protein.py").read_text()
    subprocess.run([*command, "--check"], check=True)


def test_check_detects_drift_and_regeneration_preserves_methods(generator):
    command, package = generator
    module = package / "plate.py"
    original = module.read_text()
    stale = original.replace("edge_propulsion_fraction: float = 0", "edge_propulsion_fraction: float = 1")
    module.write_text(stale)
    result = subprocess.run([*command, "--check"], capture_output=True, text=True)
    assert result.returncode == 1
    assert "plate.py" in result.stderr and "generate_config_records.py" in result.stderr
    assert module.read_text() == stale
    subprocess.run(command, check=True)
    assert module.read_text() == original
    subprocess.run([*command, "--check"], check=True)


def test_generated_constructor_and_nested_yaml():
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
