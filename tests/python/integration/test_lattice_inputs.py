"""Exercise lattice preparation through YAML and Python FlatBuffers."""

from pathlib import Path
from runpy import run_path

import pytest
from physicell import Model

EXAMPLES = Path(__file__).resolve().parents[3] / "examples"
EXTENDED = EXAMPLES / "tumor_immune_extended"


@pytest.fixture
def extended_python_model():
    return run_path(str(EXTENDED / "model.py"))["build_model"]()


def test_extended_model_equivalence(extended_python_model):
    yaml_model = Model.from_yaml(EXTENDED / "model.yaml")
    extended_python_model.validate()
    yaml_model.validate()
    assert extended_python_model.to_bytes() == yaml_model.to_bytes()


@pytest.mark.native
def test_extended_tissue(validate_input, extended_python_model):
    validate_input(EXTENDED / "model.yaml")
    validate_input(extended_python_model)


@pytest.mark.native
@pytest.mark.parametrize(
    "changes, error",
    [
        ({}, None),
        ({"spacing_um": [1, 0, 1]}, "positive spacing_um"),
        ({"counts": [2, 1]}, "three components"),
        ({"counts": [3, -1, 1]}, "positive and fit"),
        ({"shuffle": True}, "requires a seed"),
        ({"groups": [{"count": 2, "cell_type": "cancer cell"}]}, "exactly one of cell_type"),
        (
            {"custom_data": [{"name": "oncoprotein", "gaussian": {"mean": 0, "sigma": -1}}], "seed": 1},
            "positive sigma",
        ),
        (
            {"custom_data": [{"name": "oncoprotein", "uniform_integer": {"min": 3, "max": 1}}], "seed": 1},
            "requires min <= max",
        ),
    ],
)
def test_planar_lattice(validate_input, changes, error):
    model = Model.from_yaml(EXAMPLES / "glioblastoma/model.yaml")
    grid = dict(cell_type="cancer cell", counts=[3, 2, 1], origin_um=[-1, 0, 0], spacing_um=[1, 2, 1])
    model.settings["initial_conditions"]["cell_positions"] = dict(enabled=True, lattice=grid | changes)
    validate_input(model, error)


@pytest.mark.native
def test_dose_capacity(validate_input):
    model = Model.from_yaml(EXAMPLES / "glioblastoma/model.yaml")
    model.settings["cell_insertions"][0]["lattice"]["counts"] = [2, 2, 2]
    validate_input(model, "fit the grid")


@pytest.mark.native
def test_lattice_sources_are_exclusive(validate_input):
    model = Model.from_yaml(EXAMPLES / "glioblastoma/model.yaml")
    positions = model.settings["initial_conditions"]["cell_positions"]
    positions["filename"] = "conflict.csv"
    validate_input(model, "cannot be combined")
    del positions["filename"]
    model.settings["cell_insertions"][0]["positions"] = "conflict.csv"
    validate_input(model, "exactly one of positions")


@pytest.mark.native
def test_planar_domain_rejects_stacked_layers(validate_input):
    model = Model.from_yaml(EXTENDED / "model.yaml")
    model.settings["initial_conditions"]["cell_positions"] = dict(
        enabled=True,
        lattice=dict(cell_type="tumor", counts=[2, 2, 2], origin_um=[0, 0, 0], spacing_um=[10, 10, 10]),
    )
    validate_input(model, "one layer at z = 0")
    model.settings["initial_conditions"]["cell_positions"]["lattice"]["counts"] = [2, 2, 1]
    validate_input(model)
