"""Run the YAML and independent Python entry points for every paired example."""

import os
import subprocess
from runpy import run_path

import numpy as np
import physicell as pc
import pytest
from resident_cases import ROOT

PAIRS = sorted(path for path in (ROOT / "examples").glob("*/model.yaml") if path.with_suffix(".py").is_file())
CLI = os.getenv("PHYSICELL_EXAMPLE_CLI")


@pytest.fixture(params=PAIRS, ids=lambda path: path.parent.name)
def pair(request, monkeypatch):
    source = request.param
    yaml_model = pc.Model.from_yaml(source)

    def unexpected(*args, **kwargs):
        pytest.fail("Importing or building an example must not load another model or start a simulation")

    with monkeypatch.context() as guard:
        guard.setattr(pc.Model, "simulate", unexpected)
        guard.setattr(pc.Model, "from_yaml", unexpected)
        guard.setattr(pc.Model, "from_bytes", unexpected)
        namespace = run_path(str(source.with_suffix(".py")))
        assert callable(namespace.get("build_model"))
        python_model = namespace["build_model"]()
    assert isinstance(python_model, pc.Model)
    assert python_model.input_root == source.parent
    return source, yaml_model, python_model


def test_authored_equivalence(pair):
    source, yaml_model, python_model = pair
    assert yaml_model.to_bytes() == python_model.to_bytes()
    if audit := os.getenv("PHYSICELL_CONFIG_AUDIT"):
        # Check the built configuration with the same rules as direct YAML.
        # The AST checker handles conventions in the original Python source.
        subprocess.run([audit, "config-authored", str(source.with_suffix(".py").relative_to(ROOT))],
                       input=python_model.to_yaml(), text=True, cwd=ROOT, check=True)


@pytest.mark.native
def test_native_preparation(pair, validate_input, request):
    source, _, python_model = pair
    if request.node.get_closest_marker("native_yaml"):
        validate_input(source)
    else:
        validate_input(python_model)


def shorten_example(name, model):
    """Limit the horizon and sample size without changing any biological clocks."""
    if name not in ("tumor_biology", "tumor_immune"):
        model.duration = float(model.settings["overall"].get("dt_diffusion", 0.01))
    if name == "glioblastoma":
        grid = model.settings["initial"]["lattice"]
        grid.update(counts=[3, 3, 2], origin_um=[-12, -12, -6])
        for group in model.settings["insertions"][0]["lattice"]["groups"]:
            group["count"] = 2
    if name == "tumor_immune_extended":
        grid = model.settings["initial"]["lattice"]
        for group in grid["groups"]:
            group["count"] = 3
        # Both doses fall outside this variant's horizon.
        del model.settings["insertions"]


def snapshot(path):
    frame = pc.Snapshot(path)
    ids = frame.cell_column("ID")
    order = np.argsort(ids)
    assert len(np.unique(ids)) == frame.cell_count
    metadata = frame.metadata
    columns = metadata["cells"]["columns"]
    schema = [columns, metadata["cells"]["types"], metadata["fields"]["substrates"],
              frame.space_units, frame.time_units, frame.simulation_time]
    discrete = {"cell_type", "cycle_model", "current_phase", "number_of_nuclei", "dead",
                "current_death_model", "is_motile", "chemotaxis_index", "chemotaxis_direction",
                "plate_attached", "sheet_neighbors", "generation"}
    indices = [c["index"] for c in columns if c["name"] in discrete]
    cells = frame.cells()[order]
    return {
        "schema": schema,
        "ids": ids[order],
        "discrete": cells[:, indices],
        "cells": cells,
        "fields": frame.fields()[:, 4:].T,
        "totals": np.array(list(map(list, (pair.values() for pair in frame.flux_totals().values())))),
    }


@pytest.mark.native_binary
@pytest.mark.skipif(not CLI, reason="Set PHYSICELL_EXAMPLE_CLI to the matching native CLI")
def test_short_run_equivalence(pair, tmp_path, native_extension):
    source, yaml_model, python_model = pair
    for model in (yaml_model, python_model):
        shorten_example(source.parent.name, model)
    yaml_path = tmp_path / "short.yaml"
    yaml_path.write_text(yaml_model.to_yaml())
    direct = tmp_path / "direct"
    binary = tmp_path / "binary"
    binary.mkdir()
    subprocess.run([CLI, yaml_path, "--run-dir", direct, "--snapshots", "on",
                    "--snapshot-format", "compact", "--capacity", "512"], cwd=ROOT, check=True, timeout=60)
    native_extension.simulate_flatbuffer(python_model.to_bytes(), os.fsencode(binary), None,
                                         0.0, 1, False, 0, 0, 512, False)

    for substrate in yaml_model.settings["substrates"].values():
        substrate.setdefault("units", "dimensionless")
    for collection in ("cells", "cell_profiles"):
        for cell in yaml_model.settings.get(collection, {}).values():
            for datum in cell.get("custom_data", {}).values():
                datum.setdefault("units", "dimensionless")
    yaml_path.write_text(yaml_model.to_yaml())
    explicit = tmp_path / "explicit_units"
    subprocess.run([CLI, yaml_path, "--run-dir", explicit, "--snapshots", "on",
                    "--snapshot-format", "compact", "--capacity", "512"], cwd=ROOT, check=True, timeout=60)

    for output in (binary, explicit):
        assert_run_equivalence(direct, output)


def assert_run_equivalence(direct, other):
    for frame in ("initial.json", "final.json"):
        first, second = snapshot(direct / frame), snapshot(other / frame)
        assert first["schema"] == second["schema"]
        assert first["cells"].dtype == second["cells"].dtype
        rtol, atol = (1e-12, 1e-14) if first["cells"].dtype.itemsize == 8 else (1e-5, 2e-7)
        for key in ("cells", "fields", "totals"):
            np.testing.assert_allclose(first[key], second[key], rtol=rtol, atol=atol, err_msg=key)
        for key in ("ids", "discrete"):
            np.testing.assert_array_equal(first[key], second[key], err_msg=key)
    assert {file.name: file.read_bytes() for file in direct.glob("*.csv")} == {
        file.name: file.read_bytes() for file in other.glob("*.csv")
    }
