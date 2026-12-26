"""Run the YAML and independent Python entry points for every paired example."""

import os
import subprocess
from runpy import run_path

import numpy as np
import pytest
from physicell import Model
from schema_golden import ROOT, example_variant, snapshot

PAIRS = sorted(path for path in (ROOT / "examples").glob("*/model.yaml") if path.with_suffix(".py").is_file())
CLI = os.getenv("PHYSICELL_GOLDEN_CLI")
CAPTURE = os.getenv("PHYSICELL_CAPTURE")


@pytest.fixture(params=PAIRS, ids=lambda path: path.parent.name)
def pair(request, monkeypatch):
    source = request.param
    yaml_model = Model.from_yaml(source)

    def unexpected(*args, **kwargs):
        pytest.fail("Importing or building an example must not load another model or start a simulation")

    with monkeypatch.context() as guard:
        guard.setattr(Model, "simulate", unexpected)
        guard.setattr(Model, "from_yaml", unexpected)
        namespace = run_path(str(source.with_suffix(".py")))
        assert callable(namespace.get("build_model"))
        python_model = namespace["build_model"]()
    assert isinstance(python_model, Model)
    assert python_model.input_root == source.parent
    return source, yaml_model, python_model


def test_authored_equivalence(pair):
    source, yaml_model, python_model = pair
    assert yaml_model.to_bytes() == python_model.to_bytes()
    if audit := os.getenv("PHYSICELL_CONFIG_AUDIT"):
        # Dynamic builders still get the native semantic checks. The separate
        # AST check uses the original Python source for authoring conventions.
        subprocess.run([audit, "config-authored", str(source.with_suffix(".py").relative_to(ROOT))],
                       input=python_model.to_yaml(), text=True, cwd=ROOT, check=True)


@pytest.mark.skipif(not CAPTURE, reason="Run make check-schema-golden for the native preparation comparison")
def test_prepared_equivalence(pair, tmp_path):
    source, yaml_model, python_model = pair
    binary = tmp_path / "model.bin"
    binary.write_bytes(python_model.to_bytes())
    captured = tmp_path / "prepared"
    subprocess.run([CAPTURE, "yaml", source, captured], cwd=ROOT, check=True)
    expected = captured.read_bytes()
    subprocess.run([CAPTURE, "binary", binary, captured], cwd=ROOT, check=True)
    assert captured.read_bytes() == expected

    for substrate in yaml_model.settings["substrates"].values():
        substrate.setdefault("units", "dimensionless")
    for collection in ("cells", "cell_profiles"):
        for cell in yaml_model.settings.get(collection, {}).values():
            for datum in cell.get("custom_data", {}).values():
                datum.setdefault("units", "dimensionless")
    explicit = tmp_path / "explicit_units.yaml"
    explicit.write_text(yaml_model.to_yaml())
    subprocess.run([CAPTURE, "yaml", explicit, captured], cwd=ROOT, check=True)
    assert captured.read_bytes() == expected


@pytest.mark.native_binary
@pytest.mark.skipif(not CLI, reason="Set PHYSICELL_GOLDEN_CLI to the freshly built matching CLI")
def test_short_run_equivalence(pair, tmp_path, native_extension):
    source, yaml_model, python_model = pair
    for model in (yaml_model, python_model):
        example_variant(source.parent.name, model)
    yaml_path = tmp_path / "short.yaml"
    yaml_path.write_text(yaml_model.to_yaml())
    direct = tmp_path / "direct"
    binary = tmp_path / "binary"
    binary.mkdir()
    subprocess.run([CLI, yaml_path, "--run-dir", direct, "--snapshots", "on",
                    "--snapshot-format", "compact", "--capacity", "512"], cwd=ROOT, check=True, timeout=60)
    native_extension.simulate_flatbuffer(python_model.to_bytes(), os.fsencode(binary), None,
                                         0.0, 1, False, 0, 0, 512, False)

    rtol, atol = (1e-12, 1e-14) if os.getenv("PHYSICELL_GOLDEN_PRECISION") == "fp64" else (1e-5, 2e-7)
    for frame in ("initial.json", "final.json"):
        first, second = snapshot(direct / frame), snapshot(binary / frame)
        assert first.keys() == second.keys()
        for key, values in first.items():
            if key in {"cells", "fields", "totals"}:
                np.testing.assert_allclose(values, second[key], rtol=rtol, atol=atol, err_msg=key)
            else:
                np.testing.assert_array_equal(values, second[key], err_msg=key)
    assert {file.name: file.read_bytes() for file in direct.glob("*.csv")} == {
        file.name: file.read_bytes() for file in binary.glob("*.csv")
    }
