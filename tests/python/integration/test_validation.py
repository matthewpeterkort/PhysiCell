"""The real executable must accept models with no visible device and no output."""

import os
import struct
import subprocess
from pathlib import Path

import physicell as pc
import pytest
import yaml
from resident_cases import read_model

from tools.packaging.check_gpu_wheel import wheel_model

ROOT = Path(__file__).resolve().parents[3]
EXECUTABLE = ROOT / "project_gpu"
SOURCE = ROOT / "examples/tumor_immune/model.yaml"
TUMOR_BIOLOGY = ROOT / "examples/tumor_biology/model.yaml"
METABOLISM = ROOT / "examples/metabolism/model.yaml"
TEMPORAL_CHEMOTAXIS = ROOT / "tests/fixtures/schema/temporal-chemotaxis.yaml"
MODELS = sorted(
    path
    for path in (ROOT / "examples").rglob("*")
    if path.suffix in {".yaml", ".yml"}
)
pytestmark = pytest.mark.native_yaml


def validate(*args, cwd=ROOT):
    return subprocess.run(
        [EXECUTABLE, *args],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=20,
    )


@pytest.mark.parametrize("published", ["initial.json", "output00000001.json", "final.json", "run.json"])
def test_run_preserves_published_output(tmp_path, published):
    output = tmp_path / "existing"
    output.mkdir()
    payload = output / "initial_mesh0.mat"
    payload.write_bytes(b"existing snapshot data")
    manifest = output / published
    manifest.write_bytes(b'{"mesh": "initial_mesh0.mat"}')

    result = validate(SOURCE, "--run-dir", output, "--snapshots", "on")

    assert result.returncode != 0
    assert "already contains published results" in result.stderr
    assert manifest.read_bytes() == b'{"mesh": "initial_mesh0.mat"}'
    assert payload.read_bytes() == b"existing snapshot data"
    assert set(output.iterdir()) == {manifest, payload}


def test_run_respects_an_existing_output_reservation(tmp_path):
    output = tmp_path / "existing"
    reservation = output / ".physicell-writing"
    reservation.mkdir(parents=True)

    result = validate(SOURCE, "--run-dir", output, "--snapshots", "on")

    assert result.returncode != 0
    assert "reserved for writing" in result.stderr
    assert set(output.iterdir()) == {reservation}


@pytest.mark.parametrize(
    ("filename", "snapshots"),
    [
        ("final.json", "on"),
        ("initial_mesh0.mat", "on"),
        ("output00000042_cells.mat", "on"),
        ("output00000042_attack_target_ids.bin", "on"),
        ("run.json", "off"),
        (".physicell-writing/latest.pc", "off"),
    ],
)
def test_checkpoint_path_cannot_shadow_run_output(tmp_path, filename, snapshots):
    output = tmp_path / "new-output"
    result = validate(
        SOURCE, "--run-dir", output, "--snapshots", snapshots,
        "--checkpoint", output / filename, "--checkpoint-interval", "0.1",
    )

    assert result.returncode != 0
    assert "Checkpoint path conflicts with simulation output" in result.stderr
    assert not output.exists()


def test_checkpoint_path_resolves_output_directory_alias(tmp_path):
    output = tmp_path / "new-output"
    output.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(output, target_is_directory=True)
    result = validate(
        SOURCE, "--run-dir", alias, "--snapshots", "on",
        "--checkpoint", output / "final.json", "--checkpoint-interval", "0.1",
    )

    assert result.returncode != 0
    assert "Checkpoint path conflicts with simulation output" in result.stderr
    assert list(output.iterdir()) == []


def model_with_cell_count(tmp_path, count):
    config = read_model(SOURCE)
    config["initial"]["random_per_type"] = str(count)
    config["initial"]["enabled"] = "false"
    model = tmp_path / f"cells-{count}.yaml"
    model.write_text(yaml.safe_dump(config, sort_keys=False))
    return model


def test_default_model_is_the_bundled_example():
    result = validate("--validate")
    assert result.returncode == 0, result.stderr
    assert "Validated examples/tumor_immune/model.yaml" in result.stdout


@pytest.mark.parametrize("model", MODELS, ids=lambda path: str(path.relative_to(ROOT)))
def test_models(model, tmp_path):
    output = tmp_path / "unused"
    result = validate("--validate", model, "--run-dir", output, "--snapshots", "on", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert f"Validated {model}" in result.stdout
    assert not output.exists()


@pytest.mark.parametrize(("change", "error"), [
    ({"substrate": "unknown"}, "Unknown metabolic substrate"),
    ({"substrate": "oxygen"}, "map owns substrate"),
    ({"max_rate": -0.5}, "must be positive"),
    ({"half_saturation": 0}, "must be positive"),
    ({"half_saturation": "nan"}, "finite number"),
    ({"hypoxic_uptake_factor": 0}, "must be positive"),
    ({"hypoxic_uptake_factor": -1}, "must be positive"),
    ({"rate": 3}, "Unknown glucose setting rate"),
])
def test_invalid_metabolism(tmp_path, change, error):
    settings = yaml.safe_load(METABOLISM.read_text())
    uptake = next(iter(settings["cells"].values()))["metabolism"]["uptake"]
    if change.get("substrate") == "unknown":
        uptake["unknown"] = uptake.pop("glucose")
    else:
        uptake["glucose"].update(change)
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(settings))
    result = validate("--validate", path)
    assert result.returncode == 1 and error in result.stderr


@pytest.mark.parametrize(("change", "error"), [
    ({"substrate": "missing"}, "Unknown metabolic substrate"),
    ({"substrate": "lactate"}, "requires uptake"),
    ({"kin": 0}, "must be positive"),
    ({"kout": -1}, "must be positive"),
    ({"initial_concentration": -0.1}, "finite and nonnegative"),
    ({"lysis_release_fraction": -0.1}, "finite and nonnegative"),
    ({"lysis_release_fraction": 1.1}, "between zero and one"),
    ({"ingestion_transfer_fraction": -0.1}, "finite and nonnegative"),
    ({"ingestion_transfer_fraction": 1.1}, "between zero and one"),
    ({"transport": 1}, "Unknown glucose setting transport"),
])
def test_invalid_membrane(tmp_path, change, error):
    settings = yaml.safe_load(METABOLISM.read_text())
    fields = settings["substrates"]
    fields["lactate"] = dict(fields["glucose"], initial_condition=0)
    metabolism = next(iter(settings["cells"].values()))["metabolism"]
    change = dict(change)
    target = change.pop("substrate", "glucose")
    metabolism["membrane"] = {target: {"kin": 1, "kout": 1, **change}}
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(settings))
    result = validate("--validate", path)
    assert result.returncode == 1 and error in result.stderr


@pytest.mark.parametrize(("entry", "error"), [
    ({"time": 0.1, "substrate": "glucose", "action": "replace", "fraction": 0.5}, "Invalid medium schedule"),
    ({"time": 0, "substrate": "missing", "action": "replace", "fraction": 0.5}, "Invalid medium schedule"),
    ({"time": 0, "substrate": "glucose", "action": "replace", "fraction": 1.1}, "Invalid medium schedule"),
    ({"time": 0, "substrate": "glucose", "action": "replace", "fraction": -0.1}, "Invalid medium schedule"),
    ({"time": 0, "substrate": "glucose", "action": "replace", "fraction": 0.5, "concentration": -1},
     "finite and nonnegative"),
    ({"time": 0, "substrate": "glucose", "action": "evaporate", "fraction": 1}, "evaporation"),
    ({"time": 0, "substrate": "glucose", "action": "evaporate", "fraction": 0.2, "concentration": 1}, "evaporation"),
    ({"time": 0, "substrate": "glucose", "action": "mix", "fraction": 0.5}, "Unknown medium schedule action"),
    ({"time": 0, "substrate": "glucose", "action": "replace", "fraction": 0.5, "extra": 1},
     "Unknown medium schedule setting"),
])
def test_invalid_medium_schedule(tmp_path, entry, error):
    settings = yaml.safe_load(METABOLISM.read_text())
    settings["medium_schedule"] = [entry]
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(settings))
    result = validate("--validate", path)
    assert result.returncode == 1 and error in result.stderr


def test_duplicate_medium_event_rejected(tmp_path):
    settings = yaml.safe_load(METABOLISM.read_text())
    entry = {"time": 0, "substrate": "glucose", "action": "replace", "fraction": 0.5}
    settings["medium_schedule"] = [entry, dict(entry)]
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(settings))
    result = validate("--validate", path)
    assert result.returncode == 1 and "Invalid medium schedule" in result.stderr


@pytest.mark.parametrize(("change", "error"), [
    ({"unknown": 1}, "Unknown ATP setting"),
    ({"oxygen": "missing"}, "Unknown metabolic substrate"),
    ({"oxygen": "glutamate"}, "requires uptake"),
    ({"lactate": "glutamate"}, "requires release"),
    ({"p_to_o2": 0}, "p_to_o2 must be positive"),
    ({"leak_weight": 1.1}, "leak_weight must be between zero and one"),
    ({"atp_linked_fraction": 0.9, "leak_fraction": 0.2}, "cannot sum above one"),
    ({"glycolytic_atp_per_lactate": -1}, "finite and nonnegative"),
])
def test_invalid_atp_accounting(tmp_path, change, error):
    settings = yaml.safe_load(METABOLISM.read_text())
    fields = settings["substrates"]
    for name in ("lactate", "glutamate"):
        fields[name] = dict(fields["glucose"], initial_condition=0)
    metabolism = next(iter(settings["cells"].values()))["metabolism"]
    metabolism["glycolysis"] = {"glucose": "glucose", "lactate": "lactate",
                                "lactate_per_glucose": 1.5}
    metabolism["atp"] = {
        "oxygen": "oxygen", "lactate": "lactate", "p_to_o2": 5.45,
        "leak_weight": 0.1, "atp_linked_fraction": 0.7, "leak_fraction": 0.2,
        "glycolytic_atp_per_lactate": 1.0, **change,
    }
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(settings))
    result = validate("--validate", path)
    assert result.returncode == 1 and error in result.stderr


def test_atp_rule_requires_accounting(tmp_path):
    settings = yaml.safe_load(METABOLISM.read_text())
    rules = tmp_path / "rules.csv"
    rules.write_text("hct116,total ATP production,increases,cycle entry,1,1,1,0\n")
    settings["rule_files"] = [{"filename": str(tmp_path / "rules.csv")}]
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(settings))
    result = validate("--validate", path)
    assert result.returncode == 1 and "No ATP accounting configured" in result.stderr


def test_duplicate_membrane_substrate_rejected(tmp_path):
    settings = yaml.safe_load(METABOLISM.read_text())
    metabolism = next(iter(settings["cells"].values()))["metabolism"]
    metabolism["membrane"] = {"glucose": {"kin": 1, "kout": 1}}
    path = tmp_path / "model.yaml"
    content = yaml.safe_dump(settings).replace(
        "      membrane:\n        glucose:\n          kin: 1\n          kout: 1",
        "      membrane: {glucose: {}, glucose: {}}",
    )
    path.write_text(content)
    result = validate("--validate", path)
    assert result.returncode == 1 and "duplicate" in result.stderr.lower()


def test_hypoxic_uptake_requires_adaptation(tmp_path):
    settings = yaml.safe_load(METABOLISM.read_text())
    uptake = next(iter(settings["cells"].values()))["metabolism"]["uptake"]
    uptake["oxygen"]["hypoxic_uptake_factor"] = 0.5
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(settings))
    result = validate("--validate", path)
    assert result.returncode == 1 and "requires a hypoxia response" in result.stderr


@pytest.mark.parametrize(("change", "error"), [
    ({"glucose": "lactate"}, "different substrates"),
    ({"glucose": "unavailable"}, "Unknown metabolic substrate"),
    ({"lactate": "missing"}, "Unknown metabolic substrate"),
    ({"lactate_per_glucose": 2.1}, "between zero and two"),
    ({"hypoxic_lactate_per_glucose": -1}, "between zero and two"),
    ({"hypoxic_lactate_per_glucose": 1.25}, "requires a hypoxia response"),
    ({"hypoxic_uptake_factor": 2}, "Unknown glycolysis setting hypoxic_uptake_factor"),
    ({"rate": 1}, "Unknown glycolysis setting"),
])
def test_invalid_glycolysis(tmp_path, change, error):
    settings = yaml.safe_load(METABOLISM.read_text())
    fields = settings["substrates"]
    fields["lactate"] = dict(fields["glucose"], initial_condition=0)
    metabolism = next(iter(settings["cells"].values()))["metabolism"]
    metabolism["glycolysis"] = {
        "glucose": "glucose", "lactate": "lactate",
        "lactate_per_glucose": 1.5, **change,
    }
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(settings))
    result = validate("--validate", path)
    assert result.returncode == 1 and error in result.stderr


@pytest.mark.parametrize("missing", ["glucose", "lactate"])
def test_glycolysis_requires_explicit_field_names(tmp_path, missing):
    settings = yaml.safe_load(METABOLISM.read_text())
    fields = settings["substrates"]
    fields["lactate"] = dict(fields["glucose"], initial_condition=0)
    metabolism = next(iter(settings["cells"].values()))["metabolism"]
    pathway = {"glucose": "glucose", "lactate": "lactate", "lactate_per_glucose": 1.5}
    pathway.pop(missing)
    metabolism["glycolysis"] = pathway
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(settings))
    result = validate("--validate", path)
    assert result.returncode == 1 and f"missing required field {missing}" in result.stderr


def test_glycolysis_yield_bound_is_structural(tmp_path):
    settings = yaml.safe_load(METABOLISM.read_text())
    fields = settings["substrates"]
    fields["lactate"] = dict(fields["glucose"], initial_condition=0)
    metabolism = next(iter(settings["cells"].values()))["metabolism"]
    metabolism["glycolysis"] = {
        "glucose": "glucose", "lactate": "lactate", "lactate_per_glucose": 2.0}
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(settings))
    result = validate("--validate", path)
    assert result.returncode == 0, result.stderr
    metabolism["glycolysis"]["lactate_per_glucose"] = 2.1
    path.write_text(yaml.safe_dump(settings))
    result = validate("--validate", path)
    assert result.returncode == 1 and "between zero and two" in result.stderr


@pytest.mark.parametrize(("change", "error"), [
    ({"unknown": 1}, "Unknown conversion setting"),
    ({"product": "missing"}, "Unknown metabolic substrate"),
    ({"product": "glutamine"}, "must be different"),
    ({"substrate": "serine"}, "requires uptake"),
    ({"yield_per_uptake": -1}, "finite and nonnegative"),
    ({"hypoxic_yield_per_uptake": 0.75}, "requires a hypoxia response"),
])
def test_invalid_conversion(tmp_path, change, error):
    settings = yaml.safe_load(METABOLISM.read_text())
    fields = settings["substrates"]
    for name in ("glutamine", "glutamate", "serine"):
        fields[name] = dict(fields["glucose"], initial_condition=0)
    metabolism = next(iter(settings["cells"].values()))["metabolism"]
    metabolism["uptake"]["glutamine"] = {"max_rate": 1, "half_saturation": 1}
    metabolism["conversions"] = [{
        "substrate": "glutamine", "product": "glutamate", "yield_per_uptake": 0.5, **change,
    }]
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(settings))
    result = validate("--validate", path)
    assert result.returncode == 1 and error in result.stderr


def test_duplicate_conversion_product_with_glycolysis(tmp_path):
    settings = yaml.safe_load(METABOLISM.read_text())
    fields = settings["substrates"]
    fields["lactate"] = dict(fields["glucose"], initial_condition=0)
    metabolism = next(iter(settings["cells"].values()))["metabolism"]
    metabolism["glycolysis"] = {"glucose": "glucose", "lactate": "lactate",
                                "lactate_per_glucose": 1}
    metabolism["conversions"] = [{
        "substrate": "glucose", "product": "lactate", "yield_per_uptake": 0.5,
    }]
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(settings))
    result = validate("--validate", path)
    assert result.returncode == 1 and "once per product and cell type" in result.stderr


@pytest.mark.parametrize("spatial", [False, True])
def test_negative_initial_nutrient(tmp_path, spatial):
    settings = yaml.safe_load(METABOLISM.read_text())
    if spatial:
        path = tmp_path / "field.csv"
        path.write_text("x,y,z,oxygen\n0,0,0,-1\n")
        settings["field_options"] = {"initial_condition": {"enabled": True, "type": "csv", "filename": str(path)}}
    else:
        settings["substrates"]["oxygen"]["initial_condition"] = -1
    model = tmp_path / "negative.yaml"
    model.write_text(yaml.safe_dump(settings))
    result = validate("--validate", model)
    assert result.returncode == 1 and "Negative initial concentration for metabolic substrate oxygen" in result.stderr


@pytest.mark.parametrize("source", ["units", "time", "linear", "rule", "signal", "csv", "distribution", "custom"])
def test_conflicting_metabolism(tmp_path, source):
    model = yaml.safe_load(METABOLISM.read_text())
    cell = next(iter(model["cells"].values()))
    error = "linear uptake"
    if source == "units":
        model["substrates"]["oxygen"]["units"] = "mmHg"
        error = "requires units"
    elif source == "time":
        model["overall"]["time_units"] = "hour"
        error = "time_units min"
    elif source == "linear":
        cell["secretion"] = {'glucose': {'uptake': 0.1}}
        error = "cannot combine"
    elif source == "rule":
        (tmp_path / "rules.csv").write_text("hct116,oxygen,increases,glucose uptake,1,0.5,1,0\n")
        model["rule_files"] = [{"filename": str(tmp_path / "rules.csv")}]
    elif source == "signal":
        del cell["metabolism"]["uptake"]["oxygen"]
        (tmp_path / "rules.csv").write_text("hct116,metabolic uptake of oxygen,increases,cycle entry,1,0.5,1,0\n")
        model["rule_files"] = [{"filename": str(tmp_path / "rules.csv")}]
        error = "no metabolic uptake of oxygen configured for hct116"
    elif source == "csv":
        (tmp_path / "cells.csv").write_text("x,y,z,type,glucose uptake\n0,0,0,hct116,1\n")
        model["initial"] = {
            "enabled": True, "filename": str(tmp_path / "cells.csv")
        }
    elif source == "distribution":
        cell["distributions"] = [{"behavior": {'uptake': 'glucose'}, "type": "uniform", "min": 0, "max": 1}]
    elif source == "custom":
        cell["custom_data"] = {"metabolic_uptake_glucose": {"value": 1}}
        error = "conflicts with custom data"
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(model))
    result = validate("--validate", path)
    assert result.returncode == 1 and error in result.stderr.lower()


@pytest.mark.parametrize("typed_phenotype", [False, True], ids=["engine-default", "typed-phenotype"])
def test_python_authored_model(tmp_path, typed_phenotype):
    model = wheel_model()
    model.duration = 10
    if typed_phenotype:
        model.to_object().cells[0].traits = pc.CellTraits(
            cycle=pc.Cycle(model="live", transitions=[
                pc.PhaseTransition(start=0, end=0, rate=0, fixed_duration=False),
            ]),
            death=[pc.Death(model="apoptosis", rate=0), pc.Death(model="necrosis", rate=0)],
            motility=pc.Motility(speed=0, enabled=False),
        )
    source = tmp_path / "model.yaml"
    source.write_text(model.to_yaml(), encoding="utf-8")
    result = validate("--validate", source, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert f"Validated {source}" in result.stdout


@pytest.mark.parametrize(
    ("sections", "stdout", "error"),
    [
        pytest.param({}, "", "", id="engine-defaults"),
        pytest.param({"domain": {"thickness": 10}}, "", "only valid for planar", id="spatial-with-thickness"),
        pytest.param({"domain": {"spacing": 0}}, "", "Domain spacing and thickness must be positive", id="zero-spacing"),
        pytest.param({"overall": {"max_time": -1}}, "", "Invalid simulation time", id="negative-duration"),
        *[
            pytest.param({"overall": {step: 0}}, "", "Invalid simulation time", id=f"zero-{step}")
            for step in ("dt_diffusion", "dt_mechanics", "dt_phenotype")
        ],
        pytest.param({"overall": {"dt_mechanics": 0.2, "dt_phenotype": 2}}, "", "", id="explicit-time-steps"),
        pytest.param({"save": {"full_data": {"enabled": True}}}, "", "", id="default-snapshot-interval"),
        pytest.param(
            {"save": {"full_data": {"enabled": False, "interval": 0}}}, "", "", id="disabled-snapshot-interval"
        ),
        pytest.param(
            {"save": {"full_data": {"enabled": True, "interval": 0}}},
            "", "Invalid simulation time", id="enabled-snapshot-interval",
        ),
        pytest.param({"options": {"seed": 0}}, "", "", id="integer-seed"),
        pytest.param({"options": {"seed": 0, "clock_seed": True}}, "", "mutually exclusive", id="seed-conflict"),
        pytest.param({"options": {"clock_seed": True}}, "Using system clock for random seed", "", id="clock-seed"),
        pytest.param(
            {"options": {"virtual_wall_at_domain_edge": True, "automated_spring_adhesions": False}},
            "Disabling automated spring adhesions", "", id="wall-and-disabled-springs",
        ),
    ],
)
def test_domain_clock_and_output_settings(tmp_path, sections, stdout, error):
    model = pc.Model.from_yaml(ROOT / "tests/fixtures/growing/model.yaml")
    settings = model.settings
    settings["overall"] = {"max_time": 0}
    settings.pop("save")
    settings.pop("options")
    settings["initial"]["enabled"] = False
    settings["initial"]["random_per_type"] = 1
    for section, values in sections.items():
        settings.setdefault(section, {}).update(values)
    path = tmp_path / "settings.yaml"
    path.write_text(model.to_yaml(), encoding="utf-8")

    output = tmp_path / "unused"
    result = validate("--validate", path, "--run-dir", output, cwd=tmp_path)
    assert not output.exists()
    if error:
        assert result.returncode == 1 and error in result.stderr, result
    else:
        assert result.returncode == 0, result.stderr
        assert f"Validated {path}" in result.stdout
        if stdout:
            assert stdout in result.stdout


@pytest.mark.parametrize("selector", [
    "ki67_advanced", "ki67_basic", "flow_cytometry_basic", "live_apoptotic",
    "total_cells", "live", "flow_cytometry_separated", "cycling_quiescent",
])
def test_cell_cycle_configurations(tmp_path, selector):
    model = pc.Model.from_yaml(ROOT / "tests/fixtures/growing/model.yaml")
    model.settings["initial"]["enabled"] = False
    model.settings["initial"]["random_per_type"] = 1
    phenotype = next(iter(model.settings["cells"].values()))
    phenotype["cycle"] = {"model": selector}
    path = tmp_path / "cycle.yaml"
    path.write_text(model.to_yaml(), encoding="utf-8")
    result = validate("--validate", path, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert f"Validated {path}" in result.stdout
    if selector in {"live_apoptotic", "total_cells"}:
        assert "Substituting standard_models().live" in result.stdout


@pytest.mark.parametrize(("start", "end", "death"), [(0, 2, False), (1, 0, True)])
def test_rejects_missing_phase_links(tmp_path, start, end, death):
    model = pc.Model.from_yaml(ROOT / "tests/fixtures/growing/model.yaml")
    phenotype = model.to_object().cells[0].traits
    transition = pc.PhaseTransition(start=start, end=end, rate=0.5)
    if death:
        phenotype.death = [pc.Death(model="apoptosis", rate=0, transitions=[transition])]
    else:
        phenotype.cycle = pc.Cycle(model="ki67_advanced", transitions=[transition])
    path = tmp_path / "model.yaml"
    path.write_text(model.to_yaml(), encoding="utf-8")

    result = validate("--validate", path, cwd=tmp_path)
    assert result.returncode == 1, result
    assert f"No transition from phase {start} to phase {end}" in result.stderr


def test_rule_aliases_share_one_target(tmp_path):
    model = pc.Model.from_yaml(ROOT / "tests/fixtures/growing/model.yaml")
    model.settings["initial"]["enabled"] = False
    model.settings["rule_files"] = [{"filename": str(tmp_path / "rules.csv")}]
    source = tmp_path / "model.yaml"
    source.write_text(model.to_yaml(), encoding="utf-8")
    rules = tmp_path / "rules.csv"
    first = "spheroid,nutrient,increases,cycle entry,1,0.1,1,0\n"
    rules.write_text(first + "spheroid,pressure,decreases,exit from cycle phase 0,0,0.1,1,0\n", encoding="utf-8")
    result = validate("--validate", source, cwd=tmp_path)
    assert result.returncode == 0, result.stderr

    rules.write_text(first + first.replace("cycle entry", "exit from cycle phase 0"), encoding="utf-8")
    result = validate("--validate", source, cwd=tmp_path)
    assert result.returncode == 1
    assert "Duplicate signal nutrient for behavior cycle entry" in result.stderr


def test_removed_extension_is_rejected(tmp_path):
    model = tmp_path / "removed.yaml"
    config = yaml.safe_load(SOURCE.read_text())
    config["extensions"] = {"custom": {}}
    model.write_text(yaml.safe_dump(config))
    result = validate("--validate", model)
    assert result.returncode != 0 and "Unknown model setting extensions" in result.stderr


def test_imported_overrides_cannot_write_a_snapshot(tmp_path):
    config = read_model(SOURCE)
    cells = tmp_path / "cells.csv"
    cells.write_text("x,y,z,type,volume\n30,30,0,tumor,120.0\n")
    config["initial"].update(
        filename=str(cells)
    )
    model = tmp_path / "model.yaml"
    model.write_text(yaml.safe_dump(config, sort_keys=False))
    output = tmp_path / "must-not-exist"
    result = validate(model, "--validate", "--run-dir", output, "--snapshots", "on")
    assert result.returncode == 0, result.stderr
    assert not output.exists()
    cells.unlink()
    result = validate(model, "--validate")
    assert (
        result.returncode != 0
        and str(cells) in result.stderr
        and "not found" in result.stderr
    )


@pytest.mark.parametrize(("behavior", "selector"), [
    ("attack tumor", {"attack": "tumor"}),
    ("attack damage rate", "attack_damage"),
    ("attack duration", "attack_duration"),
    ("immunogenicity to t_cell", {"immunogenicity": "t_cell"}),
])
@pytest.mark.parametrize("source", ["csv", "distribution"])
def test_negative_initial_interaction_rate_is_rejected(tmp_path, behavior, selector, source):
    model = model_with_cell_count(tmp_path, 1)
    config = yaml.load(model.read_text(), Loader=yaml.BaseLoader)
    if source == "csv":
        (tmp_path / "cells.csv").write_text(f"x,y,z,type,{behavior}\n30,30,0,tumor,-1\n")
        config["initial"].update(
            enabled="true", filename=str(tmp_path / ("cells.csv"))
        )
    else:
        next(iter(config["cells"].values()))["distributions"] = [
                {"behavior": selector, "type": "uniform", "min": -1, "max": -1, "check_base": False}
            ]
    model.write_text(yaml.safe_dump(config, sort_keys=False))
    result = validate("--validate", model)
    assert result.returncode == 1
    assert f"nonnegative per-cell value for {behavior}" in result.stderr


@pytest.mark.parametrize("source", ["csv", "distribution"])
def test_unsupported_initial_override_is_rejected(tmp_path, source):
    model = model_with_cell_count(tmp_path, 1)
    config = yaml.load(model.read_text(), Loader=yaml.BaseLoader)
    if source == "csv":
        seed = tmp_path / "cells.csv"
        seed.write_text("x,y,z,type,cycle entry\n30,30,0,tumor,0.5\n")
        config["initial"].update(
            enabled="true", filename=str(tmp_path / (seed.name))
        )
    else:
        next(iter(config["cells"].values()))["distributions"] = [{
                "behavior": "cycle_entry",
                "type": "uniform",
                "min": "0.25",
                "max": "0.50",
                "check_base": "false",
            }]
    model.write_text(yaml.safe_dump(config, sort_keys=False))
    result = validate("--validate", model)
    assert result.returncode == 1 and "Unsupported per-cell override for resident CUDA: cycle entry" in result.stderr


def test_unsupported_distribution_is_rejected_with_no_initial_cells(tmp_path):
    model = model_with_cell_count(tmp_path, 0)
    config = yaml.load(model.read_text(), Loader=yaml.BaseLoader)
    next(iter(config["cells"].values()))["distributions"] = [{
            "behavior": "cycle_entry",
            "type": "uniform",
            "min": "0.25",
            "max": "0.50",
            "check_base": "false",
        }]
    model.write_text(yaml.safe_dump(config, sort_keys=False))

    result = validate("--validate", model)
    assert result.returncode == 1
    assert "Unsupported per-cell override for resident CUDA: cycle entry" in result.stderr


@pytest.mark.parametrize(("type_id", "message"), [
    ("0.5", "Invalid initial cell CSV typeID"),
    ("2147483648", "Invalid initial cell CSV typeID"),
    ("-2147483649", "Invalid initial cell CSV typeID"),
    ("1e100", "Invalid initial cell CSV typeID"),
    (None, "Cannot read initial cell CSV"),
])
def test_invalid_initial_csv_is_not_silently_accepted(tmp_path, type_id, message):
    model = model_with_cell_count(tmp_path, 0)
    config = yaml.load(model.read_text(), Loader=yaml.BaseLoader)
    cells = tmp_path / "cells.csv"
    if type_id is None:
        cells.mkdir()  # On Linux opening a directory succeeds, then the first read fails.
    else:
        cells.write_text(f"30,30,0,{type_id}\n")
    config["initial"].update(
        enabled="true", filename=str(tmp_path / ("cells.csv"))
    )
    model.write_text(yaml.safe_dump(config, sort_keys=False))
    result = validate("--validate", model)
    assert result.returncode != 0 and message in result.stderr


def test_unknown_initial_cell_column_remains_ignored(tmp_path):
    model = model_with_cell_count(tmp_path, 0)
    config = yaml.load(model.read_text(), Loader=yaml.BaseLoader)
    cells = tmp_path / "cells.csv"
    cells.write_text("x,y,z,type,extension-only\n30,30,0,tumor,1\n")
    config["initial"].update(
        enabled="true", filename=str(cells)
    )
    model.write_text(yaml.safe_dump(config, sort_keys=False))

    result = validate("--validate", model)
    assert result.returncode == 0, result.stderr
    assert "I don't know how to process extension-only so I skipped it." in result.stdout


def test_asymmetric_division_rule_rejects_negative_probability(tmp_path):
    path = tmp_path / "growing.yaml"
    model = yaml.load((ROOT / "tests/fixtures/growing/model.yaml").read_text(), Loader=yaml.BaseLoader)
    model["initial"]["enabled"] = "false"
    next(iter(model["cells"].values()))["cycle"]["asymmetric_division"] = {
        "enabled": "true", "probabilities": {"spheroid": "1"},
    }
    rules = tmp_path / "rules.csv"
    rules.write_text("spheroid,volume,decreases,asymmetric division to spheroid,-0.25,1,1,0\n")
    model["rule_files"] = [
        {"filename": str(rules)},
    ]
    path.write_text(yaml.safe_dump(model, sort_keys=False))

    result = validate("--validate", path)
    assert result.returncode == 1, result
    assert "Asymmetric division rule probabilities must be nonnegative" in result.stderr


def test_behavior_base_values_follow_cell_definition_order(tmp_path):
    model = model_with_cell_count(tmp_path, 2)
    config = yaml.load(model.read_text(), Loader=yaml.BaseLoader)
    definitions = config["cells"]
    for definition, type_id in zip(definitions.values(), ("0", "2", "1")):
        definition["id"] = type_id

    tumor = definitions["tumor"]
    tumor.setdefault("mechanics", {})["affinities"] = {"tumor": "0.1", "t_cell": "0.2", "macrophage": "0.8"}
    tumor["distributions"] = [
            {
                "type": "uniform",
                "behavior": {'adhesion_affinity': 't_cell'},
                "min": "0.15",
                "max": "0.25",
                "check_base": "true",
            }
        ]
    model.write_text(yaml.safe_dump(config, sort_keys=False))

    result = validate("--validate", model)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("args", "error"),
    [
        (("--capacity", "1"), "cover the initial population"),
        (("--host-volume-slots", "999"), "Host volume slots"),
        (("--capacity", "2147483648", "--snapshots", "on"), "MAT v4"),
        (("--validate",), "Usage"),
        (("--checkpoint-interval", "nan"), "Usage"),
        (("--checkpoint-interval", "2min"), "Usage"),
        (("--checkpoint-interval", "0"), "Usage"),
        (("--checkpoint-interval", "-1"), "Usage"),
        (("--checkpoint", "run.pc"), "require a simulation"),
        (("--resume", "unused.pc"), "require a simulation"),
        (("--capacity", "0"), "Usage"),
    ],
)
def test_invalid_limits(args, error):
    result = validate(SOURCE, "--validate", *args)
    assert result.returncode != 0 and error in result.stderr, result


def check_wide_validation(result, model):
    if os.environ.get("SLOT_BITS") == "64":
        assert result.returncode == 0, result
    elif os.environ.get("SLOT_BITS") == "32":
        assert result.returncode != 0, result
    if result.returncode:
        assert "SLOT_BITS=64" in result.stderr, result.stderr
    else:
        assert f"Validated {model}" in result.stdout
        assert "Wide cell slots" in result.stderr


def test_population_above_32_bit_is_validated_without_allocation(tmp_path):
    model = model_with_cell_count(tmp_path, 2**32)
    output = tmp_path / "unused"
    result = validate("--validate", model, "--snapshots", "off", "--run-dir", output)
    assert not output.exists()
    check_wide_validation(result, model)


def test_large_population_with_insufficient_capacity_is_rejected(tmp_path):
    model = model_with_cell_count(tmp_path, 2**32)
    result = validate(
        "--validate", model, "--snapshots", "off", "--capacity", str(2**32 - 1)
    )
    assert result.returncode != 0 and "cover the initial population" in result.stderr, result


def test_slot_capacity_above_32_bit_is_not_truncated(tmp_path):
    model = model_with_cell_count(tmp_path, 0)
    output = tmp_path / "unused"
    result = validate(
        "--validate", model, "--snapshots", "off", "--capacity", str(2**32),
        "--run-dir", output,
    )
    assert not output.exists()
    check_wide_validation(result, model)


def test_cell_count_multiplication_overflow_is_rejected(tmp_path):
    model = model_with_cell_count(tmp_path, (1 << (8 * struct.calcsize("P"))) - 1)
    result = validate("--validate", model, "--snapshots", "off")
    assert result.returncode != 0 and "overflows size_t" in result.stderr, result


@pytest.mark.parametrize("parent", ["", "missing", "spheroid", "future"])
def test_explicit_parent_must_be_an_earlier_cell(tmp_path, parent):
    model = yaml.safe_load((ROOT / "tests/fixtures/growing/model.yaml").read_text())
    cells = model["cells"]
    cells["spheroid"]["parent"] = parent
    cells["future"] = {"id": 1}
    path = tmp_path / "parent.yaml"
    path.write_text(yaml.safe_dump(model, sort_keys=False))
    result = validate("--validate", path)
    assert result.returncode != 0
    error = "parent must name an earlier cell definition" if parent else "expected lowercase snake_case"
    assert error in result.stderr


@pytest.mark.parametrize("parameter", [{}, {"integer": 0, "flag": False}])
def test_experiment_parameter_requires_one_typed_value(tmp_path, parameter):
    model = pc.Model.from_yaml(ROOT / "tests/fixtures/growing/model.yaml")
    model.settings["parameters"] = {"sample": parameter}
    path = tmp_path / "parameter.yaml"
    path.write_text(model.to_yaml())
    result = validate("--validate", path)
    assert result.returncode != 0
    assert "parameters.sample requires one of integer, number, flag, or text" in result.stderr


@pytest.mark.parametrize(
    ("before", "after", "error"),
    [
        ("x: [0.0, 63.0]", "x: [0.0, 1e30]", "Grid extent"),
        ("x: [0.0, 63.0]", "x: [0.0, 1e7]", "Grid size"),
        ("spacing: 1.0", "spacing: 0", "Domain spacing and thickness must be positive"),
    ],
)
def test_invalid_field(tmp_path, before, after, error):
    model = tmp_path / "invalid.yaml"
    model.write_text(SOURCE.read_text().replace(before, after))
    result = validate("--validate", model)
    assert result.returncode != 0 and error in result.stderr, result


@pytest.mark.parametrize(
    ("kind", "lower", "upper", "error"),
    [
        ("normal", "1", "1", "Empty or invalid sampling interval"),
        ("log_normal", "1", "1", "Empty or invalid sampling interval"),
        ("log10_normal", "1", "1", "Empty or invalid sampling interval"),
        ("normal", "100", "101", "Could not draw a value inside the sampling interval"),
    ],
)
def test_impossible_initial_distribution_finishes(tmp_path, kind, lower, upper, error):
    path = model_with_cell_count(tmp_path, 1)
    model = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
    next(iter(model["cells"].values()))["distributions"] = [{
            "behavior": "migration_speed",
            "type": kind,
            "check_base": "false",
            "mu": "0",
            "sigma": "1",
            "lower_bound": lower,
            "upper_bound": upper,
        }]
    path.write_text(yaml.safe_dump(model, sort_keys=False))
    result = validate("--validate", path)
    assert result.returncode == 1 and error in result.stderr, result


def test_fixed_field_faces(tmp_path):
    model = tmp_path / "fixed.yaml"
    config = read_model(SOURCE)
    face = config["substrates"]["anti_tumoral_factor"].setdefault("faces", {}).setdefault("xmin", {})
    face.update(enabled=True, value=38)
    model.write_text(yaml.safe_dump(config, sort_keys=False))
    result = validate("--validate", model)
    assert result.returncode == 0, result.stderr
    result = validate("--validate", model, "--gpus", "2")
    assert result.returncode == 0, result.stderr
    face["value"] = -1
    model.write_text(yaml.safe_dump(config, sort_keys=False))
    result = validate("--validate", model)
    assert result.returncode != 0 and "concentration is outside the supported range" in result.stderr, result


def test_overlapping_boundary_changes_rejected(tmp_path):
    model = pc.Model.from_yaml(TUMOR_BIOLOGY)
    model.settings["boundary_schedule"] *= 2
    path = tmp_path / "invalid.yaml"
    path.write_text(model.to_yaml())
    result = validate("--validate", path)
    assert result.returncode == 1
    assert "Overlapping boundary changes" in result.stderr


def test_vessel_exchange_rejects_a_fixed_face_for_the_same_substrate(tmp_path):
    model = yaml.safe_load(pc.Model.from_yaml(TUMOR_BIOLOGY).to_yaml())
    substrates = model["substrates"]
    glucose = substrates["glucose"]
    glucose["faces"] = {"ymin": {"enabled": True, "value": 0}}
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(model, sort_keys=False))
    result = validate("--validate", path)
    assert result.returncode == 1
    assert "Vessel exchange overlaps a fixed face for the same substrate" in result.stderr


TEMPORAL_UNITS_ERROR = (
    "temporal_chemotaxis requires overall time_units min and space_units micron"
)
TEMPORAL_COMBINATION_ERROR = (
    "temporal_chemotaxis cannot be combined with enabled chemotaxis or advanced_chemotaxis"
)


def write_temporal_model(tmp_path, config):
    path = tmp_path / "temporal.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path


def temporal_motility(config):
    # read_model materializes the profile's traits into the cell definition.
    return config["cells"]["founder"]["motility"]


def temporal_settings(config):
    return temporal_motility(config)["temporal_chemotaxis"]


def test_valid_temporal_chemotaxis(tmp_path):
    path = write_temporal_model(tmp_path, read_model(TEMPORAL_CHEMOTAXIS))
    result = validate("--validate", path)
    assert result.returncode == 0, result.stderr
    assert f"Validated {path}" in result.stdout


@pytest.mark.parametrize(("section", "field", "value"), [
    ("temporal_chemotaxis", "initial_adaptation", "0"),
    ("temporal_chemotaxis", "initial_adaptation", "1"),
    ("temporal_chemotaxis", "tumble_response", "0"),
    ("motility", "speed", "0"),
])
def test_valid_temporal_chemotaxis_boundaries(tmp_path, section, field, value):
    config = read_model(TEMPORAL_CHEMOTAXIS)
    motility = temporal_motility(config)
    target = motility["temporal_chemotaxis"] if section == "temporal_chemotaxis" else motility
    target[field] = value
    path = write_temporal_model(tmp_path, config)
    result = validate("--validate", path)
    assert result.returncode == 0, result.stderr
    assert f"Validated {path}" in result.stdout


@pytest.mark.parametrize(("field", "value"), [
    ("time_units", "hour"),
    ("space_units", "millimeter"),
])
def test_invalid_temporal_units(tmp_path, field, value):
    config = read_model(TEMPORAL_CHEMOTAXIS)
    config["overall"][field] = value
    path = write_temporal_model(tmp_path, config)
    result = validate("--validate", path)
    assert result.returncode == 1
    assert TEMPORAL_UNITS_ERROR in result.stderr


@pytest.mark.parametrize(("substrate", "error"), [
    ("missing", "Unknown temporal chemotaxis substrate missing"),
    ("", "missing required field temporal_chemotaxis.substrate"),
])
def test_invalid_temporal_substrate(tmp_path, substrate, error):
    config = read_model(TEMPORAL_CHEMOTAXIS)
    temporal_settings(config)["substrate"] = substrate
    path = write_temporal_model(tmp_path, config)
    result = validate("--validate", path)
    assert result.returncode == 1
    assert error in result.stderr


@pytest.mark.parametrize(("field", "value", "error"), [
    ("half_saturation", "nan", "finite number"),
    ("half_saturation", "inf", "finite number"),
    ("half_saturation", "0", "half_saturation must be finite and positive"),
    ("half_saturation", "-1", "half_saturation must be finite and positive"),
    ("adaptation_time", "nan", "finite number"),
    ("adaptation_time", "inf", "finite number"),
    ("adaptation_time", "0", "adaptation_time must be finite and positive"),
    ("adaptation_time", "-1", "adaptation_time must be finite and positive"),
])
def test_invalid_temporal_coefficients(tmp_path, field, value, error):
    config = read_model(TEMPORAL_CHEMOTAXIS)
    temporal_settings(config)[field] = value
    path = write_temporal_model(tmp_path, config)
    result = validate("--validate", path)
    assert result.returncode == 1
    assert error in result.stderr


@pytest.mark.parametrize(("value", "error"), [
    ("nan", "finite number"),
    ("inf", "finite number"),
    ("-0.001", "tumble_response must be finite and nonnegative"),
    ("-1", "tumble_response must be finite and nonnegative"),
])
def test_invalid_temporal_tumble_response(tmp_path, value, error):
    config = read_model(TEMPORAL_CHEMOTAXIS)
    temporal_settings(config)["tumble_response"] = value
    path = write_temporal_model(tmp_path, config)
    result = validate("--validate", path)
    assert result.returncode == 1
    assert error in result.stderr


@pytest.mark.parametrize(("value", "error"), [
    ("-0.01", "initial_adaptation must be in [0,1]"),
    ("1.01", "initial_adaptation must be in [0,1]"),
    ("nan", "finite number"),
    ("inf", "finite number"),
])
def test_invalid_temporal_initial_adaptation(tmp_path, value, error):
    config = read_model(TEMPORAL_CHEMOTAXIS)
    temporal_settings(config)["initial_adaptation"] = value
    path = write_temporal_model(tmp_path, config)
    result = validate("--validate", path)
    assert result.returncode == 1
    assert error in result.stderr


@pytest.mark.parametrize("value", ["0", "-1"])
def test_invalid_temporal_persistence_time(tmp_path, value):
    config = read_model(TEMPORAL_CHEMOTAXIS)
    temporal_motility(config)["persistence_time"] = value
    path = write_temporal_model(tmp_path, config)
    result = validate("--validate", path)
    assert result.returncode == 1
    assert "finite positive persistence_time" in result.stderr


@pytest.mark.parametrize("value", ["-0.001", "-1"])
def test_invalid_temporal_speed(tmp_path, value):
    config = read_model(TEMPORAL_CHEMOTAXIS)
    temporal_motility(config)["speed"] = value
    path = write_temporal_model(tmp_path, config)
    result = validate("--validate", path)
    assert result.returncode == 1
    assert "finite nonnegative speed" in result.stderr


@pytest.mark.parametrize(
    "mode",
    [
        {"chemotaxis": {"enabled": True, "substrate": "nutrient"}},
        {
            "advanced_chemotaxis": {
                "enabled": True,
                "sensitivities": {"nutrient": 0.5},
            }
        },
    ],
    ids=["chemotaxis", "advanced-chemotaxis"],
)
def test_temporal_rejects_spatial_chemotaxis(tmp_path, mode):
    config = read_model(TEMPORAL_CHEMOTAXIS)
    temporal_motility(config).update(mode)
    path = write_temporal_model(tmp_path, config)
    result = validate("--validate", path)
    assert result.returncode == 1
    assert TEMPORAL_COMBINATION_ERROR in result.stderr


@pytest.mark.parametrize("value", ["0.5", "-0.5"])
def test_temporal_rejects_migration_bias(tmp_path, value):
    config = read_model(TEMPORAL_CHEMOTAXIS)
    temporal_motility(config)["migration_bias"] = value
    path = write_temporal_model(tmp_path, config)
    result = validate("--validate", path)
    assert result.returncode == 1
    assert "temporal_chemotaxis cannot be combined with a nonzero migration_bias" in result.stderr


@pytest.mark.parametrize("field", [
    "substrate",
    "half_saturation",
    "adaptation_time",
    "tumble_response",
])
def test_disabled_temporal_chemotaxis_still_requires_mandatory_fields(tmp_path, field):
    config = read_model(TEMPORAL_CHEMOTAXIS)
    temporal_settings(config)["enabled"] = "false"
    del temporal_settings(config)[field]
    path = write_temporal_model(tmp_path, config)
    result = validate("--validate", path)
    assert result.returncode == 1
    assert f"missing required field temporal_chemotaxis.{field}" in result.stderr


def test_disabled_temporal_chemotaxis_with_mandatory_fields_is_accepted(tmp_path):
    config = read_model(TEMPORAL_CHEMOTAXIS)
    temporal_settings(config)["enabled"] = "false"
    path = write_temporal_model(tmp_path, config)
    result = validate("--validate", path)
    assert result.returncode == 0, result.stderr
    assert f"Validated {path}" in result.stdout


def test_inherited_temporal_chemotaxis_is_validated_without_local_motility(tmp_path):
    config = read_model(TEMPORAL_CHEMOTAXIS)
    # The child has no local motility block; it inherits temporal mode from founder.
    config["cells"]["temporal_child"] = {"parent": "founder"}
    assert "motility" not in config["cells"]["temporal_child"]
    path = write_temporal_model(tmp_path, config)
    result = validate("--validate", path)
    assert result.returncode == 0, result.stderr
    assert f"Validated {path}" in result.stdout
