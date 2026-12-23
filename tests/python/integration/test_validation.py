"""The real executable must accept models with no visible device and no output."""

import os
import struct
import subprocess
from pathlib import Path

import pytest
import yaml
from physicell import (
    CellType,
    Cycle,
    DeathModel,
    Domain,
    InitialConditions,
    Model,
    Motility,
    PhaseTransition,
    Phenotype,
    Substrate,
    TimeSettings,
)
from physicell.study import WellStudy

from examples.flat_well.study_controls import CASES, perturbation
from examples.glioblastoma.prepare import INPUTS, prepare

ROOT = Path(__file__).resolve().parents[3]
EXECUTABLE = ROOT / "project_gpu"
SOURCE = ROOT / "examples/tumor_immune/model.yaml"
GLIOBLASTOMA = ROOT / "examples/glioblastoma/model.yaml"
METABOLISM = ROOT / "examples/metabolism/model.yaml"
STUDY = ROOT / "examples/flat_well/study.yaml"
PROFILES = STUDY.parent / "profiles"
# The study runners compose these into native models before --validate.
STUDY_RECIPES = {STUDY, *(STUDY.parent / "feedback").glob("*.yaml"), *(STUDY.parent / name for name in (
    "entry-comparison.yaml", "entry-interaction.yaml",
    "baseline.yaml", "multigeneration.yaml", "variation.yaml", "neighborhood.yaml", "g1-challenge.yaml",
    "damage-response.yaml", "stress-renewal.yaml", "rechallenge.yaml", "withdrawal.yaml"))}
MODELS = sorted(
    path
    for path in (ROOT / "examples").rglob("*")
    if path.suffix in {".yaml", ".yml"} and path not in STUDY_RECIPES and PROFILES not in path.parents
)
pytestmark = pytest.mark.skipif(
    not EXECUTABLE.is_file(), reason="build project_gpu to validate YAML"
)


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
    config = yaml.load(SOURCE.read_text(), Loader=yaml.BaseLoader)
    config["user_parameters"]["number_of_cells"]["value"] = str(count)
    config["initial_conditions"]["cell_positions"]["enabled"] = "false"
    model = tmp_path / f"cells-{count}.yaml"
    model.write_text(yaml.safe_dump(config, sort_keys=False))
    return model


def test_default_model_is_the_bundled_example():
    result = validate("--validate")
    assert result.returncode == 0, result.stderr
    assert "Validated examples/tumor_immune/model.yaml" in result.stdout


def test_native_inputs_composed_from_assay_components(tmp_path):
    from physicell.composition.model import assemble

    from examples.flat_well.density_study import density_study
    from examples.flat_well.fork_pulse import pulse_study
    from examples.flat_well.independent_inputs import dck_model

    density = density_study(tmp_path / "density", spacing=15, repulsion=1, mitogen=2, yap=0.0002,
                            contact_inhibition=True)
    positions = tmp_path / "enzyme.csv"
    positions.write_text("x,y,z,type,pool_fmol.parent\n20,100,0,compartment,0.1\n")
    feedback, _ = assemble(STUDY.parent / "feedback/model.yaml")
    for model in (feedback, dck_model(positions), next(density.resolve()).model, next(pulse_study().resolve()).model):
        path = tmp_path / "composed.yaml"
        path.write_text(model.to_yaml())
        result = validate("--validate", path)
        assert result.returncode == 0, result.stderr


def test_all_study_profiles_resolve_to_valid_native_models(tmp_path):
    reference = WellStudy.from_yaml(STUDY)
    profiles = set()
    for case in CASES:
        study = perturbation(reference, case)
        profiles.update(profile.name for profile in (study.cell, study.compound, study.condition))
        for resolved in study.resolve():
            path = tmp_path / f"{case}-{resolved.well.name}.yaml"
            path.write_text(resolved.model.to_yaml())
            result = validate("--validate", path)
            assert result.returncode == 0, (path, result.stderr)
    turnover = reference.with_profile(PROFILES / "dctp-turnover.yaml")
    profiles.update(profile.name for profile in turnover.additional_profiles)
    for resolved in turnover.resolve():
        path = tmp_path / f"turnover-{resolved.variant}-{resolved.well.name}.yaml"
        path.write_text(resolved.model.to_yaml())
        result = validate("--validate", path)
        assert result.returncode == 0, (path, result.stderr)
    supplied = [yaml.safe_load(p.read_text())["name"] for p in PROFILES.glob("*.y*ml")]
    assert sorted(profiles) == sorted(supplied)


@pytest.mark.parametrize("model", MODELS, ids=lambda path: str(path.relative_to(ROOT)))
def test_models(model, tmp_path):
    cwd = ROOT
    if model == GLIOBLASTOMA:
        prepare(tmp_path / INPUTS)
        cwd = tmp_path
    output = tmp_path / "unused"
    result = validate("--validate", model, "--run-dir", output, "--snapshots", "on", cwd=cwd)
    assert result.returncode == 0, result.stderr
    assert f"Validated {model}" in result.stdout
    assert not output.exists()


@pytest.mark.parametrize(("change", "error"), [
    ({"substrate": "unknown"}, "Unknown metabolic substrate"),
    ({"substrate": "oxygen"}, "Duplicate metabolic uptake"),
    ({"max_rate": -0.5}, "must be positive"),
    ({"half_saturation": 0}, "must be positive"),
    ({"half_saturation": "nan"}, "finite number"),
    ({"hypoxic_uptake_factor": 0}, "must be positive"),
    ({"hypoxic_uptake_factor": -1}, "must be positive"),
    ({"rate": 3}, "Unknown uptake setting"),
])
def test_invalid_metabolism(tmp_path, change, error):
    settings = yaml.safe_load(METABOLISM.read_text())
    settings["cell_definitions"][0]["phenotype"]["metabolism"]["uptake"][0].update(change)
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
    ({"transport": 1}, "Unknown membrane setting"),
])
def test_invalid_membrane(tmp_path, change, error):
    settings = yaml.safe_load(METABOLISM.read_text())
    fields = settings["microenvironment_setup"]["substrates"]
    fields.append(dict(fields[0], name="lactate", initial_condition=0))
    metabolism = settings["cell_definitions"][0]["phenotype"]["metabolism"]
    metabolism["membrane"] = [{"substrate": "glucose", "kin": 1, "kout": 1, **change}]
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
    fields = settings["microenvironment_setup"]["substrates"]
    for name in ("lactate", "glutamate"):
        fields.append(dict(fields[0], name=name, initial_condition=0))
    metabolism = settings["cell_definitions"][0]["phenotype"]["metabolism"]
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
    rules.write_text("HCT116,total ATP production,increases,cycle entry,1,1,1,0\n")
    settings["cell_rules"] = [{"enabled": True, "folder": str(tmp_path), "filename": "rules.csv"}]
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(settings))
    result = validate("--validate", path)
    assert result.returncode == 1 and "No ATP accounting configured" in result.stderr


def test_duplicate_membrane_substrate_rejected(tmp_path):
    settings = yaml.safe_load(METABOLISM.read_text())
    metabolism = settings["cell_definitions"][0]["phenotype"]["metabolism"]
    entry = {"substrate": "glucose", "kin": 1, "kout": 1}
    metabolism["membrane"] = [entry, dict(entry)]
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(settings))
    result = validate("--validate", path)
    assert result.returncode == 1 and "only once per substrate" in result.stderr


def test_hypoxic_uptake_requires_adaptation(tmp_path):
    settings = yaml.safe_load(METABOLISM.read_text())
    uptake = settings["cell_definitions"][0]["phenotype"]["metabolism"]["uptake"]
    next(item for item in uptake if item["substrate"] == "oxygen")["hypoxic_uptake_factor"] = 0.5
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
    ({"hypoxic_uptake_factor": 2}, "moved to uptake"),
    ({"rate": 1}, "Unknown glycolysis setting"),
])
def test_invalid_glycolysis(tmp_path, change, error):
    settings = yaml.safe_load(METABOLISM.read_text())
    fields = settings["microenvironment_setup"]["substrates"]
    fields.append(dict(fields[0], name="lactate", initial_condition=0))
    metabolism = settings["cell_definitions"][0]["phenotype"]["metabolism"]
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
    fields = settings["microenvironment_setup"]["substrates"]
    fields.append(dict(fields[0], name="lactate", initial_condition=0))
    metabolism = settings["cell_definitions"][0]["phenotype"]["metabolism"]
    pathway = {"glucose": "glucose", "lactate": "lactate", "lactate_per_glucose": 1.5}
    pathway.pop(missing)
    metabolism["glycolysis"] = pathway
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(settings))
    result = validate("--validate", path)
    assert result.returncode == 1 and f"missing required field {missing}" in result.stderr


def test_glycolysis_yield_bound_is_structural(tmp_path):
    settings = yaml.safe_load(METABOLISM.read_text())
    fields = settings["microenvironment_setup"]["substrates"]
    fields.append(dict(fields[0], name="lactate", initial_condition=0))
    metabolism = settings["cell_definitions"][0]["phenotype"]["metabolism"]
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
    fields = settings["microenvironment_setup"]["substrates"]
    for name in ("glutamine", "glutamate", "serine"):
        fields.append(dict(fields[0], name=name, initial_condition=0))
    metabolism = settings["cell_definitions"][0]["phenotype"]["metabolism"]
    metabolism["uptake"].append({"substrate": "glutamine", "max_rate": 1, "half_saturation": 1})
    metabolism["conversions"] = [{
        "substrate": "glutamine", "product": "glutamate", "yield_per_uptake": 0.5, **change,
    }]
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(settings))
    result = validate("--validate", path)
    assert result.returncode == 1 and error in result.stderr


def test_duplicate_conversion_product_with_glycolysis(tmp_path):
    settings = yaml.safe_load(METABOLISM.read_text())
    fields = settings["microenvironment_setup"]["substrates"]
    fields.append(dict(fields[0], name="lactate", initial_condition=0))
    metabolism = settings["cell_definitions"][0]["phenotype"]["metabolism"]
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
    field = settings["microenvironment_setup"]
    if spatial:
        path = tmp_path / "field.csv"
        path.write_text("x,y,z,oxygen\n0,0,0,-1\n")
        field["options"] = {"initial_condition": {"enabled": True, "type": "csv", "filename": str(path)}}
    else:
        field["substrates"][1]["initial_condition"] = -1
    model = tmp_path / "negative.yaml"
    model.write_text(yaml.safe_dump(settings))
    result = validate("--validate", model)
    assert result.returncode == 1 and "Negative initial concentration for metabolic substrate oxygen" in result.stderr


@pytest.mark.parametrize("source", ["units", "time", "linear", "rule", "signal", "csv", "distribution", "custom"])
def test_conflicting_metabolism(tmp_path, source):
    model = yaml.safe_load(METABOLISM.read_text())
    cell = model["cell_definitions"][0]
    error = "linear uptake"
    if source == "units":
        model["microenvironment_setup"]["substrates"][1]["units"] = "mmHg"
        error = "requires units"
    elif source == "time":
        model["overall"]["time_units"] = "hour"
        error = "time_units min"
    elif source == "linear":
        cell["phenotype"]["secretion"] = [{"name": "glucose", "uptake_rate": 0.1}]
        error = "cannot combine"
    elif source == "rule":
        (tmp_path / "rules.csv").write_text("HCT116,oxygen,increases,glucose uptake,1,0.5,1,0\n")
        model["cell_rules"] = [{"enabled": True, "folder": str(tmp_path), "filename": "rules.csv"}]
    elif source == "signal":
        cell["phenotype"]["metabolism"]["uptake"].pop()
        (tmp_path / "rules.csv").write_text("HCT116,metabolic uptake of oxygen,increases,cycle entry,1,0.5,1,0\n")
        model["cell_rules"] = [{"enabled": True, "folder": str(tmp_path), "filename": "rules.csv"}]
        error = "no metabolic uptake of oxygen configured for hct116"
    elif source == "csv":
        (tmp_path / "cells.csv").write_text("x,y,z,type,glucose uptake\n0,0,0,HCT116,1\n")
        model["initial_conditions"] = {"cell_positions": {
            "enabled": True, "type": "csv", "folder": str(tmp_path), "filename": "cells.csv"
        }}
    elif source == "distribution":
        cell["initial_parameter_distributions"] = {
            "distributions": [{"behavior": "glucose uptake", "type": "Uniform", "min": 0, "max": 1}]
        }
    elif source == "custom":
        cell["custom_data"] = {"metabolic_uptake_glucose": {"value": 1}}
        error = "conflicts with custom data"
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(model))
    result = validate("--validate", path)
    assert result.returncode == 1 and error in result.stderr.lower()


@pytest.mark.parametrize("typed_phenotype", [False, True], ids=["engine-default", "typed-phenotype"])
def test_python_authored_model(tmp_path, typed_phenotype):
    phenotype = Phenotype()
    if typed_phenotype:
        phenotype = Phenotype(
            cycle=Cycle(model="live", transitions=[PhaseTransition(start_index=0, end_index=0, rate=0)]),
            death=[DeathModel(model="apoptosis", rate=0), DeathModel(model="necrosis", rate=0)],
            motility=Motility(speed=0, enabled=False),
        )
    model = Model(
        domain=Domain(use_2d=True),
        time=TimeSettings(duration=10),
        substrates=[Substrate(name="nutrient", initial_concentration=1)],
        cell_types=[CellType(name="default", id=0, phenotype=phenotype)],
        initial_conditions=InitialConditions(cells_per_type=5),
        seed=42,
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
        pytest.param({"domain": {"use_2D": True, "dz": 10}}, "", "", id="planar-unequal-dz"),
        pytest.param({"domain": {"dz": 10}}, "", "3D diffusion requires equal", id="3d-unequal-dz"),
        pytest.param(
            {"domain": {"use_2D": True, "dy": 10}}, "", "Planar diffusion requires equal", id="planar-unequal-dy"
        ),
        pytest.param({"domain": {"dx": 0}}, "", "Domain spacing must be positive", id="zero-spacing"),
        pytest.param({"overall": {"max_time": -1}}, "", "Invalid simulation time", id="negative-duration"),
        *[
            pytest.param({"overall": {step: 0}}, "", "Invalid simulation time", id=f"zero-{step}")
            for step in ("dt_diffusion", "dt_mechanics", "dt_phenotype")
        ],
        pytest.param({"overall": {"dt_mechanics": 0.2, "dt_phenotype": 2}}, "", "", id="explicit-time-steps"),
        pytest.param({"save": {"full_data": {"enable": True}}}, "", "", id="default-snapshot-interval"),
        pytest.param(
            {"save": {"full_data": {"enable": False, "interval": 0}}}, "", "", id="disabled-snapshot-interval"
        ),
        pytest.param(
            {"save": {"full_data": {"enable": True, "interval": 0}}},
            "", "Invalid simulation time", id="enabled-snapshot-interval",
        ),
        pytest.param({"options": {"random_seed": 0}}, "", "", id="integer-seed"),
        pytest.param({"options": {"random_seed": 2**32 - 1}}, "", "", id="maximum-seed"),
        pytest.param({"options": {"random_seed": 2**32}}, "", "options.random_seed", id="overflow-seed"),
        pytest.param({"options": {"random_seed": -1}}, "", "options.random_seed", id="negative-seed"),
        *[
            pytest.param({"options": options}, "Using system clock for random seed", "", id=case)
            for case, options in (
                ("omitted-seed-with-options", {}),
                ("random-seed", {"random_seed": "random"}),
                ("system-clock-seed", {"random_seed": "system_clock"}),
            )
        ],
        pytest.param(
            {"options": {"virtual_wall_at_domain_edge": True, "disable_automated_spring_adhesions": True}},
            "Disabling automated spring adhesions", "", id="wall-and-disabled-springs",
        ),
        pytest.param(
            {"options": {"legacy_random_points_on_sphere_in_divide": True}},
            "", "Legacy random division orientation is unsupported", id="unsupported-legacy-division",
        ),
    ],
)
def test_domain_clock_and_output_settings(tmp_path, sections, stdout, error):
    model = Model.from_yaml(ROOT / "tests/fixtures/growing/model.yaml")
    settings = model.settings
    settings["domain"].pop("use_2D")
    settings["overall"] = {"max_time": 0}
    settings.pop("save")
    settings.pop("options")
    settings["initial_conditions"]["cell_positions"]["enabled"] = False
    settings["user_parameters"]["number_of_cells"]["value"] = 1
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


@pytest.mark.parametrize(
    ("code", "name", "typed_name"),
    [
        (0, "Ki67 (advanced)", "advanced_ki67"),
        (1, "Ki67 (basic)", "basic_ki67"),
        (2, "Flow cytometry model (basic)", "flow_cytometry"),
        (3, None, "live"),
        (4, None, "live"),
        (5, "Live", "live"),
        (6, "Flow cytometry model (separated)", "separated_flow_cytometry"),
        (7, "Cycling-Quiescent model", "cycling_quiescent"),
    ],
)
def test_cell_cycle_configurations(tmp_path, code, name, typed_name):
    model = Model.from_yaml(ROOT / "tests/fixtures/growing/model.yaml")
    model.settings["initial_conditions"]["cell_positions"]["enabled"] = False
    model.settings["user_parameters"]["number_of_cells"]["value"] = 1
    phenotype = model.settings["cell_definitions"][0]["phenotype"]
    selectors = [{"code": code}]
    if name is not None:
        selectors.append({"name": name})
        selectors.append({"name": name.lower()})
    path = tmp_path / "cycle.yaml"
    for selector in selectors:
        phenotype["cycle"] = selector
        path.write_text(model.to_yaml(), encoding="utf-8")
        result = validate("--validate", path, cwd=tmp_path)
        assert result.returncode == 0, (selector, result.stderr)
        assert f"Validated {path}" in result.stdout
        if name is None:
            assert "Substituting standard_models().live" in result.stdout
        assert model.get_cell_type("spheroid").phenotype.cycle.model == typed_name
    model.get_cell_type("spheroid").configure(cycle=Cycle(model=typed_name))
    assert phenotype["cycle"]["code"] == (5 if name is None else code)


@pytest.mark.parametrize(("start", "end", "death"), [(0, 2, False), (1, 0, True)])
def test_rejects_missing_phase_links(tmp_path, start, end, death):
    model = Model.from_yaml(ROOT / "tests/fixtures/growing/model.yaml")
    cell = model.get_cell_type("spheroid")
    transition = PhaseTransition(start_index=start, end_index=end, rate=0.5)
    if death:
        cell.configure(death=[DeathModel(model="apoptosis", rate=0, transitions=[transition])])
    else:
        cell.configure(cycle=Cycle(model="advanced_ki67", transitions=[transition]))
    path = tmp_path / "model.yaml"
    path.write_text(model.to_yaml(), encoding="utf-8")

    result = validate("--validate", path, cwd=tmp_path)
    assert result.returncode == 1, result
    assert f"No transition from phase {start} to phase {end}" in result.stderr


def test_rule_aliases_share_one_target(tmp_path):
    model = Model.from_yaml(ROOT / "tests/fixtures/growing/model.yaml")
    model.settings["initial_conditions"]["cell_positions"]["enabled"] = False
    model.settings["cell_rules"] = [{"enabled": True, "filename": str(tmp_path / "rules.csv")}]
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


@pytest.mark.parametrize(
    "key,value",
    [
        ("exchange_after_kill", "gradual"),
        ("direction_distribution", "uniform"),
        ("max_motile_occupancy", "0"),
        ("max_motile_occupancy", "-1"),
    ],
)
def test_invalid_glioblastoma_options(tmp_path, key, value):
    prepare(tmp_path / INPUTS)
    model = tmp_path / "invalid.yaml"
    config = yaml.load(GLIOBLASTOMA.read_text(), Loader=yaml.BaseLoader)
    extension = config["extensions"]["glioblastoma"]
    section = extension["tumor"] if key == "exchange_after_kill" else extension["car_t_cells"][0]
    section[key] = value
    model.write_text(yaml.safe_dump(config, sort_keys=False))
    result = validate("--validate", model, cwd=tmp_path)
    assert result.returncode != 0 and key in result.stderr, result


def test_imported_overrides_cannot_write_a_snapshot(tmp_path):
    config = yaml.load(SOURCE.read_text(), Loader=yaml.BaseLoader)
    cells = tmp_path / "cells.csv"
    cells.write_text("x,y,z,type,volume\n30,30,0,tumor,120.0\n")
    config["initial_conditions"]["cell_positions"].update(
        folder=str(tmp_path), filename=cells.name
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


@pytest.mark.parametrize("source", ["initial", "scheduled"])
@pytest.mark.parametrize("volume", ["0", "-1", "nan"])
def test_cell_csv_volume_must_be_positive_and_finite(tmp_path, source, volume):
    config = yaml.load(SOURCE.read_text(), Loader=yaml.BaseLoader)
    cells = tmp_path / "cells.csv"
    cells.write_text(f"x,y,z,type,volume\n30,30,0,tumor,{volume}\n")
    if source == "initial":
        config["initial_conditions"]["cell_positions"].update(
            enabled="true", folder=str(tmp_path), filename=cells.name
        )
    else:
        config["cell_insertions"] = [{"time": "0", "positions": str(cells)}]
    model = tmp_path / f"invalid-{source}-{volume}.yaml"
    model.write_text(yaml.safe_dump(config, sort_keys=False))

    result = validate("--validate", model)

    assert result.returncode == 1
    assert "volume" in result.stderr.lower()


@pytest.mark.parametrize("behavior", ["attack tumor", "attack damage rate", "attack duration", "immunogenicity to t_cell"])
@pytest.mark.parametrize("source", ["csv", "distribution"])
def test_negative_initial_interaction_rate_is_rejected(tmp_path, behavior, source):
    model = model_with_cell_count(tmp_path, 1)
    config = yaml.load(model.read_text(), Loader=yaml.BaseLoader)
    if source == "csv":
        (tmp_path / "cells.csv").write_text(f"x,y,z,type,{behavior}\n30,30,0,tumor,-1\n")
        config["initial_conditions"]["cell_positions"].update(
            enabled="true", folder=str(tmp_path), filename="cells.csv"
        )
    else:
        config["cell_definitions"][0]["initial_parameter_distributions"] = {
            "distributions": [
                {"behavior": behavior, "type": "Uniform", "min": -1, "max": -1, "check_base": False}
            ]
        }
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
        config["initial_conditions"]["cell_positions"].update(
            enabled="true", folder=str(tmp_path), filename=seed.name
        )
    else:
        config["cell_definitions"][0]["initial_parameter_distributions"] = {
            "distributions": [{
                "behavior": "cycle entry",
                "type": "Uniform",
                "min": "0.25",
                "max": "0.50",
                "check_base": "false",
            }]
        }
    model.write_text(yaml.safe_dump(config, sort_keys=False))
    result = validate("--validate", model)
    assert result.returncode == 1 and "Unsupported per-cell override for resident CUDA: cycle entry" in result.stderr


def test_unsupported_distribution_is_rejected_with_no_initial_cells(tmp_path):
    model = model_with_cell_count(tmp_path, 0)
    config = yaml.load(model.read_text(), Loader=yaml.BaseLoader)
    config["cell_definitions"][0]["initial_parameter_distributions"] = {
        "distributions": [{
            "behavior": "cycle entry",
            "type": "Uniform",
            "min": "0.25",
            "max": "0.50",
            "check_base": "false",
        }]
    }
    model.write_text(yaml.safe_dump(config, sort_keys=False))

    result = validate("--validate", model)
    assert result.returncode == 1
    assert "Unsupported per-cell override for resident CUDA: cycle entry" in result.stderr


def test_unknown_initial_cell_column_remains_ignored(tmp_path):
    model = model_with_cell_count(tmp_path, 0)
    config = yaml.load(model.read_text(), Loader=yaml.BaseLoader)
    cells = tmp_path / "cells.csv"
    cells.write_text("x,y,z,type,extension-only\n30,30,0,tumor,1\n")
    config["initial_conditions"]["cell_positions"].update(
        enabled="true", folder=str(tmp_path), filename=cells.name
    )
    model.write_text(yaml.safe_dump(config, sort_keys=False))

    result = validate("--validate", model)
    assert result.returncode == 0, result.stderr
    assert "I don't know how to process extension-only so I skipped it." in result.stdout


def test_asymmetric_division_rule_rejects_negative_probability(tmp_path):
    path = tmp_path / "growing.yaml"
    model = yaml.load((ROOT / "tests/fixtures/growing/model.yaml").read_text(), Loader=yaml.BaseLoader)
    model["initial_conditions"]["cell_positions"]["enabled"] = "false"
    model["cell_definitions"][0]["phenotype"]["cycle"]["standard_asymmetric_division"] = {
        "enabled": "true", "probabilities": [{"name": "spheroid", "value": "1"}],
    }
    rules = tmp_path / "rules.csv"
    rules.write_text("spheroid,volume,decreases,asymmetric division to spheroid,-0.25,1,1,0\n")
    model["cell_rules"] = [
        {"enabled": "true", "protocol": "CBHG", "version": "3.0", "format": "csv",
         "folder": str(tmp_path), "filename": rules.name},
    ]
    path.write_text(yaml.safe_dump(model, sort_keys=False))

    result = validate("--validate", path)
    assert result.returncode == 1, result
    assert "Asymmetric division rule probabilities must be nonnegative" in result.stderr


def test_behavior_base_values_follow_cell_definition_order(tmp_path):
    model = model_with_cell_count(tmp_path, 2)
    config = yaml.load(model.read_text(), Loader=yaml.BaseLoader)
    definitions = config["cell_definitions"]
    for definition, type_id in zip(definitions, ("0", "2", "1")):
        definition["ID"] = type_id

    tumor = next(definition for definition in definitions if definition["name"] == "tumor")
    affinities = tumor["phenotype"]["mechanics"]["cell_adhesion_affinities"]
    for affinity in affinities:
        affinity["value"] = {"tumor": "0.1", "t_cell": "0.2", "macrophage": "0.8"}[affinity["name"]]
    tumor["initial_parameter_distributions"] = {
        "enabled": "true",
        "distributions": [
            {
                "type": "Uniform",
                "behavior": "adhesive affinity to t_cell",
                "min": "0.15",
                "max": "0.25",
                "check_base": "true",
            }
        ],
    }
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


@pytest.mark.parametrize(
    ("before", "after", "error"),
    [
        ("x_max: 63.0", "x_max: 1e30", "Grid extent"),
        ("x_max: 63.0", "x_max: 1e7", "Grid size"),
        ("dy: 1.0", "dy: 2.0", "3D diffusion requires equal dx, dy, and dz"),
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
        ("Normal", "1", "1", "Empty or invalid sampling interval"),
        ("LogNormal", "1", "1", "Empty or invalid sampling interval"),
        ("Log10Normal", "1", "1", "Empty or invalid sampling interval"),
        ("Normal", "100", "101", "Could not draw a value inside the sampling interval"),
    ],
)
def test_impossible_initial_distribution_finishes(tmp_path, kind, lower, upper, error):
    path = model_with_cell_count(tmp_path, 1)
    model = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
    model["cell_definitions"][0]["initial_parameter_distributions"] = {
        "distributions": [{
            "behavior": "migration speed",
            "type": kind,
            "check_base": "false",
            "mu": "0",
            "sigma": "1",
            "lower_bound": lower,
            "upper_bound": upper,
        }]
    }
    path.write_text(yaml.safe_dump(model, sort_keys=False))
    result = validate("--validate", path)
    assert result.returncode == 1 and error in result.stderr, result


def test_fixed_field_faces(tmp_path):
    model = tmp_path / "fixed.yaml"
    contents = SOURCE.read_text().replace(
        "{ID: xmin, enabled: false}", "{ID: xmin, enabled: true, value: 38}", 1
    )
    model.write_text(contents)
    result = validate("--validate", model)
    assert result.returncode == 0, result.stderr
    result = validate("--validate", model, "--gpus", "2")
    assert result.returncode == 0, result.stderr
    model.write_text(contents.replace("value: 38}", "value: -1}", 1))
    result = validate("--validate", model)
    assert result.returncode != 0 and "concentration is outside the supported range" in result.stderr, result


def test_overlapping_boundary_changes_rejected(tmp_path):
    from examples.tumor_biology.model import tissue
    model = tissue()
    model.settings["boundary_schedule"] *= 2
    path = tmp_path / "invalid.yaml"
    path.write_text(model.to_yaml())
    result = validate("--validate", path)
    assert result.returncode == 1
    assert "Overlapping boundary changes" in result.stderr


def test_vessel_exchange_rejects_a_fixed_face_for_the_same_substrate(tmp_path):
    from examples.tumor_biology.model import tissue

    model = yaml.safe_load(tissue().to_yaml())
    substrates = model["microenvironment_setup"]["substrates"]
    glucose = next(substrate for substrate in substrates if substrate["name"] == "glucose")
    glucose["Dirichlet_options"] = [{"ID": "ymin", "enabled": True, "value": 0}]
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(model, sort_keys=False))
    result = validate("--validate", path)
    assert result.returncode == 1
    assert "Vessel exchange overlaps a fixed face for the same substrate" in result.stderr


def test_protein_synthesis_rejects_invalid_native_configuration(tmp_path):
    data = yaml.safe_load((ROOT / "examples/flat_well/mechanistic.yaml").read_text())
    p = data["cell_definitions"][0]["phenotype"]
    p["intracellular_chemistry"] = {"species": [
        {"name": "aa"}, {"name": "P"}, {"name": "ATP", "inventory": {"carrier": 1}},
        {"name": "ADP", "inventory": {"carrier": 1}}]}
    protein = dict(name="P", synthesis_fmol_per_min=1, residues_per_protein=2, energy_per_protein=3)
    program = dict(reference_volume_um3=1000, size_basis="total", capacity_fmol_residues_per_min=2,
                   amino_acid_pool="aa", energy_pool="ATP", spent_energy_pool="ADP", proteins=[protein])
    path = tmp_path / "synthesis.yaml"
    p["protein_synthesis"] = program
    path.write_text(yaml.safe_dump(data))
    result = validate("--validate", path)
    assert result.returncode == 0, result.stderr
    for invalid in (
        dict(proteins=[protein, protein]),
        dict(proteins=[dict(protein, half_life_min=1, recycling_fraction=1.1)]),
        dict(proteins=[dict(protein, immature_pool="P")]),
        dict(proteins=[dict(protein, phase=100)]),
        dict(proteins=[dict(protein, translation_activity=dict(
            on_rate_per_min=0, off_rate_per_min=1, initial="on", daughter="inherit"))]),
        dict(proteins=[dict(protein, translation_activity=dict(
            on_rate_per_min=1, off_rate_per_min=1, initial="on", daughter="split"))]),
        dict(expression_capacities=[dict(name="bad", targets=["P"], log_sigma=0.2, rho=1.01)]),
        dict(expression_capacities=[
            dict(name="one", targets=["P"], log_sigma=0.2, rho=0),
            dict(name="two", targets=["P"], log_sigma=0.2, rho=0),
        ]),
        dict(energy_pool="ADP"), dict(amino_acid_pool="missing"),
        dict(capacity_regulators=[dict(source="maintenance_shortfall", units="none", half=1, hill=1, effect="inhibit")]),
    ):
        p["protein_synthesis"] = {**program, **invalid}
        path.write_text(yaml.safe_dump(data))
        assert validate("--validate", path).returncode == 1, invalid


@pytest.mark.parametrize("compound", ["gemcitabine", "palbociclib"])
def test_full_protein_well_uses_supported_native_inputs(tmp_path, compound):
    from examples.flat_well.protein_study import paired_study

    case = next(paired_study(compound).resolve())
    model = tmp_path / "protein-well.yaml"
    model.write_text(case.model.to_yaml())
    result = validate("--validate", model)
    assert result.returncode == 0, result.stderr


def test_native_recovery_components_validate_species_and_rates(tmp_path):
    study = WellStudy.from_yaml(STUDY)
    for component in ("caspase-turnover", "dormant-origins"):
        study = study.with_profile(PROFILES / "components" / (component + ".yaml"))
    data = yaml.safe_load(next(study.resolve()).model.to_yaml())
    path = tmp_path / "recovery.yaml"
    path.write_text(yaml.safe_dump(data))
    assert validate("--validate", path).returncode == 0
    network = data["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
    apoptosis = network["intrinsic_apoptosis"]
    timer = apoptosis["caspase9_timer"]
    dormant = network["replication"]["forks"]["dormant_origins"]
    for node, key, invalid in (
        (apoptosis, "apaf_subunits", 5), (timer, "released9", "pro9"),
        (timer, "released9", "active3"), (timer, "release_per_min", 0),
        (dormant, "kinase", "missing"), (dormant, "sites_per_stalled_fork", -1),
        (dormant, "firing_per_mM_min", 0),
    ):
        previous, node[key] = node[key], invalid
        path.write_text(yaml.safe_dump(data))
        assert validate("--validate", path).returncode == 1, key
        node[key] = previous


def test_native_origin_loading_requires_balanced_pools_and_valid_capacity(tmp_path):
    from examples.flat_well.gross_study import gross_study

    (tmp_path / "concentrations.csv").write_text("Gemcitabine,0,30\n")
    study = gross_study(tmp_path, replication_control=True, bax_traffic=True)
    data = yaml.safe_load(next(study.resolve()).model.to_yaml())
    path = tmp_path / "origins.yaml"
    path.write_text(yaml.safe_dump(data))
    assert validate("--validate", path).returncode == 0
    chemistry = data["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
    forks = chemistry["replication"]["forks"]
    loading = forks["origin_licensing"]
    reaction = next(r for r in chemistry["reactions"] if r["name"] == "load_MCM")
    chemistry["species"].append({"name": "dATP"})
    forks["additional_nucleotides_per_bp"] = {"dATP": 0.59}
    recovery = {"source": "species", "name": "dATP", "half": 0.1, "units": "mM",
                "effect": "activate", "hill": 1}
    forks["restart_regulators"] = [recovery]
    forks["collapse_regulators"] = []
    path.write_text(yaml.safe_dump(data))
    assert validate("--validate", path).returncode == 0
    for node, key, invalid in (
        (forks, "restart_per_min", 0),
        (forks, "restart_regulators", [dict(recovery, name="unknown")]),
        (forks, "collapse_regulators", [recovery]),
        *((forks, "additional_nucleotides_per_bp", bad) for bad in (
            {"dATP": 0}, {"dATP": 2}, {"dATP": -1}, {"unknown": 1}, {"dCTP": 1}, {"dFdCTP": 1}, {"parent": 1},
        )),
        (loading, "free_helicase", "ATP"), (loading, "loaded_helicase", "MCM"),
        (loading, "helicases_per_origin", 0), (loading, "minimum_loaded_origins", 50001),
        (forks, "initial_fired_origins", 1), (forks, "max_concurrent_forks", 1),
        (reaction, "phase", 1), (chemistry["intrinsic_apoptosis"], "pore_counting", "invalid"),
    ):
        previous, node[key] = node[key], invalid
        path.write_text(yaml.safe_dump(data))
        assert validate("--validate", path).returncode == 1, key
        node[key] = previous


@pytest.mark.parametrize(("species", "rule", "reactions", "error"), [
    ([{"name": "A", "initial_fmol": 0.0002}],
     {"name": "count", "pools": ["A"], "mode": "binomial"}, [], "integral initial molecule count"),
    ([{"name": "A", "initial_fmol": 1 / 602_214_076}, {"name": "B"}],
     {"name": "count", "pools": ["A"], "mode": "binomial"},
     [{"name": "consume", "law": "first_order", "driver": "A", "rate": 1,
       "reactants": {"A": 1}, "products": {"B": 1}}], "without continuous reactions"),
    ([{"name": "A"}], {"name": "empirical", "pools": ["A"], "mode": "empirical",
                          "shares": [{"A": -0.1}]}, [], "Invalid empirical daughter share"),
])
def test_native_division_partition_rejects_unsupported_count_inputs(tmp_path, species, rule, reactions, error):
    data = yaml.safe_load((ROOT / "examples/flat_well/mechanistic.yaml").read_text())
    phenotype = data["cell_definitions"][0]["phenotype"]
    phenotype.pop("metabolism", None)
    phenotype.pop("protein_synthesis", None)
    phenotype["intracellular_chemistry"] = {
        "species": species, "reactions": reactions, "division_partition": [rule],
    }
    path = tmp_path / "invalid-division-partition.yaml"
    path.write_text(yaml.safe_dump(data))
    result = validate("--validate", path)
    assert result.returncode == 1 and error in result.stderr


def test_native_csv_counted_pool_override_requires_integral_molecules(tmp_path):
    data = yaml.safe_load((ROOT / "examples/flat_well/mechanistic.yaml").read_text())
    phenotype = data["cell_definitions"][0]["phenotype"]
    phenotype.pop("metabolism", None)
    phenotype.pop("protein_synthesis", None)
    phenotype["intracellular_chemistry"] = {
        "species": [{"name": "A", "initial_fmol": 1 / 602_214_076}],
        "division_partition": [{"name": "count", "pools": ["A"], "mode": "binomial"}],
    }
    data["initial_conditions"]["cell_positions"] = {
        "type": "csv", "enabled": True, "folder": str(tmp_path), "filename": "count.csv",
    }
    model_path = tmp_path / "counted.yaml"
    model_path.write_text(yaml.safe_dump(data))
    positions = tmp_path / "count.csv"
    positions.write_text(f"x,y,z,type,pool_fmol.A\n0,0,0,cancer,{2 / 602_214_076:.17g}\n")
    result = validate("--validate", model_path)
    assert result.returncode == 0, result.stderr
    positions.write_text(f"x,y,z,type,pool_fmol.A\n0,0,0,cancer,{1.5 / 602_214_076:.17g}\n")
    result = validate("--validate", model_path)
    assert result.returncode == 1
    assert "Measured binomial pool requires an integral" in result.stderr


def test_native_tile_plating(tmp_path):
    from examples.flat_well.gross_tile import diagnostic_tile

    (tmp_path / "concentrations.csv").write_text("Gemcitabine,0,30\n")
    tile = diagnostic_tile(tmp_path, tmp_path / "plating.csv", cells=8, seed=17,
                           wells=["R1-T2"], execute_sites=4)
    path = tmp_path / "tile.yaml"
    path.write_text(next(tile.resolve()).model.to_yaml())
    result = validate("--validate", path)
    assert result.returncode == 0, result.stderr


def test_measured_volume_rejects_a_second_writer(tmp_path):
    config = yaml.load(SOURCE.read_text(), Loader=yaml.BaseLoader)
    cells = tmp_path / "cells.csv"
    cells.write_text("x,y,z,type,volume\n30,30,0,tumor,1500\n")
    config["initial_conditions"]["cell_positions"].update(enabled="true", folder=str(tmp_path), filename=cells.name)
    config["cell_definitions"][0]["initial_parameter_distributions"] = {
        "distributions": [dict(behavior="volume", type="Uniform", min=1000, max=2000, check_base=False)]}
    path = tmp_path / "collision.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    result = validate("--validate", path)
    assert result.returncode == 1
    assert "Multiple writers" in result.stderr


@pytest.mark.parametrize("challenge", ["bax", "transcript", "restored", "withdrawn", "capture", "enzyme_history", "stress_response"])
def test_matched_heterogeneity_recipes_validate_as_native_inputs(tmp_path, challenge):
    from examples.flat_well.variation import comparison

    (tmp_path / "concentrations.csv").write_text("Gemcitabine,0,0.25,1,2.5,5,10,30,100\n")
    studies = dict(comparison(tmp_path, STUDY.parent / "variation_plate.csv", tmp_path, challenge, seeds=(17,)))
    vehicle, drug = studies["lognormal-empirical"].resolve()
    assert vehicle.plating_sha256 == drug.plating_sha256
    for case in (vehicle, drug):
        path = tmp_path / f"{case.well.name}.yaml"
        path.write_text(case.model.to_yaml())
        result = validate("--validate", path)
        assert result.returncode == 0, result.stderr


def test_neighborhood_recipe_validates_as_native_input(tmp_path):
    from physicell.study_profiles import read_input

    from examples.flat_well.neighborhood import NeighborhoodControl, build_study, write_plating

    config = STUDY.parent / "neighborhood.yaml"
    positions = write_plating(STUDY.parent / "study_cells.csv", tmp_path / "plate.csv",
                              cells=64, side_um=200, position_assignment="fixed")
    control = NeighborhoodControl("resolved", 1, 100, "fixed", "enabled")
    study = build_study(WellStudy.from_yaml(STUDY), config, read_input(config), control, positions, cells=64)
    path = tmp_path / "neighborhood.yaml"
    path.write_text(next(study.resolve()).model.to_yaml())
    result = validate("--validate", path)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("value, valid", [(True, False), (1.9, False), (0, False), (1025, False), (1, True), (1024, True)])
def test_native_chemistry_clock(tmp_path, value, valid):
    model = yaml.safe_load((STUDY.parent / "mechanistic.yaml").read_text())
    model["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]["substeps"] = value
    path = tmp_path / "clock.yaml"
    path.write_text(yaml.safe_dump(model))
    result = validate("--validate", path)
    assert result.returncode == (0 if valid else 1), result.stderr


@pytest.mark.parametrize("defect", ["unknown_signal", "duplicate_yield", "bad_energy", "invalid_carrier",
                                     "extension_count", "unknown_enzyme", "ambiguous_damage",
                                     "handoff", "bad_km", "double_weight", "replicase_pool",
                                     "pore_fraction", "pore_sink", "pore_reverse"])
def test_damage_response_rejects_invalid_native_input(tmp_path, defect):
    from examples.flat_well.variation import comparison

    (tmp_path / "concentrations.csv").write_text("Gemcitabine,0,0.25,1,2.5,5,10,30,100\n")
    base = STUDY.parent
    study = dict(comparison(tmp_path, base / "variation_plate.csv", tmp_path, "response",
                            config=base / "damage-response.yaml", seeds=(17,)))["lognormal-empirical"]
    model = yaml.safe_load(next(study.resolve()).model.to_yaml())
    phenotype = model["cell_definitions"][0]["phenotype"]
    network = phenotype["intracellular_chemistry"]
    forks = network["replication"]["forks"]
    breaks, oxidative = network["lesion_classes"]
    if defect == "unknown_signal":
        next(r for r in network["reactions"] if r["name"] == "sense_breaks")["regulators"][0]["name"] = "absent"
    elif defect == "duplicate_yield":
        oxidative["lesions_per_cleavage"] = 1
    elif defect == "bad_energy":
        breaks["repair_routes"][0]["spent_energy_pool"] = "dCTP"
    elif defect == "invalid_carrier":
        next(m for m in phenotype["metabolism"]["membrane"] if "carrier" in m)["carrier"]["half_mM"] = 0
    elif defect == "extension_count":
        forks["termination"]["extension_nt"] = 1.5
    elif defect == "unknown_enzyme":
        forks["cleavage"]["nuclease"] = "missing"
    elif defect.startswith("pore_"):
        network["intrinsic_apoptosis"]["pore_counting"] = "stochastic"
        if defect == "pore_fraction":
            next(s for s in network["species"] if s["name"] == "BAX_pore")["initial_fmol"] = 0.5 / 602214076
        elif defect == "pore_sink":
            network["reactions"] = [r for r in network["reactions"] if r["name"] != "disassemble_pore"]
        else:
            next(r for r in network["reactions"] if r["name"] == "disassemble_pore")["products"] = {"BAX": 4}
    elif defect == "handoff":
        forks["tolerance"]["handoff_per_mM_min"] = 0
    elif defect in {"bad_km", "double_weight", "replicase_pool"}:
        forks["polymerase"] = dict(enzyme="POLH" if defect == "replicase_pool" else "RNR",
                                   analog_km_mM=0 if defect == "bad_km" else 0.1, nucleotide_km_mM=0.01,
                                   nucleotide_kcat_per_min=100, analog_kcat_per_min=50)
        if defect == "double_weight":
            network["replication"]["analog_weight"] = 0.1
    elif defect == "ambiguous_damage":
        network["dna_damage"] = {"lesions_per_min": 1}
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(model))
    assert validate("--validate", path).returncode != 0
