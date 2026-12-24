"""Verify that an experiment preserves researchers’ overrides."""

from pathlib import Path

from well_cases import experiment_path

from scripts.check_experiments import EXAMPLE_SCRIPTS, example_script_errors, hardcoded_inputs, layout_errors

ROOT = Path(__file__).resolve().parents[3]


def test_example_scripts_are_limited_to_existing_paths():
    paths = EXAMPLE_SCRIPTS | {Path("examples/new/experiment.yaml"), Path("tests/helper.py")}
    assert not list(example_script_errors(paths))
    for suffix in (".py", ".ipynb", ".pyx"):
        path = Path("examples/new/experiment" + suffix)
        error, = example_script_errors(paths | {path})
        assert str(path) in error and "experiment.yaml" in error


def test_removed_example_script_must_leave_allowlist():
    path = next(iter(EXAMPLE_SCRIPTS))
    error, = example_script_errors(EXAMPLE_SCRIPTS - {path})
    assert str(path) in error and "EXAMPLE_SCRIPTS" in error


def test_experiment_lint_rejects_split_cases_and_hardcoded_inputs():
    folder = Path("examples/well")
    study = folder / "experiment.yaml"
    source = folder / "experiment.py"
    assert not list(layout_errors([study, source, folder / "followup/experiment.yaml"]))
    assert list(layout_errors([study, folder / "pulse.yaml"]))
    assert list(layout_errors([study, folder / "sweeps/run/experiment.yaml"]))
    assert list(layout_errors([Path("tests/python/fixtures/assay.yaml")]))
    assert not list(hardcoded_inputs(source, 'ReactionRegulator(half=config["half"], hill=config["hill"])'))
    assert list(hardcoded_inputs(source, 'ReactionRegulator(half=0.2, hill=config["hill"])'))
    assert list(hardcoded_inputs(source, 'settings.get("radius_um", "32")'))


def test_perturbation_keeps_the_supplied_cell_and_compound_inputs():
    from physicell.experiments import StudySet
    from physicell.study import WellStudy

    study = WellStudy.from_yaml(ROOT / "examples/flat_well/study.yaml")
    chemistry = study.cell.settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
    chemistry["replication"]["forks"]["speed_bp_per_min"] = 725
    drug = study.compound.settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
    next(r for r in drug["reactions"] if r["name"] == "deamination")["rate"] = 0.043

    controls = StudySet.from_yaml(ROOT / "examples/flat_well/study.yaml#controls")
    other = controls.arm("no_incorporation", base=study)
    case = next(other.resolve())
    result = case.model.settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
    assert result["replication"]["forks"]["speed_bp_per_min"] == 725
    assert next(r for r in result["reactions"] if r["name"] == "deamination")["rate"] == 0.043
    assert result["replication"]["analog_weight"] == 0
    assert drug["replication"]["analog_weight"] == 1

    kinetic = study.with_profile(experiment_path("replicase-competition"))
    control = kinetic.with_profile(experiment_path("replicase-incorporation-off"))
    cell = next(control.resolve()).model.get_cell_type("epithelial")
    polymerase = cell.phenotype.intracellular_chemistry.replication.forks.polymerase
    assert polymerase.analog_kcat_per_min == 0
    cell = next(kinetic.resolve()).model.get_cell_type("epithelial")
    original = cell.phenotype.intracellular_chemistry.replication.forks.polymerase
    assert original.analog_kcat_per_min > 0
    assert original.analog_km_mM == polymerase.analog_km_mM
