"""Keep kinetic inputs in editable model profiles, including synthetic assay runners."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
INPUTS = {
    "rate", "max_rate", "half", "half_mM", "hill", "initial_fmol", "half_saturation",
    "half_life_min", "energy_per_protein", "residues_per_protein", "recycling_fraction",
    "kin", "kout", "target_sites", "minimum_loaded_origins", "helicases_per_origin",
    "initial_fired_origins", "max_concurrent_forks", "licensed_origins", "stall_per_analog",
    "template_bp", "nucleotides_per_bp", "daughter_fraction", "lesions_per_collapse",
    "permeability", "maintenance_memory_min", "initial_concentration", "solid_um3_per_fmol_residue",
    "plated_cells", "area_um2", "treatment_min", "end_min",
    "extension_nt", "competitor_half_mM", "lesions_per_cleavage", "energy_per_lesion",
    "followup_min", "viable_generations", "min_gain_fmol",
    "vertical_mobility", "initiation_per_min", "pressure_half", "stroke_um", "speed_um_per_min",
    "half_area_um2", "area_hill", "basal_fraction", "polar_fraction", "aligned_fraction",
    "strong_fraction", "weak_relative_strain", "mean_strain", "preferred_speed_um_min", "persistence_min",
    "edge_propulsion_fraction", "contractile_strain",
    "edge_drag_ratio", "crowded_drag_ratio", "area_tension_pN_per_um",
}


def _settings(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if isinstance(key, ast.Constant):
                    yield key.value, value
        elif isinstance(node, ast.Call):
            # Typed constructors are the public Python configuration API.
            # Check dictionary construction, updates and overrides in builders.
            name = getattr(node.func, "attr", getattr(node.func, "id", None))
            if name in {"dict", "update", "replace", "setdefault"}:
                for keyword in node.keywords:
                    yield keyword.arg, keyword.value
                if name == "setdefault" and len(node.args) == 2 and isinstance(node.args[0], ast.Constant):
                    yield node.args[0].value, node.args[1]
        elif isinstance(node, ast.Assign):
            for key in node.targets:
                if isinstance(key, ast.Subscript) and isinstance(key.slice, ast.Constant):
                    yield key.slice.value, node.value


def _fixed_number(value):
    if isinstance(value, ast.Constant):
        return type(value.value) in (float, int) and value.value != 0
    if isinstance(value, ast.UnaryOp):
        return _fixed_number(value.operand)
    if isinstance(value, ast.BinOp):
        return _fixed_number(value.left) and _fixed_number(value.right)
    if isinstance(value, ast.IfExp):
        return _fixed_number(value.body) or _fixed_number(value.orelse)
    if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id in {"min", "max"}:
        return any(_fixed_number(arg) for arg in value.args)
    return False


def test_study_builders_take_kinetics_from_configuration():
    # An explicit zero is a disabled control. Unit conversions may scale a supplied input.
    failures = []
    for directory in ("python/physicell", "examples", "scripts"):
        for path in sorted((ROOT / directory).rglob("*.py")):
            for key, value in _settings(ast.parse(path.read_text(encoding="utf-8"))):
                if not isinstance(key, str) or not (key in INPUTS or key.endswith(("_per_min", "_per_mM_min", "_km_mM"))):
                    continue
                if _fixed_number(value):
                    failures.append(f"{path.relative_to(ROOT)}:{value.lineno} {key}={ast.unparse(value)}")
    assert not failures, "Move biological inputs to an editable YAML profile or pass them from model config:\n" + (
        "\n".join(failures)
    )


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

    kinetic = study.with_profile(ROOT / "tests/fixtures/wells/experiment.yaml#replicase-competition")
    control = kinetic.with_profile(ROOT / "tests/fixtures/wells/experiment.yaml#replicase-incorporation-off")
    cell = next(control.resolve()).model.get_cell_type("epithelial")
    polymerase = cell.phenotype.intracellular_chemistry.replication.forks.polymerase
    assert polymerase.analog_kcat_per_min == 0
    cell = next(kinetic.resolve()).model.get_cell_type("epithelial")
    original = cell.phenotype.intracellular_chemistry.replication.forks.polymerase
    assert original.analog_kcat_per_min > 0
    assert original.analog_km_mM == polymerase.analog_km_mM
