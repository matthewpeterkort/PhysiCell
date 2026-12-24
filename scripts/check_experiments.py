"""Check tracked experiments and their builders without running simulations."""

import ast
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
YAML = {".yaml", ".yml"}
STUDY_NAMES = {"experiment", "study"}
WORK_DIRS = {"calibration", "runs", "results", "sweeps"}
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
    "edge_propulsion_fraction",
    "edge_drag_ratio", "crowded_drag_ratio", "area_tension_pN_per_um",
    "area_modulus_pN_per_um3", "perimeter_modulus_pN_per_um", "normal_drag_pN_min_per_um",
    "drag_pN_min_per_um", "contractile_strain", "bundled_fraction", "migration_reference_area_um2",
}


def _settings(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if isinstance(key, ast.Constant):
                    yield key.value, value
        elif isinstance(node, ast.Call):
            name = getattr(node.func, "attr", getattr(node.func, "id", None))
            if name in {"dict", "update", "replace", "setdefault", "get"}:
                for keyword in node.keywords:
                    yield keyword.arg, keyword.value
                if name in {"get", "setdefault"} and len(node.args) == 2 and isinstance(node.args[0], ast.Constant):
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


def hardcoded_inputs(path, source):
    for key, value in _settings(ast.parse(source, filename=str(path))):
        if isinstance(key, str) and (key in INPUTS or key.endswith(("_per_min", "_per_mM_min", "_km_mM"))):
            if _fixed_number(value):
                yield f"{path}:{value.lineno}: move {key}={ast.unparse(value)} into the experiment config"


def layout_errors(paths):
    configs = defaultdict(list)
    for path in paths:
        if path.suffix in YAML:
            if path.parts[0] == "tests" and not path.is_relative_to("tests/fixtures"):
                yield (f"{path}: share native and Python inputs under tests/fixtures/. "
                       "Add well cases to tests/fixtures/wells/experiment.yaml as named records")
            configs[path.parent].append(path)
    for folder, files in configs.items():
        if len(files) > 1:
            names = ", ".join(sorted(file.name for file in files))
            yield f"{folder}: combine {names} as named records in experiment.yaml, or separate independent studies"
    studies = {folder: file for folder, files in configs.items() for file in files if file.stem in STUDY_NAMES}
    for path in paths:
        for parent in path.parents:
            if parent not in studies:
                continue
            if WORK_DIRS.intersection(path.relative_to(parent).parts[:-1]):
                yield f"{path}: keep search scripts and generated runs under ignored build/ and use Git for old inputs"
                break
            if path.suffix in YAML and path.parent != parent and path.stem not in STUDY_NAMES | {"model"}:
                yield f"{path}: put the named variant in {studies[parent]} or give an independent study its own experiment.yaml"
                break


def main():
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "examples", "tests", "python/physicell", "scripts"], cwd=ROOT)
    paths = [Path(name) for name in tracked.decode().split("\0") if name and (ROOT / name).is_file()]
    issues = list(layout_errors([p for p in paths if p.parts[0] in {"examples", "tests"}]))
    for path in paths:
        if path.suffix == ".py" and path.parts[0] != "tests":
            issues.extend(hardcoded_inputs(path, (ROOT / path).read_text(encoding="utf-8")))
    if issues:
        sys.exit("\n".join(issues))


if __name__ == "__main__":
    main()
