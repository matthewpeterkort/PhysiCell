"""Check tracked experiments and their builders without running simulations."""

import ast
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
YAML = {".yaml", ".yml"}
STUDY_NAMES = {"experiment", "study"}
WORK_DIRS = {"calibration", "runs", "results", "sweeps"}
EXAMPLE_SCRIPTS = {
    Path("examples/epithelial_mechanics/mdck_islands/experiment.py"),
    Path("examples/glioblastoma/glioblastoma.ipynb"),
    Path("examples/glioblastoma/pbt025.py"),
    Path("examples/glioblastoma/prepare.py"),
    Path("examples/glioblastoma/summarize.py"),
    Path("examples/glioblastoma/view.py"),
    Path("examples/metabolism/glucose_report.py"),
    Path("examples/scratch_assay/experiment.py"),
    Path("examples/tumor_biology/model.py"),
    Path("examples/tumor_immune_extended/prepare.py"),
}


def example_script_errors(paths):
    scripts = {p for p in paths if p.parts[0] == "examples" and p.suffix.lower() in {".py", ".ipynb", ".pyx"}}
    for path in sorted(scripts - EXAMPLE_SCRIPTS):
        yield f"{path}: express the experiment as a config such as experiment.yaml"
    for path in sorted(EXAMPLE_SCRIPTS - scripts):
        yield f"{path}: remove the obsolete entry from EXAMPLE_SCRIPTS"


def _numeric(field):
    return (field.get("type") in {"number", "integer"}
            or field.get("$ref", "").endswith(("/numberInput", "/integerInput"))
            or any(_numeric(choice) for choice in field.get("anyOf", [])))


def _study_fields():
    inputs = {"rate", "half", "hill", "kin", "kout", "permeability", "strength", "threshold",
              "mean_strain", "weak_relative_strain", "strong_fraction", "preferred_speed_um_min",
              "persistence_min", "bundled_fraction", "migration_reference_area_um2"}
    constructors = set()
    for path in (ROOT / "python/physicell/schemas").glob("*-v1.schema.json"):
        for name, record in json.loads(path.read_text(encoding="utf-8"))["definitions"].items():
            public = record.get("x-python-type", name)
            if not public[0].isupper():
                continue
            constructors.add(public)
            inputs.update(key for key, field in record.get("properties", {}).items()
                          if "_" in key and _numeric(field))
    return inputs, constructors


INPUTS, CONSTRUCTORS = _study_fields()


def _settings(tree, constructors):
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if isinstance(key, ast.Constant):
                    yield key.value, value
        elif isinstance(node, ast.Call):
            name = getattr(node.func, "attr", getattr(node.func, "id", None))
            if name in {"dict", "update", "replace", "setdefault", "get"} or name in constructors:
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
        if isinstance(value.value, str):
            try:
                return float(value.value) != 0
            except ValueError:
                return False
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


def hardcoded_inputs(path, source, *, standalone=False):
    for key, value in _settings(ast.parse(source, filename=str(path)), () if standalone else CONSTRUCTORS):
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
    paths = [Path(name) for name in tracked.decode().split("\0") if name]
    issues = list(example_script_errors(paths))
    paths = [p for p in paths if (ROOT / p).is_file()]
    issues.extend(layout_errors([p for p in paths if p.parts[0] in {"examples", "tests"}]))
    configured = {p.parent for p in paths if p.suffix in YAML}
    for path in paths:
        if path.suffix == ".py" and path.parts[0] != "tests":
            # In a standalone Python example the constructor itself is the editable input.
            standalone = path.parts[0] == "examples" and configured.isdisjoint(path.parents)
            source = (ROOT / path).read_text(encoding="utf-8")
            issues.extend(hardcoded_inputs(path, source, standalone=standalone))
    if issues:
        sys.exit("\n".join(issues))


if __name__ == "__main__":
    main()
