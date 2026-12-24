"""CI contracts for source dependencies and independently authored well profiles."""

import ast
import csv
import re
import sys
from pathlib import Path

import pytest
import yaml
from physicell.composition.package import split_study
from physicell.study import WellStudy
from physicell.study_profiles import read_input
from well_workloads import CASES, generate

from scripts.check_boundaries import includes, source_errors, violations

ROOT = Path(__file__).resolve().parents[3]
PRIMITIVE = "simulation/primitives/regulation/response.h"
STORAGE = "simulation/intracellular/state/resident.h"


def test_include_direction(tmp_path):
    def graph(leaf):
        for name, text in {
            PRIMITIVE: leaf,
            "simulation/precision.h": "#include <limits>",
            "simulation/primitives/helper.h": f'#include "{STORAGE}"' if "helper.h" in leaf else "",
            STORAGE: "",
            "simulation/population/advance.cpp": f'#include "{PRIMITIVE}"',
        }.items():
            path = tmp_path / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(text)
        return includes(tmp_path)

    valid = graph('#include "simulation/precision.h"')
    assert not list(violations(valid, {}))
    for include in (f'"{STORAGE}"', '"../../intracellular/state/resident.h"', '<simulation/primitives/helper.h>'):
        issues = list(violations(graph(f"#include {include}"), {}))
        assert any(f"{PRIMITIVE}:1" in issue and STORAGE in issue for issue in issues)
    assert any("cycle" in issue for issue in violations(graph(f'#include "{PRIMITIVE}"'), {}))
    assert any("unused" in issue for issue in violations(valid, {("x", "y"): "test"}))
    with pytest.raises(ValueError, match="Kokkos_Core"):
        graph("#include <Kokkos_Core.hpp>")


def test_field_api_cannot_depend_on_cell_biology():
    graph = {"simulation/field/device.h": {"simulation/field/device/mesh/fiber.h": 7},
             "simulation/field/device/mesh/fiber.h": {"simulation/cell/fate/cycle/growth.h": 3}, "simulation/cell/fate/cycle/growth.h": {}}
    assert any("simulation/field/device.h:7" in error and "field code" in error for error in violations(graph))


def test_mechanism_records_cannot_reimport_the_composed_profile():
    fields = (("simulation/cell/replication/forks/parameters.h", "simulation/intracellular/device/profile.h"),
              ("simulation/cell/model/fate/apoptosis.h", "simulation/intracellular/model/network.h"))
    for owner, parent in fields:
        assert any("composed" in error for error in violations({owner: {parent: 1}, parent: {}}))


@pytest.mark.parametrize(("owner", "target", "message"), (
    ("simulation/intracellular/model/network.h", "simulation/intracellular/input/read.h", "model declarations"),
    ("simulation/intracellular/device/reaction.h", STORAGE, "local mechanisms"),
    ("simulation/mechanics/contact/forces.h", "simulation/mechanics/population/contacts/pair_geometry.h", "local mechanisms"),
    ("simulation/cell/rules/evaluate.h", "simulation/cell/rules/setup/pack.h", "local mechanisms"),
    ("simulation/cell/metabolism/oxidation.h", "simulation/cell/metabolism/setup/pack.h", "local mechanisms"),
    (STORAGE, "simulation/intracellular/setup/layout.h", "resident storage"),
    ("simulation/field/device.h", "simulation/mechanics/motion/movement.h", "field code"),
))
def test_mechanism_boundaries_survive_colocation(owner, target, message):
    bridge = "simulation/precision.h"
    graph = {owner: {bridge: 1}, bridge: {target: 2}, target: {}}
    assert any(message in issue and f"{owner}:1" in issue and target in issue for issue in violations(graph))


@pytest.mark.parametrize("backend", ("cuda", "sycl"))
def test_make_must_register_nested_sources_once(backend):
    host = ["src/simulation/intracellular/input/read_network.cpp", "src/simulation/intracellular/setup/pack_network.cpp",
            "src/simulation/mechanics/input/read.cpp", "src/simulation/field/setup/pack.cpp",
            "src/simulation/field/host/mesh.cpp", "src/simulation/population/setup/population.cpp",
            "src/simulation/cell/metabolism/setup/pack.cpp", "src/simulation/cell/rules/setup/pack.cpp"]
    device = ["src/simulation/intracellular/population/advance.cpp", "src/simulation/mechanics/population/advance.cpp",
              "src/simulation/field/device/diffusion/advance.cpp", "src/simulation/population/timestep.cpp",
              f"src/gpu/{backend}/context.cpp"]
    other = f"src/gpu/{'sycl' if backend == 'cuda' else 'cuda'}/context.cpp"
    graph = {source.removeprefix("src/"): {} for source in (*host, *device, other)}
    assert not list(source_errors(graph, host, device, backend))
    for sources in ([], host * 2, host + [other]):
        assert list(source_errors(graph, sources, device, backend))
    assert list(source_errors(graph, device, host, backend))


def test_every_well_control_has_a_resolvable_test():
    with (ROOT / "tests/fixtures/wells/coverage.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    expected = {f"well.{prefix}{i}" for prefix, count in zip("PBCO", (4, 6, 7, 2), strict=True)
                for i in range(1, count + 1)}
    assert {r["id"] for r in rows} == expected
    assert len({(row["id"], row["control"]) for row in rows}) == len(rows)
    for row in rows:
        assert row["control"] and row["observable"]
        assert row["status"] in {"verified", "reduced", "unsupported", "untested"}
        path, test = row["test"].split("::")
        tree = ast.parse((ROOT / "tests/python/integration" / path).read_text())
        assert test.startswith("test_") and any(isinstance(n, ast.FunctionDef) and n.name == test
                                               for n in tree.body), row


@pytest.mark.parametrize("case", CASES)
def test_reproducible_workload_inputs(tmp_path, case):
    path = generate(tmp_path, case, 8)
    expected = path.read_bytes(), (tmp_path / "cells.csv").read_bytes()
    generate(tmp_path, case, 8)
    assert (path.read_bytes(), (tmp_path / "cells.csv").read_bytes()) == expected
    definitions = read_input(path)["cell_definitions"]
    chemistry = definitions[-1]["phenotype"].get("intracellular_chemistry")
    if case == "off":
        assert chemistry is None
        return
    assert len(chemistry["reactions"]) == 8
    assert chemistry["reactions"][-1]["products"] == {"output7": "1"}


def render(study):
    result = {}
    for case in study.resolve():
        case.model.validate()
        result[case.key] = case.model.to_yaml()
    return result


def oxygen_row(model):
    substrates = model["microenvironment_setup"]["substrates"]
    return next(s["physical_parameter_set"] for s in substrates if s["name"] == "oxygen")


def test_split_pilot_replacements_and_disabling(tmp_path, monkeypatch):
    root = tmp_path / "pilot"
    root.mkdir()
    study = WellStudy.from_yaml(ROOT / "examples/flat_well/profiles/pilot/experiment.yaml#gemcitabine")
    baseline = WellStudy.from_yaml(study.write_yaml(root / "study.yaml"))
    reference = render(baseline)
    assert len(reference) == 2
    entry = split_study(root / "study.yaml")
    manifest = read_input(entry)
    with pytest.raises(FileExistsError):
        split_study(root / "study.yaml")

    def save(name, doc):
        path = root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(yaml.safe_dump(doc, sort_keys=False))
        return name

    monkeypatch.chdir(tmp_path)
    assert render(WellStudy.from_yaml(entry)) == reference
    name, = (item for item in manifest["additional_profiles"] if item.endswith("-oxygen-in-medium.yaml"))
    oxygen = read_input(root / name)
    target, = oxygen["replaces"]
    manifest["additional_profiles"].remove(name)
    base = WellStudy.from_yaml(root / save("base.yaml", manifest))
    without = render(base)
    assert without.keys() == reference.keys()
    replacement = oxygen_row(oxygen["settings"])["diffusion_coefficient"]
    for key, text in without.items():
        original = yaml.safe_load(text)
        resolved = yaml.safe_load(reference[key])
        assert float(oxygen_row(original)["diffusion_coefficient"]) != replacement
        oxygen_row(original)["diffusion_coefficient"] = str(replacement)
        assert original == resolved
    assert render(base.with_profile(root / name)) == reference
    monkeypatch.setattr("subprocess.run", lambda *a, **kw: pytest.fail("launched before validation"))
    for replaces, error in (([], target), (["/wrong/path"], target), ([target, "/unused"], "Unused")):
        save(name, dict(oxygen, replaces=replaces))
        for study in (base.with_profile(root / name), WellStudy.from_yaml(entry)):
            with pytest.raises(ValueError, match=re.escape(error)):
                study.run(tmp_path / "invalid", executable=sys.executable, backend="test",
                          revision="test", capacity=128)


def test_explicit_replacement_cannot_change_parameter_units(tmp_path):
    example = ROOT / "examples/flat_well"
    study = WellStudy.from_yaml(example / "study.yaml")
    profile = read_input(example / "study.yaml")["condition"]
    influx = profile["parameters"]["influx"]
    profile.update(name="override", parameters={"influx": influx}, replaces=["parameters/influx"])
    path = tmp_path / "override.yaml"
    influx["values"] = [0]
    path.write_text(yaml.safe_dump(profile))
    assert all(case.coverage["resolved"]["influx"] == 0 for case in study.with_profile(path).resolve())
    influx["units"] = "nM"
    path.write_text(yaml.safe_dump(profile))
    with pytest.raises(ValueError, match="influx.*matching units"):
        list(study.with_profile(path).resolve())


@pytest.mark.parametrize(("owner", "limit"), [("simulation/new.h", 20), ("simulation/population/state.h", 31)])
def test_direct_header_dependencies(tmp_path, owner, limit):
    header = tmp_path / owner
    header.parent.mkdir(parents=True)
    dependencies = [tmp_path / f"dep{i}.h" for i in range(limit + 1)]
    for path in dependencies:
        path.touch()
    dependencies[0].write_text(f'#include "{dependencies[-1].name}"')
    direct = "".join(f'#include "{path.name}"\n' for path in dependencies[:-1])
    header.write_text(direct + '#include "dep0.h"\n#include <vector>\n')
    assert not list(violations(includes(tmp_path)))
    header.write_text(direct + f'#include "{dependencies[-1].name}"')
    assert list(violations(includes(tmp_path))) == [f"{owner}: {limit + 1} direct project includes (limit {limit})"]
    header.rename(header.with_suffix(".cpp"))
    assert not list(violations(includes(tmp_path)))
