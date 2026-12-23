"""Check that stress cases exercise the production update and its consumers."""

import numpy as np
import pytest
from physicell import Snapshot
from physicell.study import WellStudy
from resident_cases import ROOT, launch
from well_workloads import RECIPE, generate

from examples.flat_well.study_controls import perturbation, summarize

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("case", ["active", "chain", "mixed", "shared", "mechanics", "off"])
def test_workload(tmp_path, case):
    import yaml

    recipe = yaml.safe_load(RECIPE.read_text())
    count = 1 if case in ("mechanics", "off") else 256
    path = generate(tmp_path, case, count, seed_last=case == "chain")
    out = tmp_path / "out"
    cells = recipe["side"] ** 2
    result = launch(ROOT / "project_gpu", path, "--run-dir", out, "--capacity", str(4 * cells),
                    "--snapshots", "on", "--snapshot-format", "compact", timeout=120)
    assert result.returncode == 0, result.stderr + result.stdout
    first = Snapshot(out / "initial.json")
    last = Snapshot(out / "final.json")
    assert first.cell_count == cells
    if case == "mechanics":
        assert last.cell_count > cells
        assert last.cell_column("chemical_pool_output0").sum() > 0
        assert last.cell_column("membrane_contacts").sum() > 0
        assert not np.array_equal(first.cell_column("position"), last.cell_column("position")[:cells])
        return
    assert last.cell_count == cells
    if case == "off":
        return
    product = f"chemical_pool_output{count-1}"
    terminal = last.cell_column(product)
    if case == "mixed":
        assert np.count_nonzero(terminal > 0) == 1
        return
    assert np.all(terminal > 0)
    total = np.zeros(cells)
    for i in range(1 if case == "shared" else count):
        total += last.cell_column(f"chemical_pool_input{i}")
    for i in range(count - 1 if case == "chain" else 0, count):
        amounts = last.cell_column(f"chemical_pool_output{i}")
        assert np.all(amounts > 0)
        total += amounts
    expected = recipe["initial_fmol"] * (count if case == "active" else 1)
    np.testing.assert_allclose(total, expected, rtol=2e-5)
    if case == "active":
        frames = [Snapshot(f) for f in sorted(out.glob("output*.json"))]
        series = [frame.cell_column(product).sum() for frame in frames]
        assert len(series) >= 3 and np.all(np.diff(series) > 0)


def test_entry_and_activation_controls(tmp_path):
    baseline = WellStudy.from_yaml(ROOT / "examples/flat_well/study.yaml")
    for name in ("closed", "no_activation", "full"):
        study = perturbation(baseline, name)
        destination = tmp_path / name
        study.run(destination, executable=ROOT / "project_gpu", backend="test", revision="test",
                  capacity=64, diagnostic=True)
        rows = {row["well"]: row for row in summarize(destination, name, study)}
        assert rows["vehicle"]["peak_cellular_fmol"] == 0
        treated = rows["exposure"]
        assert treated["peak_residual_fmol"] < 1e-5
        assert (treated["membrane_drug_fmol"] > 0) == (name != "closed")
        assert (treated["chemical_pool_dFdCTP_fmol"] > 0) == (name == "full")


def test_two_input_rescue_and_second_compound(tmp_path):
    from physicell.experiments import Comparison, interaction, readouts

    suite = Comparison.from_yaml(ROOT / "examples/flat_well/entry-interaction.yaml")
    options = dict(executable=ROOT / "project_gpu", backend="test", revision="test", capacity=64, diagnostic=True)
    result = suite.run(tmp_path / "rescue", **options)
    active = "chemical_pool_dFdCTP"
    rows = list(readouts(result, time_min=120, quantities=[active]))
    effects = list(interaction(rows, metric=active + "_fmol", first="entry", second="activation",
                               both="entry__activation"))
    assert all(row[active + "_fmol"] == 0 for row in rows if row["case"] != "entry__activation")
    assert {row["well"]: row["interaction"] > 0 for row in effects} == {"vehicle": False, "exposure": True}
    assert all(not row["available"] for row in readouts(result, time_min=121))
    source = Comparison.from_yaml(ROOT / "examples/flat_well/entry-comparison.yaml")
    second = perturbation(source.study, "palbociclib")
    comparison = Comparison(second, {"reference": {}, "closed": source.cases["closed"]})
    result = comparison.run(tmp_path / "second", **options)
    bound = "chemical_pool_inhibited_D_CDK"
    values = {row["case"]: row[bound + "_fmol"] for row in readouts(result, time_min=120, quantities=[bound])
              if row["well"] == "exposure"}
    assert values["reference"] > values["closed"] == 0
