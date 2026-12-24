"""Check that stress cases exercise the production update and its consumers."""

import numpy as np
import pytest
from physicell import Snapshot
from physicell.experiments import StudySet, readouts
from physicell.study_profiles import read_input
from physicell.well_observations import read_rows
from resident_cases import ROOT, launch
from well_workloads import RECIPE, generate

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("case", ["active", "chain", "mixed", "shared", "mechanics", "off"])
def test_workload(tmp_path, case):
    recipe = read_input(RECIPE)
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
    from dataclasses import replace

    suite = StudySet.from_yaml(ROOT / "examples/flat_well/study.yaml#controls")
    subset = replace(suite, arms={k: suite.arms[k] for k in ("closed", "no_activation", "full")})
    subset.run(tmp_path / "controls", executable=ROOT / "project_gpu", backend="test", revision="test",
               capacity=64, diagnostic=True)
    folder = tmp_path / "controls"
    results = list(readouts(folder / "comparison.json", time_min=120,
                            quantities=["membrane_drug", "chemical_pool_dFdCTP"]))
    for name in subset.arms:
        rows = {r["well"]: r for r in results if r["case"] == name}
        treated = rows["exposure"]
        vehicle = read_rows(folder / name / rows["vehicle"]["path"] / "bath.csv")
        assert max(float(r["cellular_fmol"]) for r in vehicle) == 0
        ledger = read_rows(folder / name / treated["path"] / "bath.csv")
        assert max(abs(float(r["residual_fmol"])) for r in ledger) < 1e-5
        assert (treated["membrane_drug_fmol"] > 0) == (name != "closed")
        assert (treated["chemical_pool_dFdCTP_fmol"] > 0) == (name == "full")


def test_two_input_rescue_and_second_compound(tmp_path):
    from physicell.experiments import Comparison, interaction, readouts

    suite = Comparison.from_yaml(ROOT / "examples/flat_well/study.yaml#entry-interaction")
    options = dict(executable=ROOT / "project_gpu", backend="test", revision="test", capacity=64, diagnostic=True)
    result = suite.run(tmp_path / "rescue", **options)
    active = "chemical_pool_dFdCTP"
    rows = list(readouts(result, time_min=120, quantities=[active]))
    effects = list(interaction(rows, metric=active + "_fmol", first="entry", second="activation",
                               both="entry__activation"))
    assert all(row[active + "_fmol"] == 0 for row in rows if row["case"] != "entry__activation")
    assert {row["well"]: row["interaction"] > 0 for row in effects} == {"vehicle": False, "exposure": True}
    assert all(not row["available"] for row in readouts(result, time_min=121))
    source = Comparison.from_yaml(ROOT / "examples/flat_well/study.yaml#entry-comparison")
    second = StudySet.from_yaml(ROOT / "examples/flat_well/study.yaml#controls").arm("palbociclib")
    comparison = Comparison(second, {"reference": {}, "closed": source.cases["closed"]})
    result = comparison.run(tmp_path / "second", **options)
    bound = "chemical_pool_inhibited_D_CDK"
    values = {row["case"]: row[bound + "_fmol"] for row in readouts(result, time_min=120, quantities=[bound])
              if row["well"] == "exposure"}
    assert values["reference"] > values["closed"] == 0
