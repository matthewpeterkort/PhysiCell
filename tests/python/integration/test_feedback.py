"""Exercise shared supply, state feedback and replay through division on the same binary."""

import numpy as np
import pytest
from physicell import Model, Snapshot
from physicell.study_profiles import read_input
from resident_cases import ROOT, launch

BASE = ROOT / "examples/flat_well/feedback"
POOLS = ("A", "A_active", "B", "B_active", "ATP", "ADP")


@pytest.mark.gpu
def test_feedback_and_energy_competition(tmp_path):
    profiles = {part["name"]: part for part in read_input(BASE / "model.yaml")["profiles"]}

    def run(name, modules, *args):
        path = tmp_path / f"{name}.yaml"
        if modules:
            model = Model.from_profiles(profiles["cell"], *(profiles[m] for m in modules), input_root=BASE)
            path.write_text(model.to_yaml())
        else:
            path = tmp_path / "full.yaml"
        out = tmp_path / name
        completed = launch(ROOT / "project_gpu", path, "--capacity", "8", "--run-dir", out,
                           "--snapshots", "on", *args)
        assert completed.returncode == 0, completed.stdout + completed.stderr
        frame = Snapshot(out / "final.json")
        assert frame.cell_count == 2
        values = {k: frame.cell_column("chemical_pool_" + k) for k in POOLS}
        for a, b in (("A", "A_active"), ("B", "B_active"), ("ATP", "ADP")):
            assert float((values[a] + values[b]).sum()) == pytest.approx(1, abs=2e-6)
        return frame, values

    checkpoint = tmp_path / "before.pc"
    full, result = run("full", ("first", "second", "drain"), "--checkpoint", checkpoint, "--checkpoint-interval", "7")
    again, replay = run("replay", (), "--resume", checkpoint)
    assert full.flux_totals() == again.flux_totals()
    np.testing.assert_array_equal(full.cell_column("ID"), again.cell_column("ID"))
    _, reversed_order = run("reverse", ("drain", "second", "first"))
    for k in POOLS:
        np.testing.assert_array_equal(result[k], replay[k])
        np.testing.assert_allclose(result[k], reversed_order[k], atol=2e-6)
    first, a = run("first", ("first",))
    _, b = run("second", ("second",))
    _, load = run("load", ("drain",))
    _, unloaded = run("unloaded", ("first", "second"))
    assert a["B_active"].sum() == b["B_active"].sum() == load["A_active"].sum() == 0
    assert 0 < result["B_active"].sum() < unloaded["B_active"].sum()
    assert result["A_active"].sum() < a["A_active"].sum()
    assert full.flux_totals()["worker.load"]["extent_fmol"] > 0
    assert first.flux_totals()["worker.activate_A"]["extent_fmol"] == pytest.approx(a["ADP"].sum())


@pytest.mark.gpu
def test_bidirectional_shuttle_through_division(tmp_path):
    from well_cases import run_case

    profiles = read_input(BASE / "model.yaml")["profiles"]
    model = Model.from_profiles(*profiles, "model.yaml#shuttle", input_root=BASE)
    full = run_case(tmp_path / "shuttle", ROOT / "project_gpu", model, 8, checkpoint=7)
    replay = run_case(tmp_path / "again", ROOT / "project_gpu", model, 8, resume=tmp_path / "shuttle/state.pc")
    assert full.cell_count == 2
    names = ["chemical_pool_nucleus.cargo", "chemical_pool_cytoplasm.cargo"]
    for key in ("ID", *names):
        np.testing.assert_array_equal(full.cell_column(key), replay.cell_column(key))
    opening = Snapshot(tmp_path / "shuttle/native/initial.json")
    total = sum(opening.cell_column(k).sum() for k in names)
    for path in sorted((tmp_path / "shuttle/native").glob("output*.json")):
        frame = Snapshot(path)
        assert sum(frame.cell_column(k).sum() for k in names) == pytest.approx(total, rel=2e-6)
    transfers = full.flux_totals()
    assert transfers["worker.enter"]["extent_fmol"] > 0
    assert transfers["worker.leave"]["extent_fmol"] > 0
    change = transfers["worker.enter"]["extent_fmol"] - transfers["worker.leave"]["extent_fmol"]
    assert full.cell_column(names[0]).sum() == pytest.approx(opening.cell_column(names[0]).sum() + change, abs=2e-8)
