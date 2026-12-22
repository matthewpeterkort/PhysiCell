"""Plate interventions through the production command line."""

import csv

import numpy as np
import pytest
from physicell import Model, PlateWash, Snapshot
from physicell.lineage import WellHistory, read_events
from resident_cases import ROOT, launch, read_model, write_model

pytestmark = pytest.mark.gpu
EXAMPLE = ROOT / "examples/flat_well/attachment.yaml"


def table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def simulate(path, output, *flags):
    result = launch(ROOT / "project_gpu", path, "--run-dir", output, "--snapshots", "on",
                    "--snapshot-format", "compact", "--capacity", "32", *flags, timeout=120)
    assert result.returncode == 0, result.stderr + result.stdout
    return Snapshot(output / "final.json")


def values(frame, column):
    return frame.cell_column(column).ravel().tolist() if frame.cell_count else []


def test_wash_is_one_loss_and_no_lysis_even_with_two_substrates(tmp_path):
    out = tmp_path / "washed"
    after = simulate(EXAMPLE, out)
    first = Snapshot(out / "initial.json")
    before = Snapshot(out / "output00000002.json")
    assert values(first, "plate_attached") == [0, 1]
    assert values(before, "plate_gap_um") == [40, 0]
    assert values(after, "ID") == [1]
    assert values(after, "dead") == [0]
    assert values(after, "plate_attached") == [1]
    assert after.substrate("tracer").item() == 0
    events = list(read_events(out))
    assert [(x.time, x.kind, x.cell) for x in events] == [(2, "wash_loss", 0)]
    history = WellHistory([0, 1], [0, 0], events)
    assert history.reconcile(2, [0, 1], [0, 0])["live"] == 2
    assert history.reconcile(3, [1], [0])["live_removal"] == 1
    assert history.tracks[0].washed and history.tracks[0].death is None
    assert [r["discarded"] for r in table(out / "wash_cells.csv")] == ["1", "0"]
    cargo = {r["quantity"]: float(r["amount_fmol"]) for r in table(out / "wash_cargo.csv")}
    prior = before.well_material_fmol()
    committed = after.well_material_fmol()
    for label in ("membrane_tracer", "chemical_pool_retained"):
        assert cargo[label] > 0
        assert cargo[label] == pytest.approx(committed["removed"][label])
        assert cargo[label] + committed["intracellular"][label] == pytest.approx(prior["intracellular"][label])
    for name, washes in (("none", []), ("keep", [PlateWash(time=2, remove_attached=0, remove_unbound=0,
                                                           remove_suspended=0)])):
        model = Model(settings=read_model(EXAMPLE), input_root=ROOT, plate_washes=washes)
        path = tmp_path / (name + ".yaml")
        path.write_text(model.to_yaml())
        ref = simulate(path, tmp_path / name)
        assert values(ref, "ID") == [0, 1]
        assert values(ref, "plate_gap_um") == [30, 0]
        assert not list(read_events(tmp_path / name))


@pytest.mark.parametrize("at", (2, 3))
def test_wash_and_coincident_insertion_replay(tmp_path, at):
    settings = read_model(EXAMPLE)
    extra = tmp_path / "added.csv"
    extra.write_text("x,y,z,type,plate_gap_um,plate_attached\n20,30,0,suspended,0,1\n50,30,0,bound,30,0\n")
    settings["cell_insertions"] = [dict(time=2, positions=str(extra))]
    path = tmp_path / "model.yaml"
    checkpoint = tmp_path / "state.pc"
    # The last checkpoint falls at minute 2 (before) or minute 3 (after).
    settings["overall"]["max_time"] = 2.5
    write_model(settings, path)
    first = simulate(path, tmp_path / "reference", "--checkpoint", checkpoint, "--checkpoint-interval", str(at))
    assert sorted(values(first, "ID")) == [1, 2]
    assert values(first, "plate_attached") == [1, 1]
    rows = table(tmp_path / "reference/wash_cells.csv")
    assert {int(r["cell_id"]) for r in rows if int(r["discarded"])} == {0, 3}
    history = WellHistory([0, 1], [0, 0], read_events(tmp_path / "reference"))
    assert history.reconcile(2, [0, 1], [0, 0])["live"] == 2
    assert history.reconcile(3, [1, 2], [0, 0])["live_removal"] == 2
    replay = simulate(path, tmp_path / "resumed", "--resume", checkpoint)
    np.testing.assert_array_equal(first.cells(), replay.cells())
    assert first.well_material_fmol() == replay.well_material_fmol()
    assert table(tmp_path / "resumed/wash_cells.csv") == (rows if at == 2 else [])


def test_bound_daughter_and_dead_wash_are_independent_fates(tmp_path):
    settings = read_model(EXAMPLE)
    positions = tmp_path / "plate.csv"
    positions.write_text("x,y,z,type,apoptosis,plate_gap_um,plate_attached\n"
                         "25,25,0,suspended,1,40,0\n70,70,0,bound,0,0,1\n")
    settings["initial_conditions"]["cell_positions"].update(folder=str(tmp_path), filename=positions.name)
    settings["cell_definitions"][1]["phenotype"]["cycle"] = {
        "code": 5, "phase_durations": [{"index": 0, "value": 2, "fixed_duration": True}]}
    path = tmp_path / "model.yaml"
    write_model(settings, path)
    simulate(path, tmp_path / "culture")
    rows = table(tmp_path / "culture/wash_cells.csv")
    assert len(rows) == 3
    assert [(r["cell_id"], r["dead"]) for r in rows if r["discarded"] == "1"] == [("0", "1")]
    assert [r["generation"] for r in rows if r["plate_attached"] == "1"] == ["1", "1"]
    events = list(read_events(tmp_path / "culture"))
    assert sum(x.kind == "death_onset" for x in events) == 1
    assert sum(x.kind == "wash_loss" for x in events) == 1


@pytest.mark.parametrize("defect", ("state", "rate", "probability", "unmatched", "inconsistent", "repeated"))
def test_invalid_plate_handling(tmp_path, defect):
    settings = read_model(EXAMPLE)
    p = settings["cell_definitions"][0]["phenotype"]["plate_attachment"]
    wash = settings["plate_washes"][0]
    if defect == "state":
        p["initially_attached"] = True
    elif defect == "rate":
        p["attachment_per_min"] = -1
    elif defect == "probability":
        wash["remove_attached"] = 1.1
    elif defect == "unmatched":
        wash["time"] = 1
    elif defect == "inconsistent":
        settings["medium_schedule"][1]["fraction"] = 0.5
    else:
        settings["plate_washes"].append(dict(wash))
    path = tmp_path / "invalid.yaml"
    write_model(settings, path)
    result = launch(ROOT / "project_gpu", "--validate", path, timeout=30)
    assert result.returncode != 0 and "plate" in (result.stderr + result.stdout).lower()

def test_settling_reversible_binding_and_release_change_retention(tmp_path):
    reference = read_model(EXAMPLE)
    free, bound = [d["phenotype"]["plate_attachment"] for d in reference["cell_definitions"]]
    bound["detachment_per_min"] = 1000
    for name, speed, rate, keep in (("stays", 0, 1000, False), ("touches", 50, 0, False),
                                    ("binds", 50, 1000, True)):
        free.update(settling_um_per_min=speed, attachment_per_min=rate)
        path = tmp_path / f"{name}.yaml"
        write_model(reference, path)
        folder = tmp_path / name
        final = simulate(path, folder)
        arrived = Snapshot(folder / "output00000001.json")
        assert values(arrived, "plate_floor_contact") == [int(speed > 0), 1]
        assert values(arrived, "plate_attached") == [0, 0]
        at_wash = Snapshot(folder / "output00000002.json")
        assert values(at_wash, "plate_attached") == [int(keep), 0]
        assert values(final, "ID") == ([0] if keep else [])
        assert all(x.kind == "wash_loss" for x in read_events(folder))


def test_division_release_can_be_followed_by_reattachment(tmp_path):
    settings = read_model(EXAMPLE)
    del settings["plate_washes"]
    bound = settings["cell_definitions"][1]["phenotype"]
    bound["plate_attachment"].update(division="release", attachment_per_min=1000)
    bound["cycle"] = {"code": 5, "phase_durations": [{"index": 0, "value": 2, "fixed_duration": True}]}
    path = tmp_path / "division.yaml"
    write_model(settings, path)
    simulate(path, tmp_path / "daughters")
    born = Snapshot(tmp_path / "daughters/output00000002.json")
    restored = Snapshot(tmp_path / "daughters/output00000003.json")
    assert values(born, "plate_attached") == [0, 0, 0]
    assert values(restored, "plate_attached") == [0, 1, 1]
