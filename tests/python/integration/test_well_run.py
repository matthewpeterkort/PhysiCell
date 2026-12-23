"""Plate interventions through the production command line."""

import numpy as np
import pytest
from physicell import Model, PlateWash, Snapshot
from physicell.lineage import WellHistory, read_events
from resident_cases import ROOT, launch, read_model, write_model
from resident_well import simulate, table, values

pytestmark = pytest.mark.gpu
EXAMPLE = ROOT / "tests/fixtures/wells/native/attachment.yaml"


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
    settings["initial_conditions"]["cell_positions"] = dict(type="csv", enabled=True, folder=str(tmp_path), filename=positions.name)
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


SPREADING = ROOT / "tests/fixtures/wells/native/spreading.yaml"


def run_spreading(directory, settings, *flags):
    path = directory.with_suffix(".yaml")
    write_model(settings, path)
    return simulate(path, directory, *flags)


def frame_at(directory, minute):
    return Snapshot(directory / f"output{minute:08d}.json")


@pytest.mark.parametrize("step", (1, 0.25))
def test_spreading_occupies_space_without_dilution_and_blocks_entry_only_through_contacts(tmp_path, step):
    from dataclasses import replace
    from types import SimpleNamespace

    from physicell.well_observations import projected_density

    settings = read_model(SPREADING)
    settings["overall"].update(dt_diffusion=step, dt_mechanics=step, dt_phenotype=step, max_time=24 - step / 2)
    model = Model(settings=settings, input_root=ROOT)
    example = model.get_cell_type("epithelial")
    example.configure(spreading=replace(example.phenotype.spreading, target_area_um2=120))
    path = tmp_path / "narrow.yaml"
    path.write_text(model.to_yaml())
    narrow = simulate(path, tmp_path / "narrow")
    wide = run_spreading(tmp_path / "wide", settings)
    assert wide.cell_count == 2 and narrow.cell_count == 4
    assert len([e for e in read_events(tmp_path / "narrow") if e.kind == "division"]) == 2
    before = Snapshot(tmp_path / "wide/initial.json")
    assert values(before, "plate_area_um2") == [120, 120]
    assert values(before, "plate_traction_pN") == [0, 0]
    for minute in (1, 2, 6, 10):
        frame = frame_at(tmp_path / "wide", minute)
        baseline = frame_at(tmp_path / "narrow", minute)
        area = 400 - 280 * np.exp(-minute / 1.5)
        # The independent analytic integral of traction for these two time constants.
        force = 100 * (400 * (1 - np.exp(-minute / 2)) +
                       840 * (np.exp(-minute / 1.5) - np.exp(-minute / 2)))
        for key, target in (("plate_area_um2", area), ("plate_traction_pN", force),
                            ("mechanical_radius_um", np.sqrt(area / np.pi)), ("plate_height_um", 1000 / area)):
            np.testing.assert_allclose(values(frame, key), [target] * 2, rtol=4e-6)
        assert values(frame, "total_volume") == values(baseline, "total_volume") == [1000, 1000]
        assert values(frame, "membrane_contacts") == [int(area >= 100 * np.pi)] * 2
        assert values(baseline, "membrane_contacts") == [0, 0]
        np.testing.assert_array_equal(frame.substrate("tracer"), before.substrate("tracer"))
        total = frame.cell_column("chemical_pool_inactive_kinase") + frame.cell_column("chemical_pool_active_kinase")
        np.testing.assert_allclose(total, 0.001, rtol=4e-6)
    native = frame.cells().copy()
    view = SimpleNamespace(name="well", x=(0, 100), y=(0, 100))
    scores = [list(projected_density(frame, view, frame.cell_column("ID"), np.ones(2, dtype=bool),
                                     pixel_um=px, radius_um=20)) for px in (1, 0.5)]
    assert scores[0][0]["area_px"] < scores[1][0]["area_px"]
    assert all(row["touching_cells"] == 1 for score in scores for row in score)
    np.testing.assert_array_equal(native, frame.cells())
    assert max(values(wide, "replication_progress")) == 0
    assert min(values(baseline, "replication_progress")) > 0
    assert max(values(frame, "chemical_pool_active_kinase")) < min(values(baseline, "chemical_pool_active_kinase"))
    del settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]["reactions"][0]["regulators"]
    uncoupled = run_spreading(tmp_path / "uncoupled", settings)
    assert uncoupled.cell_count == 4
    assert table(tmp_path / "uncoupled/lineage.csv") == table(tmp_path / "narrow/lineage.csv")
    at_division = int(float(table(tmp_path / "uncoupled/lineage.csv")[0]["time"]))
    if step == 1:
        born = frame_at(tmp_path / "uncoupled", at_division)
        assert values(born, "total_volume") == [500] * 4
        np.testing.assert_allclose(values(born, "plate_area_um2"), 200, rtol=1e-5)


def test_surface_traction_at_fixed_contact_drives_a_configured_reaction_and_replays(tmp_path):
    settings = read_model(SPREADING)
    phenotype = settings["cell_definitions"][0]["phenotype"]
    chemistry = phenotype["intracellular_chemistry"]
    reaction = chemistry["reactions"][0]
    # Keep an independent, non-consuming readout of contact alongside the force consumer.
    chemistry["species"].extend([dict(name=name, initial_fmol=amount, inventory={"reporter": 1})
                                 for name, amount in (("closed", 1), ("open", 0))])
    chemistry["reactions"].append(dict(name="contact_sensor", law="first_order", rate=1, driver="closed",
                                       reactants={"closed": 1}, products={"open": 1}, regulators=reaction["regulators"]))
    reaction["regulators"] = [dict(source="basal_traction", units="pN", half=5000, hill=2, effect="activate")]
    checkpoint = tmp_path / "force.pc"
    for name, modulus, sites in [("stiff", 20, 100), ("soft", 0.1, 100), ("bare", 20, 0), ("free", 0, 100)]:
        settings["plate_surface"].update(stiffness_kPa=modulus, ligand_sites_per_um2=sites)
        folder = tmp_path / name
        final = run_spreading(folder, settings, "--checkpoint", checkpoint, "--checkpoint-interval", "16")
        staged = frame_at(folder, 4)
        assert values(staged, "membrane_contacts") == [1, 1]
        for key in ("plate_area_um2", "chemical_pool_open"):
            assert values(staged, key) == values(frame_at(tmp_path / "stiff", 4), key)
        assert final.cell_count == (4 if name == "stiff" else 2)
        force, active = (values(staged, key)[0] for key in ("plate_traction_pN", "chemical_pool_active_kinase"))
        if name == "stiff":
            assert force > 5000 and active > 0
            replay = simulate(folder.with_suffix(".yaml"), tmp_path / "replay", "--resume", checkpoint)
            np.testing.assert_array_equal(final.cells(), replay.cells())
        elif name == "soft":
            assert 0 < force < 5000 and active > 0
        else:
            assert force == active == 0


def test_spreading_beyond_neighbor_bins_moves_cells_and_detachment_rounds_them(tmp_path):
    settings = read_model(SPREADING)
    positions = tmp_path / "bins.csv"
    positions.write_text("x,y,z,type,plate_area_um2\n29,50,0,epithelial,120\n61,50,0,epithelial,120\n")
    settings["initial_conditions"]["cell_positions"] = dict(type="csv", enabled=True, folder=str(tmp_path), filename=positions.name)
    settings["overall"]["max_time"] = 4.5
    cell = settings["cell_definitions"][0]["phenotype"]
    cell["spreading"].update(target_area_um2=1024, minimum_height_um=0.5)
    cell["mechanics"]["cell_cell_repulsion_strength"] = 1
    path = tmp_path / "reach"
    final = run_spreading(path, settings)
    assert values(frame_at(path, 2), "membrane_contacts") == [0, 0]
    third = frame_at(path, 3)
    assert values(third, "membrane_contacts") == [1, 1]
    assert values(third, "pressure")[0] > 0
    assert final.cell_column("position")[0, 0] < 29
    cell["plate_attachment"]["detachment_per_min"] = 1000
    detached = run_spreading(tmp_path / "rounded", settings)
    np.testing.assert_allclose(values(detached, "mechanical_radius_um"), (750 / np.pi)**(1 / 3), rtol=1e-5)
    assert values(detached, "plate_traction_pN") == values(detached, "membrane_contacts") == [0, 0]


def test_measured_footprints_follow_id_through_wash_compaction_and_insertion(tmp_path):
    settings = read_model(SPREADING)
    settings["overall"]["max_time"] = 3.5
    initial = tmp_path / "spread.csv"
    initial.write_text("x,y,z,type,plate_attached\n20,50,0,epithelial,0\n50,50,0,epithelial,1\n")
    extra = tmp_path / "extra.csv"
    extra.write_text("x,y,z,type,plate_area_um2\n80,50,0,epithelial,350\n")
    settings["initial_conditions"]["cell_positions"] = dict(type="csv", enabled=True, folder=str(tmp_path), filename=initial.name)
    settings["medium_schedule"] = [dict(time=2, substrate="tracer", fraction=0.5, concentration=0.01)]
    settings["plate_washes"] = [dict(time=2, remove_attached=0, remove_unbound=1, remove_suspended=1)]
    settings["cell_insertions"] = [dict(time=2, positions=str(extra))]
    save = tmp_path / "state.pc"
    path = tmp_path / "compacted"
    first = run_spreading(path, settings, "--checkpoint", save, "--checkpoint-interval", "3")
    area = dict(zip(values(first, "ID"), values(first, "plate_area_um2")))
    assert area == pytest.approx({1: 400 - 280 * np.exp(-4 / 1.5), 2: 400 - 50 * np.exp(-2 / 1.5)}, rel=3e-6)
    replay = simulate(path.with_suffix(".yaml"), tmp_path / "resumed", "--resume", save)
    np.testing.assert_array_equal(first.cells(), replay.cells())


@pytest.mark.parametrize("invalid", ("no_plate", "negative", "missing", "units", "extra", "height"))
def test_invalid_spreading_is_rejected(tmp_path, invalid):
    settings = read_model(SPREADING)
    phenotype = settings["cell_definitions"][0]["phenotype"]
    if invalid == "no_plate":
        del phenotype["plate_attachment"]
    elif invalid == "negative":
        settings["plate_surface"]["stiffness_kPa"] = -1
    elif invalid == "missing":
        del settings["plate_surface"]
    elif invalid == "units":
        phenotype["intracellular_chemistry"]["reactions"][0]["regulators"][0].update(
            source="basal_traction", units="cells")
    elif invalid == "extra":
        phenotype["spreading"]["traction"]["unknown"] = 0
    else:
        phenotype["spreading"]["maximum_height_um"] = 1
    path = tmp_path / "bad.yaml"
    write_model(settings, path)
    result = launch(ROOT / "project_gpu", "--validate", path, timeout=30)
    assert result.returncode != 0
    assert any(word in (result.stderr + result.stdout).lower() for word in ("plate", "spreading", "traction", "units"))


def test_many_wash_receipts_match_one_removal_ledger(tmp_path):
    from math import fsum

    model = Model.from_yaml(EXAMPLE, input_root=ROOT)
    plate = tmp_path / "cells.csv"
    plate.write_text("x,y,z,type\n" + "".join(f"{10 + 20*i},{10 + 20*j},0,suspended\n"
                                               for i in range(16) for j in range(16))
                     + "350,350,0,bound\n")
    model.settings["domain"].update(x_max=400, y_max=400, dx=400, dy=400)
    model.settings["initial_conditions"]["cell_positions"] = dict(type="csv", enabled=True, folder=str(tmp_path), filename=plate.name)
    path = tmp_path / "large.yaml"
    path.write_text(model.to_yaml())
    out = tmp_path / "wash"
    result = launch(ROOT / "project_gpu", path, "--capacity", "512", "--run-dir", out, "--snapshots", "on")
    assert result.returncode == 0, result.stderr + result.stdout
    records = table(out / "wash_cargo.csv")
    state = Snapshot(out / "final.json").well_material_fmol()["removed"]
    for name in ("chemical_pool_retained", "membrane_tracer"):
        items = [float(row["amount_fmol"]) for row in records if row["quantity"] == name]
        assert len(items) == 256
        assert state[name] == pytest.approx(fsum(items), rel=1e-12)
