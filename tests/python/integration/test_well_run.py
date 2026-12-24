"""Plate interventions through the production command line."""

import math
from dataclasses import replace

import numpy as np
import pytest
from physicell import CoatingDisk, Model, PlateSurface, PlateWash, Snapshot
from physicell.composition.sources import read_input
from physicell.lineage import WellHistory, read_events
from resident_cases import ROOT, launch, read_model, write_model
from resident_well import simulate, table, values
from well_cases import experiment_model

pytestmark = pytest.mark.gpu
EXAMPLE = ROOT / "tests/fixtures/wells/experiment.yaml#attachment"
PAIR = ROOT / "tests/fixtures/wells/experiment.yaml#finite_voronoi"


def coated_pair():
    data = read_model(PAIR)
    data["finite_voronoi"]["area_modulus_pN_per_um3"] = 0
    data["domain"].update(x_min=950, x_max=1050, y_min=-450, y_max=-350)
    data["initial_conditions"]["cell_positions"]["cells"] = [
        {"position_um": [x, -400, 0]} for x in (994, 1006, 1030)
    ]
    return data


def ordered(frame, key):
    return frame.cell_column(key)[np.argsort(frame.cell_column("ID"))].ravel()


@pytest.mark.parametrize("exterior", [0, 0.3, 1])
def test_coating_coverage_changes_relaxed_load(tmp_path, exterior):
    data = coated_pair()
    path = tmp_path / "coating.yaml"
    write_model(data, path)
    plain = simulate(path, tmp_path / "uniform")
    disk = dict(center_x_um=994, center_y_um=-400, radius_um=12, exterior_fraction=exterior)
    if exterior:
        surface = replace(PlateSurface.read(data.pop("plate_surface")), coating_disk=CoatingDisk(**disk))
        path.write_text(Model(settings=data, plate_surface=surface).to_yaml())
    else:
        data["plate_surface"]["coating_disk"] = disk
        write_model(data, path)
    final = simulate(path, tmp_path / "pattern")
    start = Snapshot(tmp_path / "pattern/initial.json")
    # Independently integrate the two overlapping disk heights by midpoint quadrature.
    r = math.sqrt(200 / math.pi)
    dx = 2*r/50000
    x = (np.arange(50000) + .5)*dx - r
    half = np.minimum(np.sqrt(r**2-x**2), np.sqrt(np.maximum(0, 12**2 - (x+12)**2)))
    fraction = exterior + (1-exterior) * 2 * half.sum()*dx/200
    coverage = np.array([1, fraction, exterior])
    for frame in (start, final):
        np.testing.assert_allclose(ordered(frame, "plate_coated_fraction"), coverage, atol=2e-6)
    residual = 1000 * math.exp(-final.simulation_time / 2)
    full = ordered(plain, "plate_traction_pN")
    np.testing.assert_allclose(ordered(final, "plate_traction_pN"), residual + (full-residual)*coverage, rtol=2e-6)
    if exterior == 1:
        np.testing.assert_array_equal(ordered(final, "plate_traction_pN"), full)


def test_coating_changes_attachment_and_edge_motion(tmp_path):
    data = coated_pair()
    pheno = data["cell_definitions"][0]["phenotype"]
    pheno["plate_attachment"].update(initially_attached=False, attachment_per_min=1e6)
    pheno["spreading"]["traction"]["initial_pN"] = 0
    disk = dict(center_x_um=994, center_y_um=-400, radius_um=3, exterior_fraction=0)
    data["plate_surface"]["coating_disk"] = disk
    path = tmp_path / "binding.yaml"
    write_model(data, path)
    end = simulate(path, tmp_path / "attached")
    np.testing.assert_array_equal(ordered(end, "plate_attached"), [1, 0, 0])
    assert ordered(end, "plate_coated_fraction")[0] == pytest.approx(math.pi*3**2/200)
    pheno["plate_attachment"].update(initially_attached=True, attachment_per_min=0)
    data["finite_voronoi"]["edge_propulsion_fraction"] = 1
    for outside in (0, 1):
        disk["exterior_fraction"] = outside
        write_model(data, path)
        final = simulate(path, tmp_path / f"motion-{outside}")
        indices = np.argsort(final.cell_column("ID"))
        x = final.cell_column("position")[indices, 0]
        assert x[0] < 994
        assert x[1] > 1006 if outside else x[1] == 1006


def test_per_cell_basal_load_overrides_default_through_motion(tmp_path):
    data = read_model(PAIR)
    data["finite_voronoi"].update(area_modulus_pN_per_um3=0, edge_propulsion_fraction=1)
    data["cell_definitions"][0]["phenotype"]["spreading"]["traction"]["contractile_strain"] = 0
    rows = data["initial_conditions"]["cell_positions"]["cells"]
    path = tmp_path / "loaded.yaml"
    for i, force in enumerate((0, 500)):
        rows[0]["plate_traction_pN"] = force
        if i:
            path.write_text(Model(settings=data).to_yaml())
        else:
            write_model(data, path)
        output = tmp_path / f"history-{i}"
        end = simulate(path, output)
        start = Snapshot(output / "initial.json")
        expected = np.array([force, 1000])
        np.testing.assert_array_equal(ordered(start, "plate_traction_pN"), expected)
        np.testing.assert_allclose(ordered(end, "plate_traction_pN"),
                                   expected * math.exp(-end.simulation_time/2), rtol=2e-6)
        left = end.cell_column("position")[end.cell_column("ID").argmin(), 0]
        assert left < -6 if force else left == -6


def test_coating_and_loaded_division_resume(tmp_path):
    data = coated_pair()
    data["plate_surface"]["coating_disk"] = dict(
        center_x_um=994, center_y_um=-400, radius_um=12, exterior_fraction=.25)
    data["finite_voronoi"].update(area_modulus_pN_per_um3=1, edge_propulsion_fraction=.25)
    data["initial_conditions"]["cell_positions"]["cells"][1]["plate_traction_pN"] = 400
    data["cell_definitions"][0]["phenotype"]["cycle"]["phase_transition_rates"][0].update(
        value=4, fixed_duration=True)
    data["overall"]["max_time"] = .45
    checkpoint = tmp_path / "state.pc"
    path = tmp_path / "division.yaml"
    write_model(data, path)
    first = simulate(path, tmp_path / "continuous", "--checkpoint", checkpoint, "--checkpoint-interval", ".25")
    end = simulate(path, tmp_path / "replay", "--resume", checkpoint)
    assert first.cell_count > 3
    for key in ("ID", "position", "total_volume", "plate_traction_pN", "plate_coated_fraction",
                "plate_attached", "sheet_edge_drive_pN", "sheet_elastic_force_pN"):
        np.testing.assert_array_equal(ordered(first, key), ordered(end, key))


@pytest.mark.parametrize("invalid", ["negative_load", "detached", "radius", "unknown", "fraction"])
def test_bad_pattern_or_load_rejected(tmp_path, invalid):
    data = coated_pair()
    disk = dict(center_x_um=994, center_y_um=-400, radius_um=3, exterior_fraction=0)
    data["plate_surface"]["coating_disk"] = disk
    first = data["initial_conditions"]["cell_positions"]["cells"][0]
    if invalid == "negative_load":
        first["plate_traction_pN"] = -1
    elif invalid == "detached":
        first.update(plate_attached=0, plate_traction_pN=5)
    else:
        disk[{"radius": "radius_um", "unknown": "diameter", "fraction": "exterior_fraction"}[invalid]] = (
            0 if invalid == "radius" else 1.1)
    path = tmp_path / "bad.yaml"
    write_model(data, path)
    with pytest.raises((ValueError, TypeError)):
        Model.from_yaml(path)
    result = launch(ROOT / "project_gpu", path, "--run-dir", tmp_path / "bad", "--snapshots", "on")
    expected = "plate_traction_pN" if invalid in ("negative_load", "detached") else "coating_disk"
    assert result.returncode != 0 and expected in result.stderr + result.stdout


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


SPREADING = ROOT / "tests/fixtures/wells/experiment.yaml#spreading"


def run_spreading(directory, settings, *flags):
    path = directory.with_suffix(".yaml")
    write_model(settings, path)
    return simulate(path, directory, *flags)


def frame_at(directory, minute):
    return Snapshot(directory / f"output{minute:08d}.json")


def test_equilibrium_initial_traction_uses_measured_geometry_coating_and_insertion(tmp_path):
    settings = read_input(SPREADING)
    phenotype = settings["cell_definitions"][0]["phenotype"]
    spreading = phenotype["spreading"]
    traction = spreading["traction"]
    spreading.update(initial_area_um2=200, target_area_um2=200)
    traction["initial_pN"] = "equilibrium"
    settings["plate_surface"]["coating_disk"] = dict(
        center_x_um=40, center_y_um=50, radius_um=10, exterior_fraction=0.2)
    settings["initial_conditions"]["cell_positions"]["cells"] = [
        {"position_um": [40, 50, 0]},
        {"position_um": [50, 50, 0], "plate_area_um2": 300},
        {"position_um": [40, 50, 0], "plate_traction_pN": 0},
        {"position_um": [40, 50, 0], "plate_traction_pN": 123},
        {"position_um": [80, 50, 0], "plate_attached": 0},
    ]
    settings["cell_insertions"] = [dict(time=0, cells=[
        dict(position_um=[50, 50, 0], cell_type="epithelial", plate_area_um2=200)])]
    settings["overall"]["max_time"] = 0
    output = tmp_path / "equilibrium"
    end = run_spreading(output, settings)
    start = Snapshot(output / "initial.json")

    coverage = ordered(start, "plate_coated_fraction")
    assert coverage[0] == coverage[2] == coverage[3] == 1
    assert 0 < coverage[1] < 1 and coverage[4] == pytest.approx(0.2)
    support = settings["plate_surface"]["stiffness_kPa"]
    sites = settings["plate_surface"]["ligand_sites_per_um2"]
    effective = support / (1 + support / traction["cell_modulus_kPa"])
    stress = 1000 * effective * traction["contractile_strain"] * sites / (sites + traction["ligand_half_per_um2"])
    np.testing.assert_allclose(ordered(start, "plate_traction_pN"),
                               [stress * 200, stress * 300 * coverage[1], 0, 123, 0], rtol=2e-6)
    assert end.cell_count == 6
    final_load = ordered(end, "plate_traction_pN")
    final_coverage = ordered(end, "plate_coated_fraction")
    assert final_load[5] == pytest.approx(stress * 200 * final_coverage[5], rel=2e-6)


@pytest.mark.parametrize("initial", ["automatic", -1])
def test_invalid_equilibrium_initial_traction_is_rejected(tmp_path, initial):
    settings = read_model(SPREADING)
    settings["cell_definitions"][0]["phenotype"]["spreading"]["traction"]["initial_pN"] = initial
    path = tmp_path / "invalid-equilibrium.yaml"
    write_model(settings, path)
    with pytest.raises((ValueError, TypeError)):
        Model.from_yaml(path)
    result = launch(ROOT / "project_gpu", path, "--run-dir", tmp_path / "invalid-run", "--snapshots", "on")
    assert result.returncode != 0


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

    model = experiment_model("attachment")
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
