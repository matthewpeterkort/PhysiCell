"""Physical height, transport and imaging of the same tracked cells."""

from dataclasses import replace

import numpy as np
import pytest
from physicell import LiveExtrusion, Model, Snapshot
from physicell.assay import FieldOfView
from physicell.lineage import WellHistory, read_events
from physicell.well_observations import _frame_contacts, local_field_readings
from resident_cases import ROOT, launch, read_model, write_model
from resident_well import simulate, table, values
from well_cases import experiment_model

pytestmark = pytest.mark.gpu


def pair(folder, gap, *, mobility=None, repel=0, dx=8, step=1):
    settings = read_model(ROOT / "tests/fixtures/wells/experiment.yaml#spreading")
    settings["overall"].update(max_time=3 - step / 2, dt_mechanics=step, dt_diffusion=step)
    settings["well_fluid"] = dict(initial_ml=1e-6, layers=10, events=[])
    settings["initial_conditions"]["cell_positions"] = dict(type="csv", enabled=True, folder=str(folder), filename="pair.csv")
    (folder / "pair.csv").write_text("x,y,z,type,plate_gap_um,plate_attached\n40,50,0,epithelial,0,1\n"
                                     f"{40+dx},50,0,epithelial,{gap},{int(gap == 0)}\n")
    p = settings["cell_definitions"][0]["phenotype"]
    p["mechanics"]["cell_cell_repulsion_strength"] = repel
    p["spreading"]["target_area_um2"] = 120
    if mobility is not None:
        p["plate_attachment"]["vertical_mobility"] = mobility
    return settings


def run(out, settings, *args):
    path = out.with_suffix(".yaml")
    write_model(settings, path)
    return simulate(path, out, *args)


def test_height_breaks_contact_before_releasing_inhibition(tmp_path):
    planar = run(tmp_path / "planar", pair(tmp_path, 25))
    with pytest.raises(KeyError):
        planar.cell_column("plate_half_height_um")
    touching = run(tmp_path / "touching", pair(tmp_path, 0, mobility=0))
    assert values(planar, "membrane_contacts") == values(touching, "membrane_contacts") == [1, 1]
    settings = pair(tmp_path, 25)
    program = Model(settings=settings, input_root=ROOT)
    cell = program.get_cell_type("epithelial")
    cell.configure(plate_attachment=replace(cell.phenotype.plate_attachment, vertical_mobility=0))
    path = tmp_path / "separated.yaml"
    path.write_text(program.to_yaml())
    separated = simulate(path, tmp_path / "separated")
    assert values(separated, "membrane_contacts") == [0, 0]
    for sample in (touching, separated):
        np.testing.assert_array_equal(_frame_contacts(sample), sample.cell_column("membrane_contacts"))
        h = 0.75 * sample.cell_column("total_volume") / sample.cell_column("plate_area_um2")
        np.testing.assert_allclose(sample.cell_column("plate_half_height_um"), h, rtol=3e-6)
        np.testing.assert_allclose(sample.cell_column("position")[:, 2], sample.cell_column("plate_gap_um") + h,
                                   rtol=3e-6)
        np.testing.assert_allclose(sample.cell_column("chemical_pool_inactive_kinase")
                                   + sample.cell_column("chemical_pool_active_kinase"), 0.001, rtol=3e-6)
    assert values(planar, "chemical_pool_active_kinase") == values(touching, "chemical_pool_active_kinase")
    assert (separated.cell_column("chemical_pool_active_kinase") >
            2 * touching.cell_column("chemical_pool_active_kinase")).all()


def test_passive_lift_requires_asymmetry_and_mobility_and_resumes(tmp_path):
    for name, gap, mobility in (("equal", 0, 1), ("pinned", 4, 0), ("free", 4, 1)):
        settings = pair(tmp_path, gap, mobility=mobility, repel=1)
        out = tmp_path / name
        final = run(out, settings, "--checkpoint", tmp_path / "state", "--checkpoint-interval", "2")
        assert values(final, "membrane_contacts") == [1, 1]
        assert min(values(final, "pressure")) > 0
        if name != "free":
            assert values(final, "plate_gap_um") == [0, gap]
    first = Snapshot(out / "output00000001.json")
    a = np.sqrt(120 / np.pi)
    b = (750 / np.pi)**(1/3)
    dz = 4 + b - 750 / 120
    overlap = 1 - np.hypot(8 / (a + b), dz / (750 / 120 + b))
    assert values(first, "plate_gap_um") == pytest.approx([0, 4 + overlap**2 * dz / np.hypot(8, dz)], abs=2e-6)
    replay = simulate(out.with_suffix(".yaml"), tmp_path / "resume", "--resume", tmp_path / "state")
    np.testing.assert_array_equal(final.cells(), replay.cells())
    refined = []
    for step in (1, 0.5, 0.25, 0.125):
        settings = pair(tmp_path, 4, mobility=1, repel=1, step=step)
        f = run(tmp_path / ("step-" + str(step).replace(".", "_")), settings)
        refined.append(values(f, "plate_gap_um")[1])
    assert min(refined) > 4 and np.ptp(refined) < 0.02
    assert abs(refined[-1] - refined[-2]) < abs(refined[0] - refined[1])


def test_optical_overlap_and_defocus_do_not_remove_cells(tmp_path):
    f = run(tmp_path / "stack", pair(tmp_path, 25, mobility=0, dx=0))
    position = f.cell_column("position")
    field = dict(x=(0, 100), y=(0, 100), name="test")
    for camera, observed in (("above", [False, True]), ("below", [True, False])):
        view = FieldOfView.read(dict(field, projection=dict(camera=camera, pixel_um=0.25,
                                                            minimum_visible_fraction=0.5)))
        np.testing.assert_array_equal(view.select(f, position), observed)
    np.testing.assert_array_equal(FieldOfView(**field, z=(0, 10)).select(f, position), [True, False])
    assert values(f, "dead") == [0, 0] and values(f, "membrane_contacts") == [0, 0]
    assert values(f, "ID") == [0, 1]


def test_membrane_exchanges_at_center_and_clips_to_liquid(tmp_path):
    settings = read_model(ROOT / "tests/fixtures/wells/experiment.yaml#column")
    settings["overall"].update(max_time=0.5, dt_diffusion=1)
    settings["well_fluid"].update(layers=4)
    settings["microenvironment_setup"]["substrates"][0]["physical_parameter_set"]["diffusion_coefficient"] = 0
    p = settings["cell_definitions"][0]["phenotype"]["plate_attachment"]
    p.update(initial_gap_um=497, initially_attached=False)
    bottom = run(tmp_path / "gap", settings)
    p["vertical_mobility"] = 0
    center = run(tmp_path / "center", settings)
    p["initial_gap_um"] = 2000
    top = run(tmp_path / "ceiling", settings)
    for f, layer in ((bottom, 0), (center, 1), (top, 3)):
        field = f.substrate("oxygen")
        assert np.flatnonzero(field < 1).tolist() == [layer]
        sampled, = local_field_readings(f, "well", np.array([True]), ["oxygen"])
        assert sampled["concentration_mM"] == field[layer]
        inventory = f.well_material_fmol()
        assert inventory["field"]["oxygen"] + inventory["intracellular"]["membrane_oxygen"] == pytest.approx(
            20000, abs=0.01)
    assert values(top, "plate_gap_um")[0] == pytest.approx(2000 - 2 * (750 / np.pi)**(1 / 3), abs=0.0005)


@pytest.mark.parametrize("bad", ("negative", "partial"))
def test_vertical_mode_validation(tmp_path, bad):
    settings = read_model(ROOT / "tests/fixtures/wells/experiment.yaml#attachment")
    settings["cell_definitions"][0]["phenotype"]["plate_attachment"]["vertical_mobility"] = -1 if bad == "negative" else 0
    with pytest.raises(ValueError, match="vertical_mobility"):
        Model(settings=settings, input_root=ROOT).validate()
    path = tmp_path / "bad.yaml"
    write_model(settings, path)
    result = launch(ROOT / "project_gpu", "--validate", path, timeout=30)
    assert result.returncode and "vertical_mobility" in (result.stderr + result.stdout)


EXTRUSION = ROOT / "tests/fixtures/wells/experiment.yaml#extrusion"


def sample(out, time):
    return Snapshot(out / f"output{time:08d}.json")


def test_release_requires_pressure_and_response_and_survives_the_end_of_contact(tmp_path):
    folder = tmp_path / "retained"
    final = simulate(EXTRUSION, folder)
    initial = sample(folder, 1)
    assert values(initial, "plate_attached") == [1] * 3
    pressure = values(initial, "pressure")
    assert pressure[0] == pressure[1] > 0 and pressure[2] == 0
    history = WellHistory([0, 1, 2], [0] * 3, read_events(folder))
    view = FieldOfView(name="basal", x=(0, 100), y=(0, 100), z=(0, 9))
    for minute in range(1, 13):
        f = sample(folder, minute)
        assert history.reconcile(minute, values(f, "ID"), values(f, "dead"))["live"] == 3
        np.testing.assert_array_equal(f.substrate("nutrient"), 1)
        if minute in (2, 3, 4, 5, 6):
            assert values(f, "plate_attached") == [0, 1, 1]
            assert values(f, "plate_area_um2")[0] == pytest.approx(np.pi * (750 / np.pi)**(2 / 3), rel=3e-6)
            assert values(f, "plate_gap_um")[0] + values(f, "extrusion_remaining_um")[0] == pytest.approx(25)
            assert view.select(f, f.cell_column("position")).tolist() == [False, True, True]
    assert values(sample(folder, 3), "pressure") == [0, 0, 0]
    returned = sample(folder, 11)
    assert view.select(returned, returned.cell_column("position")).all()
    assert not view.select(final, final.cell_column("position"))[0]
    first, second = history.tracks[0].extrusions
    assert 1 < first < 2 and 11 < second < 12
    assert values(sample(folder, 6), "plate_gap_um")[0] == pytest.approx(5 * (6 - first))
    assert values(sample(folder, 7), "plate_gap_um")[0] == pytest.approx(25 - 5 * (7 - first - 5))
    assert all(life.extrusions is None for life in history.tracks[1:])
    program = experiment_model("extrusion")
    cell = program.get_cell_type("responsive")
    plate = cell.phenotype.plate_attachment
    assert isinstance(plate.extrusion, LiveExtrusion)
    for name, changes in (("blocked", dict(initiation_per_min=0)), ("slow", dict(speed_um_per_min=1))):
        cell.configure(plate_attachment=replace(plate, extrusion=replace(plate.extrusion, **changes)))
        path = tmp_path / f"{name}.yaml"
        path.write_text(program.to_yaml())
        result = simulate(path, tmp_path / name)
        if name == "blocked":
            assert not list(read_events(tmp_path / name))
            assert values(result, "plate_attached") == [1, 1, 1]
            with pytest.raises(KeyError):
                result.cell_column("extrusion_remaining_um")
        else:
            assert values(result, "plate_gap_um") == pytest.approx([12 - first, 0, 0], abs=1e-5)


@pytest.mark.parametrize("remove,when", [("suspended", 4), ("attached", 5)])
def test_elevated_wash_cargo_and_replay_during_stroke(tmp_path, remove, when):
    settings = read_model(EXTRUSION)
    settings["overall"]["max_time"] = 6.5
    settings["plate_washes"][0]["remove_" + remove] = 1
    out = tmp_path / "culture"
    checkpoint = tmp_path / "stroke.pc"
    final = run(out, settings, "--checkpoint", checkpoint, "--checkpoint-interval", str(when))
    before = sample(out, 4)
    assert values(before, "plate_attached") == [0, 1, 1]
    assert values(before, "extrusion_remaining_um")[0] > 0
    after = simulate(tmp_path / "culture.yaml", tmp_path / "resume", "--resume", checkpoint)
    np.testing.assert_array_equal(final.fields(), after.fields())
    np.testing.assert_array_equal(final.cells(), after.cells())
    history = WellHistory([0, 1, 2], [0] * 3, read_events(out))
    live = history.reconcile(7, values(final, "ID"), values(final, "dead"))
    assert history.total["live_extrusion"] == 1 and live["death_onset"] == 0
    assert live["live_removal"] == (1 if remove == "suspended" else 2)
    assert set(values(final, "ID")) == ({1, 2} if remove == "suspended" else {0})
    assert values(final, "extrusion_remaining_um") == [0] * final.cell_count
    inventory = final.well_material_fmol()
    withdrawn = before.well_material_fmol()["field"]["tracer"] / 2
    discarded = sum(float(r["amount_fmol"]) for r in table(out / "wash_cargo.csv")
                    if r["quantity"] == "membrane_tracer")
    assert discarded == pytest.approx(inventory["removed"]["membrane_tracer"])
    assert withdrawn + discarded + inventory["field"]["tracer"] + inventory["intracellular"]["membrane_tracer"] == (
        pytest.approx(10, abs=1e-5))
    if remove == "attached":
        settings["overall"]["max_time"] = 11.5
        settled = run(tmp_path / "return", settings)
        assert values(settled, "ID") == [0] and values(settled, "plate_attached") == [1]


def test_active_displacement_is_inherited_once_at_division_and_cancelled_on_death(tmp_path):
    settings = read_model(EXTRUSION)
    p = settings["cell_definitions"][0]["phenotype"]
    p["cycle"] = dict(code=5, phase_durations=[dict(index=0, value=3, fixed_duration=True)])
    settings["overall"].update(max_time=4.5)
    out = tmp_path / "division"
    final = run(out, settings)
    history = WellHistory([0, 1, 2], [0] * 3, read_events(out))
    history.reconcile(5, values(final, "ID"), values(final, "dead"))
    daughters = [life for life in history.current.values() if life.parent == (0, 0)]
    assert len(daughters) == 2 and all(life.extrusions is None for life in daughters)
    assert len(history.life_by_key[0, 0].extrusions) == 1
    assert history.life_by_key[2, 0].extrusions is None
    # A previously isolated mother can generate a new compressed doublet.
    second = [life for life in history.current.values() if life.parent == (2, 0)]
    pressure = dict(zip(values(sample(out, 3), "ID"), values(sample(out, 3), "pressure")))
    assert len(second) == 2
    for life in second:
        assert bool(life.extrusions) == (pressure[life.cell] > 0)
        if life.extrusions:
            assert life.extrusions[0] > life.start
    active = dict(zip(values(final, "ID"), values(final, "extrusion_remaining_um")))
    assert active[daughters[0].cell] == active[daughters[1].cell] > 0
    p["cycle"] = read_model(EXTRUSION)["cell_definitions"][0]["phenotype"]["cycle"]
    rules = tmp_path / "rules.csv"
    rules.write_text("responsive,pressure,increases,apoptosis,10,0.1,2,0\n")
    settings["cell_rules"] = [dict(enabled=True, protocol="CBHG", version="3.0", format="csv",
                                    folder=str(tmp_path), filename=rules.name)]
    out = tmp_path / "death"
    dead = run(out, settings)
    events = sorted(read_events(out), key=lambda e: e.time)
    assert [e.kind for e in events] == ["live_extrusion", "death_onset"]
    assert events[0].cell == events[1].cell == 0 and events[0].time < events[1].time
    assert values(dead, "extrusion_remaining_um") == [0] * 3
    assert values(dead, "dead") == [1, 0, 0]


@pytest.mark.parametrize("key,value", [("stroke_um", 0), ("pressure_half", -1), ("initiation_per_min", -2),
                                       ("speed_um_per_min", 0), ("hill", 0), ("unknown", 1), ("no_height", 1)])
def test_extrusion_rejects_nonphysical_settings(tmp_path, key, value):
    settings = read_model(EXTRUSION)
    p = settings["cell_definitions"][0]["phenotype"]["plate_attachment"]
    if key == "no_height":
        del p["vertical_mobility"]
    else:
        p["extrusion"][key] = value
    with pytest.raises((ValueError, TypeError)):
        Model(settings=settings, input_root=ROOT).validate()
    path = tmp_path / "invalid.yaml"
    write_model(settings, path)
    result = launch(ROOT / "project_gpu", "--validate", path, timeout=30)
    assert result.returncode and any(k in result.stderr + result.stdout for k in (key, "extrusion", "vertical_mobility"))


def test_contact_binding_and_extrusion_follow_competing_rates_under_refinement(tmp_path):
    settings = read_model(EXTRUSION)
    del settings["well_fluid"], settings["plate_washes"]
    settings["domain"].update(x_max=1600, y_max=1600)
    settings["overall"].update(dt_mechanics=6)
    settings["cell_definitions"].pop()
    p = settings["cell_definitions"][0]["phenotype"]
    del p["spreading"], p["metabolism"]
    p["plate_attachment"].update(attachment_per_min=0.35, detachment_per_min=0.4)
    p["plate_attachment"]["extrusion"].update(initiation_per_min=0.5, pressure_half=2,
                                                speed_um_per_min=1)
    sites = tmp_path / "doublets.csv"
    sites.write_text("x,y,z,type\n" + "".join(f"{25 + 50*(i//2) + 8*(i%2)},{25+50*j},0,responsive\n"
                                                for j in range(32) for i in range(64)))
    settings["initial_conditions"]["cell_positions"] = dict(type="csv", enabled=True, folder=str(tmp_path), filename=sites.name)
    for step in (1, 0.25):
        settings["overall"].update(dt_diffusion=step, max_time=5 - step / 2)
        p["plate_attachment"].update(detachment_per_min=0.4)
        for seed in (17, 29):
            settings["options"]["random_seed"] = seed
            path = tmp_path / f"kinetic-{int(step*4)}-{seed}"
            model = path.with_suffix(".yaml")
            write_model(settings, model)
            result = launch(ROOT / "project_gpu", model, "--run-dir", path, "--snapshots", "on",
                            "--snapshot-format", "compact", "--capacity", "2048", timeout=60)
            assert result.returncode == 0, result.stderr
            final = Snapshot(path / "final.json")
            pressure = final.cell_column("pressure")
            np.testing.assert_allclose(pressure, pressure[0], rtol=1e-5)
            # One pressure measurement after the first step. Compare endpoint
            # probabilities with a separate small-step three-state integration.
            k = 0.5 / (1 + (2 / float(pressure[0]))**2)
            start = (1 - np.exp(-0.75 * step)) * 0.4 / 0.75
            generator = np.array([[-0.35, 0.35, 0], [0.4, -0.4-k, k], [0, 0, 0]])
            reference = [start, 1-start, 0] @ np.linalg.matrix_power(
                np.eye(3) + (5-step) / 100000 * generator, 100000)
            lifted = final.cell_column("plate_gap_um") > 0
            attached = final.cell_column("plate_attached") == 1
            n = int(lifted.sum())
            assert len(list(read_events(path))) == n
            measured = np.array([(~(attached | lifted)).mean(), attached.mean(), lifted.mean()])
            np.testing.assert_allclose(measured, reference, rtol=0, atol=0.045)

        # Isolate the first pressure sample from the length of exposure.
        # Without detachment every cell is bound when pressure first becomes available.
        p["plate_attachment"].update(detachment_per_min=0)
        settings["overall"].update(max_time=4 + step / 2)
        settings["options"]["random_seed"] = 17
        aligned = tmp_path / f"aligned-{int(step*4)}"
        model = aligned.with_suffix(".yaml")
        write_model(settings, model)
        result = launch(ROOT / "project_gpu", model, "--run-dir", aligned, "--snapshots", "off",
                        "--capacity", "2048", timeout=60)
        assert result.returncode == 0, result.stderr
        times = np.array([e.time for e in read_events(aligned) if e.kind == "live_extrusion"])
        assert np.all((times >= step) & (times <= step + 4))
        assert len(times) / 2048 == pytest.approx(-np.expm1(-4 * k), abs=0.045)


def test_insertion_and_slot_reuse_do_not_replay_an_earlier_stroke(tmp_path):
    settings = read_model(EXTRUSION)
    settings["plate_washes"][0]["remove_suspended"] = 1
    extra = tmp_path / "insertion.csv"
    extra.write_text("x,y,z,type\n48,50,0,responsive\n")
    settings["cell_insertions"] = [dict(time=5, positions=str(extra))]
    settings["overall"].update(max_time=7.5)
    out = tmp_path / "reused"
    final = run(out, settings)
    history = WellHistory([0, 1, 2], [0] * 3, read_events(out))
    result = history.reconcile(8, values(final, "ID"), values(final, "dead"))
    assert result["live"] == 3 and history.total["live_extrusion"] == 2
    assert history.life_by_key[0, 0].washed and history.life_by_key[3, 0].inserted
    assert 6 < history.life_by_key[3, 0].extrusions[0] < 7
    f = sample(out, 6)
    assert set(values(f, "ID")) == {1, 2, 3}
    assert values(f, "extrusion_remaining_um") == [0] * 3
    assert dict(zip(values(final, "ID"), values(final, "extrusion_remaining_um")))[3] > 0


@pytest.mark.parametrize("width", [10, 30])
def test_lateral_constraint_preserves_crowding_measurement_and_vertical_response(tmp_path, width):
    settings = read_model(EXTRUSION)
    settings["overall"]["max_time"] = 2.5
    settings["options"]["gpu_mechanics_bin_width"] = width
    settings.pop("plate_washes")
    settings["well_fluid"]["events"] = []
    positions = tmp_path / "pinned.csv"
    settings["initial_conditions"]["cell_positions"] = dict(type="csv", enabled=True, folder=str(tmp_path), filename=positions.name)
    gaps = []
    for flag in (0, 1):
        positions.write_text("x,y,z,type,is_movable\n"
                             f"48,50,0,responsive,{flag}\n40,50,0,neighbor,1\n80,80,0,responsive,1\n")
        folder = tmp_path / f"fixed-{flag}"
        final = run(folder, settings)
        p = values(sample(folder, 1), "pressure")
        assert p[0] == pytest.approx(p[1]) and p[1] > 0 and p[2] == 0
        assert values(final, "plate_gap_um")[0] > 9
        assert final.cell_column("position")[0, :2].tolist() == [48, 50]
        gaps.append(final.cell_column("plate_gap_um"))
    np.testing.assert_array_equal(gaps[0], gaps[1])
