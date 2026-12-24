"""Check sheet mechanics against circular segments and an energy derivative."""

import math
from dataclasses import replace

import numpy as np
import pytest
from physicell import FiniteVoronoi, Model, Snapshot
from resident_cases import ROOT, launch, read_model, write_model

pytestmark = pytest.mark.gpu
PAIR = ROOT / "tests/fixtures/finite_voronoi.yaml"
CLI = ROOT / "project_gpu"


def run(tmp_path, name, path, *flags):
    output = tmp_path / name
    result = launch(CLI, path, "--run-dir", output, "--snapshots", "on", *flags)
    assert result.returncode == 0, result.stderr + result.stdout
    return Snapshot(output / "initial.json"), Snapshot(output / "final.json")


def by_id(frame, key):
    return frame.cell_column(key)[np.argsort(frame.cell_column("ID"))]


def test_pair_area_contact_length_and_motion(tmp_path):
    initial, final = run(tmp_path, "pair", PAIR)
    law = Model.from_yaml(PAIR).settings["finite_voronoi"]
    r, d = float(law["radius_um"]), np.diff(by_id(initial, "position")[:, 0]).item()
    half = math.sqrt(r**2 - (d / 2)**2)
    arc = 2 * r * (math.pi - math.acos(d / (2*r)))
    area = (r * arc + d * half) / 2
    preferred = by_id(initial, "total_volume") / float(law["preferred_height_um"])
    force = (area - preferred[0]) * float(law["area_modulus_pN_per_um3"]) * 2 * half
    np.testing.assert_allclose(by_id(initial, "sheet_area_um2"), area, rtol=1e-5)
    np.testing.assert_allclose(by_id(initial, "sheet_perimeter_um"), arc + 2*half, rtol=1e-5)
    np.testing.assert_allclose(by_id(initial, "sheet_free_edge_um"), arc, rtol=1e-5)
    np.testing.assert_array_equal(by_id(initial, "sheet_neighbors"), 1)
    np.testing.assert_allclose(by_id(initial, "sheet_elastic_force_pN"), [[force, 0], [-force, 0]], rtol=1e-5)
    pos = by_id(final, "position")
    assert 0 < np.diff(pos[:, 0]).item() < d
    np.testing.assert_allclose(pos.sum(axis=0), 0, atol=1e-4)
    assert np.max(by_id(final, "sheet_area_um2")) < area
    np.testing.assert_allclose(by_id(final, "total_volume"), by_id(initial, "total_volume"))


def test_api_disabled_and_slow_drag(tmp_path):
    settings = read_model(PAIR)
    law = FiniteVoronoi.read(settings.pop("finite_voronoi"))
    initial, reference = run(tmp_path, "enabled", PAIR)
    model = Model(settings=settings, finite_voronoi=replace(law, drag_pN_min_per_um=2*law.drag_pN_min_per_um))
    path = tmp_path / "slow.yaml"
    path.write_text(model.to_yaml())
    _, slow = run(tmp_path, "slow", path, "--snapshot-format", "legacy")
    off = tmp_path / "off.yaml"
    write_model(settings, off)
    _, disabled = run(tmp_path, "disabled", off)
    np.testing.assert_array_equal(by_id(disabled, "position"), by_id(initial, "position"))
    assert by_id(reference, "position")[1, 0] < by_id(slow, "position")[1, 0] < by_id(disabled, "position")[1, 0]


@pytest.mark.parametrize("change", ["negative", "unknown", "missing", "coincident", "overdraw", "active_drag"])
def test_bad_sheet_input(tmp_path, change):
    config = read_model(PAIR)
    law = config["finite_voronoi"]
    if change == "negative":
        law["alignment_per_min"] = -1
    elif change == "active_drag":
        law["normal_drag_pN_min_per_um"] = -1
    elif change == "overdraw":
        law["edge_propulsion_fraction"] = 1.1
    elif change == "unknown":
        law["radius"] = law["radius_um"]
    elif change == "missing":
        del law["drag_pN_min_per_um"]
    else:
        cells = config["initial_conditions"]["cell_positions"]["cells"]
        cells[1]["position_um"] = list(cells[0]["position_um"])
    path = tmp_path / "bad.yaml"
    write_model(config, path)
    if change != "coincident":
        with pytest.raises((TypeError, ValueError)):
            Model.from_yaml(path)
    result = launch(CLI, path, "--run-dir", tmp_path / "invalid", "--snapshots", "on")
    diagnostic = "drag_pN_min_per_um" if change == "missing" else "finite_voronoi"
    assert result.returncode != 0 and diagnostic in result.stderr + result.stdout


@pytest.mark.parametrize("drag", [0, 200])
def test_division_rebuilds_neighbors_after_restart(tmp_path, drag):
    data = read_model(PAIR)
    data["finite_voronoi"]["normal_drag_pN_min_per_um"] = drag
    cell = data["cell_definitions"][0]["phenotype"]
    transition = cell["cycle"]["phase_transition_rates"][0]
    transition.update(value=4, fixed_duration=True)
    data["finite_voronoi"]["perimeter_modulus_pN_per_um"] = 1
    data["overall"]["max_time"] = 0.45
    path = tmp_path / "division.yaml"
    write_model(data, path)
    checkpoint = tmp_path / "state.pc"
    _, final = run(tmp_path, "continuous", path, "--capacity", "16",
                   "--checkpoint", checkpoint, "--checkpoint-interval", "0.25")
    assert final.cell_count > 2
    resumed = tmp_path / "restored"
    restored = launch(CLI, path, "--capacity", "16", "--run-dir", resumed, "--snapshots", "on",
                      "--resume", checkpoint)
    assert restored.returncode == 0, restored.stderr + restored.stdout
    end = Snapshot(resumed / "final.json")
    for key in ("ID", "position", "total_volume", "sheet_area_um2", "sheet_neighbors", "sheet_elastic_force_pN",
                "sheet_step_velocity_um_min"):
        np.testing.assert_array_equal(by_id(final, key), by_id(end, key))
    assert np.all(by_id(end, "sheet_neighbors") > 0)
    assert np.sum(by_id(end, "sheet_neighbors")) % 2 == 0
    f = by_id(end, "sheet_elastic_force_pN")
    np.testing.assert_allclose(f.sum(axis=0), 0, atol=1e-4 * np.max(abs(f)))


def test_alignment_rotates_active_direction_without_creating_speed(tmp_path):
    data = read_model(PAIR)
    data["overall"]["max_time"] = .04  # Exactly one 0.05 min step.
    data["cell_definitions"][0]["phenotype"]["motility"] = dict(
        speed=.5, persistence_time=.05, migration_bias=0, options=dict(enabled=True, use_2D=True))
    path = tmp_path / "alignment.yaml"
    write_model(data, path)
    start, unaligned = run(tmp_path, "unaligned", path)
    law = replace(FiniteVoronoi.read(data.pop("finite_voronoi")), alignment_per_min=20)
    path.write_text(Model(settings=data, finite_voronoi=law).to_yaml())
    _, aligned = run(tmp_path, "aligned", path)
    assert aligned.simulation_time == pytest.approx(.05)
    drive = by_id(unaligned, "motility_vector")[:, :2]
    velocity = drive + by_id(start, "sheet_elastic_force_pN") / law.drag_pN_min_per_um
    angle = np.arctan2(drive[:, 0]*velocity[:, 1]-drive[:, 1]*velocity[:, 0], (drive*velocity).sum(1))
    rotate = np.exp(1j*angle*(1-math.exp(-1)))
    expected = (drive[:, 0]+1j*drive[:, 1])*rotate
    actual = by_id(aligned, "motility_vector")[:, :2]
    np.testing.assert_allclose(actual, np.c_[expected.real, expected.imag], atol=2e-6)
    np.testing.assert_allclose(np.linalg.norm(actual, axis=1), .5, atol=2e-6)
    assert not np.array_equal(by_id(aligned, "position"), by_id(unaligned, "position"))



def test_contact_drag_slows_only_normal_relative_motion(tmp_path):
    data = read_model(PAIR)
    data["overall"]["max_time"] = .04
    data["cell_definitions"][0]["phenotype"]["motility"] = dict(
        speed=.5, persistence_time=.05, migration_bias=0, options=dict(enabled=True, use_2D=True))
    law = FiniteVoronoi.read(data["finite_voronoi"])
    path = tmp_path / "resistance.yaml"
    write_model(data, path)
    start, free = run(tmp_path, "free", path)
    initial = by_id(start, "position")[:, :2]
    separation = initial[1, 0] - initial[0, 0]
    length = math.sqrt((2*law.radius_um)**2 - separation**2)
    v = by_id(free, "sheet_step_velocity_um_min")
    for index, drag in enumerate([0, 120, 2400]):
        data["finite_voronoi"]["normal_drag_pN_min_per_um"] = drag
        if index == 2:
            changed = replace(law, normal_drag_pN_min_per_um=drag)
            path.write_text(Model(settings=data, finite_voronoi=changed).to_yaml())
        else:
            write_model(data, path)
        _, end = run(tmp_path, f"drag-{drag}", path)
        expected = v.copy()
        ratio = 1 + 2*drag*length/(separation*law.drag_pN_min_per_um)
        mean = v[:, 0].mean()
        expected[:, 0] = mean + (v[:, 0]-mean)/ratio
        np.testing.assert_allclose(by_id(end, "sheet_step_velocity_um_min"), expected, atol=2e-6)
        np.testing.assert_array_equal(by_id(end, "motility_vector"), by_id(free, "motility_vector"))
        # The established Adams-Bashforth startup uses zero previous velocity.
        np.testing.assert_allclose(by_id(end, "position")[:, :2], initial + 1.5*expected*.05, atol=1.1e-5)
        if not drag:
            np.testing.assert_array_equal(by_id(end, "position"), by_id(free, "position"))


def test_damped_sheet_conserves_force_torque_and_dissipates(tmp_path):
    data = read_model(PAIR)
    data["overall"]["max_time"] = .04
    data["finite_voronoi"].update(normal_drag_pN_min_per_um=900, edge_propulsion_fraction=.75)
    data["initial_conditions"]["cell_positions"]["cells"] = [
        {"position_um": [x, y, 0]} for x, y in [(-8, -4), (2, -7), (1, 4), (12, 0), (35, 32)]
    ]
    path = tmp_path / "network.yaml"
    write_model(data, path)
    start, end = run(tmp_path, "network", path)
    p = by_id(start, "position")[:, :2].astype(float)
    # The plate advances once before movement, while the shape is still the
    # opening one. Use the analytic load after that interval for the drive.
    target = 200 * 1000 * .05 * 6 / (1+6/5) * .5
    load = target + (1000-target)*math.exp(-.05/2)
    np.testing.assert_allclose(by_id(end, "plate_traction_pN"), load, rtol=1e-6)
    f = by_id(start, "sheet_elastic_force_pN").astype(float) + by_id(start, "sheet_edge_drive_pN")*(load/1000)
    v = by_id(end, "sheet_step_velocity_um_min").astype(float)
    residual = f - 200*v
    np.testing.assert_allclose(residual.sum(0), 0, atol=1e-3)
    np.testing.assert_allclose((p[:, 0]*residual[:, 1]-p[:, 1]*residual[:, 0]).sum(), 0, atol=.02)
    assert (v*residual).sum() > 0
    np.testing.assert_array_equal(v[-1], 0)


def polygon_energy(points, law, volume):
    # Independent reference: clip finely sampled disks to the nearest-center
    # half-planes, use the shoelace formula, then difference the total energy.
    theta = np.linspace(0, math.tau, 4096, endpoint=False)
    disk = law.radius_um * np.c_[np.cos(theta), np.sin(theta)]
    total = 0.0
    for i, origin in enumerate(points):
        polygon = disk
        for j, center in enumerate(points):
            if i == j:
                continue
            direction = center - origin
            distance = polygon @ direction - (direction @ direction) / 2
            inside = distance <= 0
            switches = inside != np.roll(inside, 1)
            before = np.roll(polygon, 1, axis=0)[switches]
            last = np.roll(distance, 1)[switches]
            cuts = before + (polygon[switches] - before) * (last / (last - distance[switches]))[:, None]
            polygon = np.insert(polygon[inside], np.cumsum(inside)[switches] - inside[switches], cuts, axis=0)
        x, y = polygon.T
        area = (x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2
        perimeter = np.linalg.norm(polygon - np.roll(polygon, 1, axis=0), axis=1).sum()
        target = volume[i] / law.preferred_height_um
        total += law.area_modulus_pN_per_um3 * (area - target)**2 / 2
        total += law.perimeter_modulus_pN_per_um * (perimeter - law.preferred_shape_index * math.sqrt(target))**2 / 2
    return total


def test_asymmetric_energy_gradient(tmp_path):
    data = read_model(PAIR)
    data["finite_voronoi"]["perimeter_modulus_pN_per_um"] = 7
    law = FiniteVoronoi.read(data["finite_voronoi"])
    data["initial_conditions"]["cell_positions"]["cells"] = [
        {"position_um": [x, y, 0]} for x, y in [(-8, -4), (2, -7), (1, 4), (12, 0)]
    ]
    path = tmp_path / "asymmetric.yaml"
    write_model(data, path)
    initial, final = run(tmp_path, "asymmetric", path)
    coords = by_id(initial, "position")[:, :2].astype(float)
    volume = by_id(initial, "total_volume").astype(float)
    expected = np.empty_like(coords)
    for ij in np.ndindex(coords.shape):
        h = np.zeros_like(coords)
        h[ij] = 0.002
        expected[ij] = (polygon_energy(coords-h, law, volume) - polygon_energy(coords+h, law, volume)) / (2*h[ij])
    forces = by_id(initial, "sheet_elastic_force_pN")
    np.testing.assert_allclose(forces, expected, atol=.2, rtol=.002)
    np.testing.assert_allclose(forces.sum(axis=0), 0, atol=.01)
    end = by_id(final, "position")[:, :2].astype(float)
    assert polygon_energy(end, law, volume) < polygon_energy(coords, law, volume)



def test_exposed_edge_drive_uses_basal_load_and_local_geometry(tmp_path):
    data = read_model(PAIR)
    law = FiniteVoronoi.read(data.pop("finite_voronoi"))
    active = replace(law, area_modulus_pN_per_um3=0, edge_propulsion_fraction=1)
    path = tmp_path / "rim.yaml"
    path.write_text(Model(settings=data, finite_voronoi=active).to_yaml())
    start, end = run(tmp_path, "rim", path)
    pos = by_id(start, "position")
    load = by_id(start, "plate_traction_pN")
    contact = by_id(start, "sheet_perimeter_um") - by_id(start, "sheet_free_edge_um")
    force = load * contact / by_id(start, "sheet_perimeter_um")
    drive = by_id(start, "sheet_edge_drive_pN")
    np.testing.assert_allclose(drive, [[-force[0], 0], [force[1], 0]], atol=.001)
    assert by_id(end, "position")[1, 0] > pos[1, 0]
    path.write_text(Model(settings=data, finite_voronoi=replace(active, edge_propulsion_fraction=0)).to_yaml())
    _, fixed = run(tmp_path, "no-drive", path)
    np.testing.assert_allclose(by_id(fixed, "position"), pos, atol=.0001)
    data["initial_conditions"]["cell_positions"]["cells"] = [
        {"position_um": [x, y, 0]} for x, y in [(0, 0), (-12, 0), (12, 0), (0, -12), (0, 12), (36, 0)]
    ]
    path.write_text(Model(settings=data, finite_voronoi=active).to_yaml())
    frame, _ = run(tmp_path, "interior", path)
    np.testing.assert_array_equal(by_id(frame, "sheet_neighbors")[[0, -1]], [4, 0])
    np.testing.assert_allclose(by_id(frame, "sheet_free_edge_um")[0], 0, atol=.0001)
    np.testing.assert_allclose(by_id(frame, "sheet_edge_drive_pN")[[0, -1]], 0, atol=.001)
    assert np.linalg.norm(by_id(frame, "sheet_edge_drive_pN")[1]) > 0
