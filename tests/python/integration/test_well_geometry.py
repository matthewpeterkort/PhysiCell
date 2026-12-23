"""Close pulse, reaction and cell balances on the same measured footprint."""

import csv
import math
from dataclasses import replace

import numpy as np
import pytest
from physical_fixtures import geometry_model
from physicell import (
    InlinePositions,
    LiquidEvent,
    Model,
    PlateSurface,
    Snapshot,
    SurfaceGas,
    WellFluid,
    WellGeometry,
)
from physicell.fluid import liquid_receipts
from physicell.study_profiles import read_input
from physicell.well_observations import local_field_readings
from renewal_fixtures import paired_study, renewal_with_tracer
from resident_cases import ROOT, launch, read_model, write_model
from resident_well import simulate
from well_cases import frames, run_case

pytestmark = pytest.mark.gpu
GEOMETRY_CONFIG = ROOT / "tests/fixtures/wells/recipes.yaml#geometry-controls"
MEASURED = ROOT / "tests/fixtures/wells/native/meniscus.yaml"
CLI = ROOT / "project_gpu"


def test_measured_capacity_is_used_for_uptake_and_release(tmp_path):
    f = simulate(MEASURED, tmp_path / "measured")
    first = Snapshot(tmp_path / "measured/output00000001.json")
    np.testing.assert_allclose(first.fields()[:, 3], [5e5, 15e5, 0])
    np.testing.assert_allclose(first.cell_column("metabolic_uptake_glucose"), [0.5, 1.5])
    np.testing.assert_allclose(first.cell_column("atp_total"), [1, 3], rtol=1e-6)
    np.testing.assert_array_equal(f.cell_column("atp_total"), 0)
    np.testing.assert_allclose(f.substrate("lactate"), [0.002, 0.002, 0], rtol=1e-6)
    assert f.well_material_fmol()["field"]["lactate"] == pytest.approx(4)
    data = read_model(MEASURED)
    data["well_fluid"]["geometry"]["depths_um"] = [150, 50, 0]
    run_case(tmp_path / "reverse", CLI, Model(settings=data), 8)
    image = Snapshot(tmp_path / "reverse/native/output00000001.json")
    np.testing.assert_allclose(image.cell_column("atp_total"), [3, 1], rtol=1e-6)


@pytest.mark.parametrize("scheduled", [False, True])
def test_narrow_wet_edge_has_a_single_transport_address(tmp_path, scheduled):
    # This spacing from an integrated disk places the last two wet ticks in
    # the next (dry) motion bin if the field width is rounded to float32.
    dx = 196.73963037463741
    data = read_input(MEASURED)
    data["domain"].update(x_max=4 * dx, y_max=dx, dx=dx, dy=dx)
    data["well_fluid"].update(initial_ml=3 * dx**2 * 100e-12,
                              geometry=dict(shape="measured", depths_um=[100, 100, 100, 0]))
    cells = tmp_path / "edge.csv"
    cells.write_text(f"x,y,z,type\n{3 * dx - 0.00002},50,0,probe\n")
    if scheduled:
        del data["initial_conditions"]
        data["cell_insertions"] = [dict(time=0, positions=str(cells))]
        path = tmp_path / "scheduled.yaml"
        write_model(data, path)
        simulate(path, tmp_path / "native")
    else:
        data["initial_conditions"]["cell_positions"] = dict(type="csv", enabled=True, folder=str(tmp_path), filename=cells.name)
        run_case(tmp_path / "case", CLI, Model(settings=data), 8)
    native = tmp_path / "native" if scheduled else tmp_path / "case/native"
    first = Snapshot(native / "output00000001.json")
    np.testing.assert_array_equal(first.cell_liquid_columns(), [2])
    np.testing.assert_allclose(first.cell_column("atp_total"), [5], rtol=1e-6)
    expected = 0.001 - 2.5e3 / (dx**2 * 100)
    np.testing.assert_allclose(first.substrate("glucose"), [0.001, 0.001, expected, 0], rtol=1e-6)
    sample, = local_field_readings(first, "edge", np.array([True]), ["glucose"])
    assert sample["concentration_mM"] == pytest.approx(expected)
    payload = native / first.metadata["well_fluid"]["cell_columns"]["file"]
    payload.write_bytes((3).to_bytes(4, "little"))
    with pytest.raises(ValueError, match="wet column"):
        first.cell_liquid_columns()


def test_weighted_finite_volume_diffusion_and_closed_wall(tmp_path):
    data = read_model(MEASURED)
    del data["initial_conditions"]
    fields = data["microenvironment_setup"]["substrates"]
    fields[0]["physical_parameter_set"]["diffusion_coefficient"] = 1000
    fields[0]["initial_condition"] = 0
    field_names = {f["name"]: 0 for f in fields}
    label = LiquidEvent(time=0, withdraw_ml=1e-7, add_ml=1e-7, evaporate_ml=0,
                        withdrawal_mask=(1, 0, 0), addition_mask=(1, 0, 0), fresh_mM={**field_names, "glucose": 1})
    program = replace(WellFluid.read(data["well_fluid"]), events=(label,))
    final = run_case(tmp_path / "pulse", CLI, Model(settings=data, well_fluid=program), 8)
    first = Snapshot(tmp_path / "pulse/native/output00000001.json")
    # A 100 x 50 face and 100 µm between centers. Conductance 50,000 µm³/min.
    vol = np.diag([5e5, 15e5])
    delta = np.array([[1, -1], [-1, 1]]) * 5e4
    reference = np.linalg.solve(vol + delta, np.array([1e5, 0]))
    np.testing.assert_allclose(first.substrate("glucose"), [*reference, 0], rtol=2e-6)
    assert final.well_material_fmol()["field"]["glucose"] == pytest.approx(100)
    with pytest.raises(ValueError, match="wet"):
        invalid = replace(label, addition_mask=(0, 0, 1))
        Model(settings=data, well_fluid=replace(program, events=(invalid,))).validate()


def test_gas_and_evaporation_use_wet_area_and_preserve_restart(tmp_path):
    data = read_model(MEASURED)
    del data["initial_conditions"]
    data["overall"].update(max_time=4.5)
    gas = SurfaceGas(substrate="oxygen", equilibrium_mM=0.25, velocity_um_per_min=10)
    evaporation = LiquidEvent(time=1, withdraw_ml=0, evaporate_ml=1e-7, add_ml=0,
                              fresh_mM={}, evaporation_mask=(0, 0, 0, 1, 0, 0))
    p = replace(WellFluid.read(data["well_fluid"]), layers=2, surface_gases=(gas,), events=(evaporation,))
    model = Model(settings=data, well_fluid=p)
    full = run_case(tmp_path / "film", CLI, model, 8, checkpoint=3)
    path = tmp_path / "film/native"
    first = Snapshot(path / "output00000001.json")
    depth = np.array([25., 75.])
    np.testing.assert_allclose(first.fields()[:, 2], [12.5, 37.5, 0, 37.5, 112.5, 0], rtol=1e-6)
    np.testing.assert_allclose(first.substrate("oxygen")[3:5], -0.25 * np.expm1(-10 / depth), rtol=1e-6)
    assert full.voxel_volumes_um3().sum() == pytest.approx(1.9e6)
    assert full.well_material_fmol()["field"]["glucose"] == pytest.approx(2)
    assert full.well_material_fmol()["field"]["oxygen"] == pytest.approx(
        full.metadata["well_fluid"]["gas_net_fmol"]["oxygen"])
    liquid_receipts(path / "medium_events.csv", model, Snapshot(path / "initial.json"))
    restored = run_case(tmp_path / "replay", CLI, model, 8, resume=tmp_path / "film/state.pc")
    np.testing.assert_array_equal(full.fields(), restored.fields())
    assert full.metadata["well_fluid"] == restored.metadata["well_fluid"]


def test_disk_generated_cells_motion_and_no_leakage(tmp_path):
    read_input(GEOMETRY_CONFIG)
    model = geometry_model(GEOMETRY_CONFIG, "disk", 17, 1, 0)
    model.settings["user_parameters"]["number_of_cells"]["value"] = 64
    p = model.settings["cell_definitions"][0]["phenotype"]
    p["motility"] = dict(speed=100, persistence_time=2, migration_bias=0, options=dict(enabled=True, use_2D=True))
    model.settings["overall"]["max_time"] = 7.5
    final = run_case(tmp_path / "disk", CLI, model, 128)
    x0 = next(frames(tmp_path / "disk")).cell_column("position")
    assert (x0 != final.cell_column("position")).any()
    for f in frames(tmp_path / "disk"):
        volumes = f.voxel_volumes_um3()
        assert volumes.sum() == pytest.approx(math.pi * 400**2 * 100)
        xy = f.cell_column("position")[:, :2]
        assert len(xy) == 64 and f.well_mask(xy[:, 0], xy[:, 1]).all()
        assert not f.well_mask(np.array([399]), np.array([399])).any()
        np.testing.assert_array_equal(f.substrate("tracer")[volumes == 0], 0)
        np.testing.assert_allclose(f.substrate("marker")[volumes > 0], 0.001, rtol=1e-6)
        assert f.well_material_fmol()["field"]["tracer"] == pytest.approx(100 if f.simulation_time else 0, rel=2e-6)


@pytest.mark.parametrize("how", ("initial", "scheduled", "negative", "volume"))
def test_rejects_bad_geometry_and_outside_placements(tmp_path, how):
    model = read_model(MEASURED)
    cells = tmp_path / "dry.csv"
    cells.write_text("x,y,z,type\n250,50,0,probe\n")
    if how == "initial":
        model["initial_conditions"]["cell_positions"] = dict(type="csv", enabled=True, folder=str(tmp_path), filename=cells.name)
    elif how == "scheduled":
        model["cell_insertions"] = [dict(time=1, positions=str(cells))]
    elif how == "negative":
        model["well_fluid"]["geometry"]["depths_um"] = [-1, 201, 0]
    else:
        model["well_fluid"]["initial_ml"] = 3e-6
    if how in ("volume", "negative"):
        with pytest.raises(ValueError):
            Model(settings=model).validate()
    path = tmp_path / "invalid.yaml"
    write_model(model, path)
    result = launch(CLI, path, "--run-dir", tmp_path / "bad", "--snapshots", "off", "--capacity", "8", timeout=60)
    assert result.returncode and any(k in result.stderr for k in ("wet well", "depths", "capacity"))


def test_dry_strip_cannot_be_crossed_in_one_movement(tmp_path):
    m = read_model(MEASURED)
    del m["initial_conditions"]
    m["well_fluid"]["geometry"]["depths_um"] = [100, 0, 100]
    m["user_parameters"]["number_of_cells"]["value"] = 96
    p = m["cell_definitions"][0]["phenotype"]
    p["mechanics"] = dict(cell_cell_adhesion_strength=0, cell_cell_repulsion_strength=0,
                          relative_maximum_adhesion_distance=1)
    p["motility"] = dict(speed=120, persistence_time=2, migration_bias=0, options=dict(enabled=True, use_2D=True))
    m["overall"]["max_time"] = 7.5
    run_case(tmp_path / "strip", CLI, Model(settings=m), 128)
    path = frames(tmp_path / "strip")
    start = next(path).cell_column("position")[:, 0]
    assert (start < 100).any() and (start > 200).any()
    for f in path:
        x = f.cell_column("position")[:, 0]
        assert ((x < 100) | (x >= 200)).all()
        np.testing.assert_array_equal(x < 100, start < 100)


def test_disk_in_renewal_study_preserves_requested_grid_and_footprint(tmp_path):
    d = read_input(ROOT / "tests/fixtures/wells/recipes.yaml#disk-controls")
    study = paired_study(d["compound"])
    for profile in d["profiles"]:
        study = study.with_profile(ROOT / profile)
    study = renewal_with_tracer(profile=ROOT / d["tracer_profile"], study=study)
    protocol = study.protocol
    positions = InlinePositions(**d["positions"])
    cell_count = sum(1 for _ in csv.DictReader(positions.csv_data.splitlines()))
    gas = SurfaceGas.read(d["surface_gases"][0])
    protocol = replace(protocol, positions=positions, plated_cells=cell_count,
                       end_min=d["end_min"], exchanges=tuple(e for e in protocol.exchanges if e.time_min < d["end_min"]),
                       liquid_events=tuple(LiquidEvent.read(op) for op in d["liquid_events"]),
                       wells=tuple(w for w in protocol.wells if w.name == w.control),
                       geometry=WellGeometry.read(d["geometry"]), plate_surface=PlateSurface.read(d["plate_surface"]),
                       mesh_xy=tuple(d["mesh_xy"]), volumes_ml=(d["volumes_ml"][0],),
                       liquid_layers=d["layers"][0], surface_gases=(gas,))
    study = replace(study, protocol=protocol, observation=replace(study.observation, holdouts=(), interval_min=d["interval_min"]))
    case = next(study.resolve())
    f = run_case(tmp_path / "round", CLI, case.model, 16)
    assert tuple(map(len, f.mesh.coordinates)) == (9, 9, 1)
    assert f.metadata["well_fluid"]["events_applied"] == 5
    assert f.voxel_volumes_um3().sum() == pytest.approx(960000)
    assert f.cell_column("plate_attached").all()
    assert f.well_material_fmol()["intracellular"]["chemical_pool_retained_tracer"] > 0
    assert f.metadata["well_fluid"]["area_um2"] == pytest.approx(study.protocol.area_um2)
