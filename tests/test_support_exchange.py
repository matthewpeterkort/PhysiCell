"""Support-footprint reference checks and native CUDA mesh-defect regression."""

import copy
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml
from physicell import Metabolism, MichaelisMenten, Snapshot

from examples.metabolism import hybrid_3d as hybrid
from examples.metabolism import support_exchange as support
from examples.metabolism.transport_step import membrane_step

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "examples/metabolism/model.yaml"
# Spherical reference for a single 2494 um^3 support; used only as a sanity
# comparison because the native footprint is an equal-volume clipped cube.
SPHERICAL_SANITY_FMOL = 12.2756


def _metabolism(support_footprint: bool):
    return Metabolism(
        uptake=[MichaelisMenten(substrate="glucose", max_rate=4.272, half_saturation=0.092)],
        support_footprint=support_footprint)


def test_typed_support_footprint_setting():
    disabled = _metabolism(False)
    enabled = _metabolism(True)
    assert disabled.support_footprint is False
    assert enabled._settings()["support_footprint"] is True
    with pytest.raises(TypeError):
        Metabolism(support_footprint=1)
    with pytest.raises(ValueError, match="mutually exclusive"):
        Metabolism(
            uptake=[MichaelisMenten(substrate="glucose", max_rate=4.272, half_saturation=0.092)],
            support_footprint=True, share_voxel_response=True)


def test_support_reference_limiting_checks_and_approach_comparison():
    comparison = support.approach_comparison()
    assert comparison["20.0"]["cube_overlap"]["voxels"] == 1
    assert comparison["5.0"]["cube_overlap"]["voxels"] < comparison["5.0"]["gaussian_center_quadrature"]["voxels"]
    assert comparison["2.5"]["cube_overlap"]["effective_volume_um3"] < comparison["5.0"]["cube_overlap"]["effective_volume_um3"]
    volumes = np.full((2, 1, 1), 1000.0)
    concentrations = np.zeros((2, 1, 1))
    concentrations[1] = 0.8
    rich_only = support.SupportWeights(((1, 0, 0),), (1.0,), 1000.0)
    _, rich_flux, _ = support.conservative_support_step(concentrations, volumes, [rich_only], [0.32], 0.25)
    realized = []
    for depleted_weight in (0.1, 0.01, 0.001, 0.0):
        cell = support.SupportWeights(((0, 0, 0), (1, 0, 0)),
                                      (depleted_weight, 1.0 - depleted_weight), 1000.0)
        _, flux, residual = support.conservative_support_step(
            concentrations, volumes, [cell], [0.32], 0.25)
        assert residual == pytest.approx(0.0, abs=1e-12)
        realized.append(flux[0])
    assert realized[-1] == pytest.approx(rich_flux[0])
    assert realized[0] <= realized[1] <= realized[2] <= realized[-1]
    assert abs(realized[2] - realized[-1]) < 0.001
    shared = support.SupportWeights(((0, 0, 0), (1, 0, 0)), (0.5, 0.5), 1000.0)
    concentrations[:] = 0.2
    new_alone, flux_alone, _ = support.conservative_support_step(
        concentrations, volumes, [shared], [1.0], 0.25)
    new_neighbor, flux_neighbor, _ = support.conservative_support_step(
        concentrations, volumes, [shared, shared], [1.0, 0.0], 0.25)
    assert flux_neighbor[0] == pytest.approx(flux_alone[0])
    assert flux_neighbor[1] == 0.0
    np.testing.assert_allclose(new_alone, new_neighbor)
    scarce_new, scarce_flux, scarce_residual = support.conservative_support_step(
        np.full((2, 1, 1), 0.02), volumes, [shared, shared], [3.0, 3.0], 0.25)
    assert scarce_flux[0] == pytest.approx(scarce_flux[1])
    assert np.all(scarce_new >= 0.0)
    assert scarce_residual == pytest.approx(0.0, abs=1e-12)


def _cell(name, identifier, *, membrane=False, null=False):
    base = yaml.safe_load(BASE.read_text())
    cell = copy.deepcopy(base["cell_definitions"][0])
    cell["name"] = name
    cell["ID"] = identifier
    phenotype = cell["phenotype"]
    phenotype["volume"] = {"total": 2494.0, "fluid_fraction": 0.75, "nuclear": 540.0}
    phenotype["cycle"] = {"code": 5, "phase_transition_rates": [
        {"start_index": 0, "end_index": 0, "fixed_duration": False, "value": 0.0}]}
    phenotype["death"] = [{"code": 100, "name": "apoptosis", "death_rate": 0},
                          {"code": 101, "name": "necrosis", "death_rate": 0}]
    phenotype["motility"] = {"options": {"enabled": False}}
    phenotype["mechanics"] = {"cell_cell_repulsion_strength": 0, "cell_cell_adhesion_strength": 0}
    if null:
        phenotype["metabolism"] = {"uptake": [], "support_footprint": True}
    else:
        metabolism = {
            "uptake": [{"substrate": "glucose", "max_rate": 4.272, "half_saturation": 0.092}],
            "support_footprint": True,
        }
        if membrane:
            metabolism["membrane"] = [
                {"substrate": "glucose", "kin": 83.4, "kout": 83.4, "initial_concentration": 0.0}]
        phenotype["metabolism"] = metabolism
    return cell


def _model(*, dx=10.0, dt=0.25, duration=1.0, glucose=0.8, cells="HCT116",
           types=None, membrane=True, support_footprint=True, membrane_initial=0.0,
           diffusion=100.0, extra_substrates=None):
    model = yaml.safe_load(BASE.read_text())
    model["domain"] = {"x_min": -30, "x_max": 30, "y_min": -30, "y_max": 30,
                       "z_min": -30, "z_max": 30, "dx": dx, "dy": dx, "dz": dx, "use_2D": False}
    model["overall"] = {"max_time": duration - dt, "time_units": "min", "space_units": "micron",
                        "dt_diffusion": dt, "dt_phenotype": dt, "dt_mechanics": dt}
    model["save"] = {"folder": "run", "full_data": {"interval": dt, "enable": True}}
    model["options"] = {"random_seed": 17, "disable_automated_spring_adhesions": True}
    substrates = [{"name": "glucose", "units": "mM", "initial_condition": glucose,
                   "physical_parameter_set": {"diffusion_coefficient": diffusion, "decay_rate": 0}}]
    if extra_substrates:
        substrates.extend(extra_substrates)
    model["microenvironment_setup"]["substrates"] = substrates
    model["microenvironment_setup"]["options"] = {}
    if types is None:
        types = [_cell("HCT116", 0, membrane=membrane, null=False)]
        types[0]["phenotype"]["metabolism"] = {
            "uptake": [{"substrate": "glucose", "max_rate": 4.272, "half_saturation": 0.092}],
        }
        if membrane:
            types[0]["phenotype"]["metabolism"]["membrane"] = [
                {"substrate": "glucose", "kin": 83.4, "kout": 83.4,
                 "initial_concentration": membrane_initial}]
        if support_footprint:
            types[0]["phenotype"]["metabolism"]["support_footprint"] = True
    model["cell_definitions"] = types
    model["initial_conditions"] = {"cell_positions": {
        "enabled": True, "type": "csv", "folder": "", "filename": "cells.csv"}}
    model["user_parameters"]["number_of_cells"]["value"] = 0
    return model, cells


def _run(directory: Path, model: dict, cells_text: str, *, capacity: int = 64):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "cells.csv").write_text(cells_text)
    model["initial_conditions"]["cell_positions"]["folder"] = str(directory.resolve())
    model["save"]["folder"] = str(directory / "run")
    (directory / "model.yaml").write_text(yaml.safe_dump(model, sort_keys=False))
    process = subprocess.run(
        [str(ROOT / "project_gpu"), str(directory / "model.yaml"), "--run-dir", str(directory / "run"),
         "--snapshots", "on", "--snapshot-format", "compact", "--capacity", str(capacity)],
        cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert process.returncode == 0, process.stderr[-2000:] + process.stdout[-1000:]
    frames = [Snapshot(path) for path in sorted((directory / "run").glob("output*.json"))]
    initial = Snapshot(directory / "run/initial.json")
    return frames, initial


def _budget(frames, initial, *, dt: float, initial_glucose: float):
    scale = frames[0].mesh.voxel_volume / 1000.0
    voxels = frames[0].fields().shape[0]
    count = initial.cell_count
    initial_pool = (float(np.sum(initial.cell_column("intracellular_glucose") *
                                 initial.cell_column("total_volume") * 1e-3))
                    if count else 0.0)
    cumulative = 0.0
    max_residual = 0.0
    for frame in frames:
        if count:
            cumulative += float(np.sum(frame.cell_column("metabolic_consumption_glucose"))) * dt
            pool = float(np.sum(frame.cell_column("intracellular_glucose") *
                                frame.cell_column("total_volume") * 1e-3))
        else:
            pool = 0.0
        field = float(np.sum(frame.substrate("glucose"))) * scale
        assert float(np.min(frame.substrate("glucose"))) >= -1e-12
        max_residual = max(max_residual, abs(field + pool + cumulative -
                                             (initial_glucose * voxels * scale + initial_pool)))
    return max_residual


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for support exchange")
def test_native_support_matches_same_geometry_one_step_oracle(tmp_path):
    bounds = (-30.0, 30.0, -30.0, 30.0, -30.0, 30.0)
    spacing = (10.0, 10.0, 10.0)
    weights = support.cube_support_weights((0.0, 0.0, 0.0), 2494.0, bounds, spacing)
    voxel_volume = 1000.0
    per_fmol_support = sum(w * w * (1000.0 / voxel_volume) for w in weights.weights)
    _, xs, fluxes, consumptions = membrane_step(
        external=0.8, amounts=[0.0], volumes=[2494.0], kin=83.4, kout=83.4,
        uptake_max=[4.272], half_saturation=0.092, dt=0.25,
        concentration_per_fmol=per_fmol_support)
    initial_field = np.full((6, 6, 6), 0.8)
    expected_field, realized, residual = support.conservative_support_step(
        initial_field, np.full((6, 6, 6), voxel_volume), [weights], [fluxes[0]], 0.25)
    assert residual == pytest.approx(0.0, abs=1e-12)
    assert realized[0] == pytest.approx(fluxes[0])
    model, _ = _model(dx=10.0, duration=0.5, diffusion=0.0, support_footprint=True)
    frames, _ = _run(tmp_path / "one-step", model, "x,y,z,type,volume\n0,0,0,HCT116,2494\n")
    frame = next(frame for frame in frames if frame.simulation_time == pytest.approx(0.25))
    native_field = frame.substrate("glucose").reshape((6, 6, 6), order="F")
    np.testing.assert_allclose(native_field, expected_field, rtol=1e-5, atol=1e-6)
    assert frame.cell_column("metabolic_uptake_glucose")[0] == pytest.approx(fluxes[0], rel=1e-4, abs=1e-5)
    assert frame.cell_column("metabolic_consumption_glucose")[0] == pytest.approx(
        consumptions[0], rel=1e-4, abs=1e-5)
    assert frame.cell_column("intracellular_glucose")[0] == pytest.approx(xs[0], rel=1e-4, abs=1e-5)


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for support exchange")
def test_native_support_refinement_center_offset_half_step_and_budget(tmp_path):
    center = "x,y,z,type,volume\n0,0,0,HCT116,2494\n"
    offset = "x,y,z,type,volume\n5,3,2,HCT116,2494\n"

    def cumulative(frames, dt):
        return sum(float(np.sum(frame.cell_column("metabolic_consumption_glucose"))) * dt
                   for frame in frames)

    support_values = {}
    legacy_values = {}
    for dx in (20.0, 15.0, 10.0, 5.0):
        model, _ = _model(dx=dx, duration=3.75, support_footprint=True)
        frames, initial = _run(tmp_path / f"support-dx{dx:g}", model, center)
        support_values[dx] = cumulative(frames, 0.25)
        residual = _budget(frames, initial, dt=0.25, initial_glucose=0.8)
        initial_amount = 0.8 * frames[0].fields().shape[0] * frames[0].mesh.voxel_volume / 1000.0
        assert residual < 1e-4 and residual / initial_amount < 1e-6
        if dx in (20.0, 10.0, 5.0):
            legacy_model, _ = _model(dx=dx, duration=3.75, support_footprint=False)
            legacy_frames, _ = _run(tmp_path / f"legacy-dx{dx:g}", legacy_model, center)
            legacy_values[dx] = cumulative(legacy_frames, 0.25)
    # Spherical oracle is only a loose sanity band, not an exact target.
    assert max(abs(value - SPHERICAL_SANITY_FMOL) for value in support_values.values()) < 1.2
    support_spread = max(support_values.values()) - min(support_values.values())
    legacy_spread = max(legacy_values.values()) - min(legacy_values.values())
    assert support_spread < 0.25 * legacy_spread
    assert abs(legacy_values[5.0] - SPHERICAL_SANITY_FMOL) > 5.0
    assert support_values[20.0] == pytest.approx(legacy_values[20.0], abs=1e-4)
    offset_model, _ = _model(dx=10.0, duration=3.75, support_footprint=True)
    offset_frames, _ = _run(tmp_path / "support-offset-dx10", offset_model, offset)
    offset_value = cumulative(offset_frames, 0.25)
    assert abs(offset_value - SPHERICAL_SANITY_FMOL) < 1.2
    refined_model, _ = _model(dx=10.0, dt=0.125, duration=3.75, support_footprint=True)
    refined, refined_initial = _run(tmp_path / "support-dx10-refined", refined_model, center)
    refined_value = cumulative(refined, 0.125)
    assert _budget(refined, refined_initial, dt=0.125, initial_glucose=0.8) < 1e-4
    assert abs(refined_value - support_values[10.0]) < 0.5


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for mixed support exchange")
def test_native_support_mixed_types_null_neighbor_reverse_and_death(tmp_path):
    glc_cells = "x,y,z,type,volume\n0,0,0,Mem,2494\n5,0,0,Direct,2494\n20,0,0,Null,2494\n"
    types = [_cell("Mem", 0, membrane=True), _cell("Direct", 1, membrane=False), _cell("Null", 2, null=True)]
    model, _ = _model(types=types)
    frames, initial = _run(tmp_path / "mixed", model, glc_cells)
    final = frames[-1]
    types_final = final.cell_column("cell_type")
    uptake = final.cell_column("metabolic_uptake_glucose")
    consumption = final.cell_column("metabolic_consumption_glucose")
    pool = final.cell_column("intracellular_glucose")
    row_direct = int(np.flatnonzero(types_final == 1)[0])
    row_null = int(np.flatnonzero(types_final == 2)[0])
    assert uptake[row_direct] > 0
    assert consumption[row_direct] == pytest.approx(uptake[row_direct], abs=1e-5)
    assert pool[row_direct] == 0.0
    assert uptake[row_null] == 0.0 and consumption[row_null] == 0.0 and pool[row_null] == 0.0
    assert _budget(frames, initial, dt=0.25, initial_glucose=0.8) < 1e-4
    no_null_cells = "x,y,z,type,volume\n0,0,0,Mem,2494\n5,0,0,Direct,2494\n"
    overlap_null_cells = "x,y,z,type,volume\n0,0,0,Mem,2494\n5,0,0,Direct,2494\n0,0,0,Null,2494\n"
    no_null_frames, _ = _run(tmp_path / "no-null", model, no_null_cells)
    overlap_frames, _ = _run(tmp_path / "null-overlap", model, overlap_null_cells)
    assert float(np.sum(no_null_frames[-1].substrate("glucose"))) == pytest.approx(
        float(np.sum(overlap_frames[-1].substrate("glucose"))), abs=1e-4)
    reverse_model, _ = _model(dx=10.0, duration=0.75, glucose=0.05, membrane_initial=5.0)
    reverse_frames, reverse_initial = _run(tmp_path / "reverse", reverse_model,
                                           "x,y,z,type,volume\n0,0,0,HCT116,2494\n")
    assert any(frame.cell_column("metabolic_uptake_glucose")[0] < 0 for frame in reverse_frames)
    assert _budget(reverse_frames, reverse_initial, dt=0.25, initial_glucose=0.05) < 1e-4
    death_types = [_cell("Death", 0, membrane=True)]
    death_types[0]["phenotype"]["death"][0]["death_rate"] = 2.0
    death_types[0]["phenotype"]["metabolism"]["glycolysis"] = {
        "glucose": "glucose", "lactate": "lactate", "lactate_per_glucose": 1.5}
    lactate = {"name": "lactate", "units": "mM", "initial_condition": 0.0,
               "physical_parameter_set": {"diffusion_coefficient": 100.0, "decay_rate": 0}}
    death_model, _ = _model(types=death_types, duration=1.0, extra_substrates=[lactate])
    death_frames, _ = _run(tmp_path / "death", death_model,
                           "x,y,z,type,volume\n0,0,0,Death,2494\n")
    assert death_frames[0].cell_column("metabolic_uptake_glucose")[0] > 0
    for frame in death_frames[1:]:
        assert frame.cell_column("metabolic_uptake_glucose")[0] == 0.0
        assert frame.cell_column("metabolic_consumption_glucose")[0] == 0.0
        assert frame.cell_column("metabolic_release_lactate")[0] == 0.0
    storage_types = [_cell("Storage", 0, membrane=True)]
    storage_types[0]["phenotype"]["metabolism"]["oxidation"] = {
        "substrate": "glucose", "oxygen": "oxygen", "product": "product",
        "oxygen_per_substrate": 1.0, "product_per_substrate": 1.0}
    oxygen = {"name": "oxygen", "units": "mM", "initial_condition": 0.0,
              "physical_parameter_set": {"diffusion_coefficient": 100.0, "decay_rate": 0}}
    product = {"name": "product", "units": "mM", "initial_condition": 0.0,
               "physical_parameter_set": {"diffusion_coefficient": 100.0, "decay_rate": 0}}
    storage_model, _ = _model(types=storage_types, duration=0.75,
                              extra_substrates=[oxygen, product])
    storage_frames, storage_initial = _run(
        tmp_path / "storage-only", storage_model, "x,y,z,type,volume\n0,0,0,Storage,2494\n")
    storage_final = storage_frames[-1]
    assert storage_final.cell_column("metabolic_uptake_glucose")[0] > 0
    assert storage_final.cell_column("metabolic_consumption_glucose")[0] == 0.0
    assert storage_final.cell_column("intracellular_glucose")[0] > 0
    assert _budget(storage_frames, storage_initial, dt=0.25, initial_glucose=0.8) < 1e-4


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for pair support exchange")
def test_native_support_two_cell_integration_order_error_is_separate_from_geometry(tmp_path):
    cells = ("x,y,z,type,volume\n0,0,0,HCT116,2494\n0,0,0,HCT116,2494\n")
    legacy_model, _ = _model(dx=20.0, glucose=0.002, support_footprint=False)
    support_model, _ = _model(dx=20.0, glucose=0.002, support_footprint=True)
    legacy_frames, legacy_initial = _run(tmp_path / "legacy-pair", legacy_model, cells)
    support_frames, support_initial = _run(tmp_path / "support-pair", support_model, cells)
    def total(frames):
        return sum(float(np.sum(frame.cell_column("metabolic_consumption_glucose"))) * 0.25
                   for frame in frames)
    legacy_total = total(legacy_frames)
    support_total = total(support_frames)
    assert _budget(legacy_frames, legacy_initial, dt=0.25, initial_glucose=0.002) < 1e-6
    assert _budget(support_frames, support_initial, dt=0.25, initial_glucose=0.002) < 1e-6
    assert legacy_total > 0 and support_total > 0
    relative_gap = abs(support_total - legacy_total) / max(legacy_total, 1e-12)
    assert relative_gap < 0.25

@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for dense support pair")
def test_native_support_dense_pair_nonnegative_and_scale_aware_budget(tmp_path):
    cells = "x,y,z,type,volume\n0,0,0,HCT116,2494\n2,0,0,HCT116,2494\n"
    for dx, dt in ((5.0, 0.25), (2.5, 0.25), (2.5, 0.125)):
        model, _ = _model(dx=dx, dt=dt, duration=1.0, support_footprint=True)
        frames, initial = _run(tmp_path / f"dense-{dx:g}-{dt:g}", model, cells)
        for frame in frames:
            assert float(np.min(frame.substrate("glucose"))) >= 0.0
        residual = _budget(frames, initial, dt=dt, initial_glucose=0.8)
        initial_amount = 0.8 * frames[0].fields().shape[0] * frames[0].mesh.voxel_volume / 1000.0
        assert residual / initial_amount < 1e-6


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for support validation")
def test_native_support_rejects_share_voxel_response_and_confirms_tissue_checkpoint(tmp_path):
    model, _ = _model()
    model["cell_definitions"][0]["phenotype"]["metabolism"]["share_voxel_response"] = True
    directory = tmp_path / "conflict"
    directory.mkdir()
    (directory / "cells.csv").write_text("x,y,z,type,volume\n0,0,0,HCT116,2494\n")
    model["initial_conditions"]["cell_positions"]["folder"] = str(directory.resolve())
    (directory / "model.yaml").write_text(yaml.safe_dump(model, sort_keys=False))
    rejected = subprocess.run(
        [str(ROOT / "project_gpu"), str(directory / "model.yaml"),
         "--run-dir", str(directory / "run"), "--snapshots", "on", "--capacity", "16"],
        cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert rejected.returncode != 0
    assert "mutually exclusive" in rejected.stderr + rejected.stdout
    root = tmp_path / "tissue"
    cells = root / "cells"
    cells.mkdir(parents=True)
    checkpoint = root / "support.pc"
    original = root / "original"
    resumed = root / "resumed"
    legacy = root / "legacy"
    process = hybrid.run_native(original, scenario="tissue", cells_folder=cells,
                                shared=False, support_footprint=True, capacity=512,
                                checkpoint=checkpoint, checkpoint_interval=1.1)
    assert process.returncode == 0, process.stderr[-1500:] + process.stdout[-1000:]
    resumed_process = hybrid.run_native(resumed, scenario="tissue", cells_folder=cells,
                                        shared=False, support_footprint=True, capacity=512, resume=checkpoint)
    assert resumed_process.returncode == 0, resumed_process.stderr[-1500:] + resumed_process.stdout[-1000:]
    legacy_process = hybrid.run_native(legacy, scenario="tissue", cells_folder=cells,
                                       shared=False, support_footprint=False, capacity=512)
    assert legacy_process.returncode == 0, legacy_process.stderr[-1500:] + legacy_process.stdout[-1000:]
    original_frames = {path.name: Snapshot(path) for path in hybrid.snapshot_paths(original)}
    resumed_frames = {path.name: Snapshot(path) for path in hybrid.snapshot_paths(resumed)}
    assert resumed_frames
    for name, frame in resumed_frames.items():
        assert name in original_frames
        np.testing.assert_array_equal(frame.cells(), original_frames[name].cells())
        np.testing.assert_array_equal(frame.fields(), original_frames[name].fields())
    legacy_final = Snapshot(hybrid.snapshot_paths(legacy)[-1])
    original_final = Snapshot(hybrid.snapshot_paths(original)[-1])
    assert float(original_final.substrate("glucose").min()) >= 0.0
    assert float(np.max(np.abs(original_final.fields() - legacy_final.fields()))) > 1e-3
