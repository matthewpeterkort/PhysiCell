"""Joint glucose -> biomass -> volume -> demand -> shared-medium checks."""

import os
import re
from copy import deepcopy

import numpy as np
import pytest
from physicell import Snapshot
from resident_cases import ROOT, launch, read_model, write_model

from examples.metabolism.volume_feedback import (
    FeedbackParameters,
    mass_budget,
    simulate_volume_feedback,
)

EXAMPLE = ROOT / "examples/metabolism/model.yaml"


def feedback_model(*, volume_per=500.0, biosynthesis=True, share=False):
    model = read_model(EXAMPLE)
    model["domain"].update(x_min=-10, x_max=10, y_min=-10, y_max=10,
                           z_min=-25, z_max=25, dx=20, dy=20, dz=50, use_2D=True)
    model["overall"].update(max_time=1.75, dt_diffusion=0.25, dt_phenotype=0.25, dt_mechanics=0.25)
    model["save"]["full_data"]["interval"] = 0.25
    model["options"] = {"random_seed": 17, "disable_automated_spring_adhesions": True}
    fields = model["microenvironment_setup"]["substrates"]
    fields.clear()
    fields.append({"name": "glucose", "units": "mM", "initial_condition": 0.5,
                   "physical_parameter_set": {"diffusion_coefficient": 0, "decay_rate": 0}})
    cell = model["cell_definitions"][0]
    cell["phenotype"]["cycle"] = {
        "code": 5, "phase_transition_rates": [
            {"start_index": 0, "end_index": 0, "fixed_duration": False, "value": 0}]}
    cell["phenotype"]["volume"] = {
        "total": 1200.0, "nuclear": 400.0, "fluid_fraction": 0.7,
        "fluid_change_rate": 0.0, "cytoplasmic_biomass_change_rate": 0.0,
        "nuclear_biomass_change_rate": 0.0, "calcification_rate": 0.0,
    }
    metabolism = {
        "uptake": [{"substrate": "glucose", "max_rate": 4.272, "half_saturation": 0.092}],
        "membrane": [{"substrate": "glucose", "kin": 83.4, "kout": 83.4,
                      "initial_concentration": 0.0}],
    }
    if biosynthesis:
        biosynthesis_settings = {
            "stoichiometry": [{"substrate": "glucose", "coefficient": 1.0}],
            "maintenance": [],
            "requested_biomass_rate": 5.0,
        }
        if volume_per is not None:
            biosynthesis_settings["volume_per_biomass_fmol"] = volume_per
        metabolism["biosynthesis"] = biosynthesis_settings
    if share:
        metabolism["share_voxel_response"] = True
    cell["phenotype"]["metabolism"] = metabolism
    return model


def simulate_feedback_run(model, root, *, cells=("0,0,0,HCT116", "2,0,0,HCT116"), resume=None,
                          checkpoint=None, capacity=None, csv_header="x,y,z,type", env=None):
    root.mkdir(parents=True)
    positions_dir = root.parent
    positions = positions_dir / "cells.csv"
    positions.write_text(csv_header + "\n" + "\n".join(cells) + "\n")
    model["initial_conditions"] = {"cell_positions": {
        "enabled": True, "type": "csv", "folder": str(positions_dir), "filename": "cells.csv"}}
    model["user_parameters"]["number_of_cells"]["value"] = 0
    path = root / "model.yaml"
    write_model(model, path)
    frames = root / "frames"
    flags = []
    if checkpoint is not None:
        flags += ["--checkpoint", str(checkpoint), "--checkpoint-interval", "0.75"]
    if resume is not None:
        flags += ["--resume", str(resume)]
    if capacity is not None:
        flags += ["--capacity", str(capacity)]
    result = launch(ROOT / "project_gpu", path, "--run-dir", frames,
                    "--snapshots", "on", "--snapshot-format", "compact", *flags, timeout=120, env=env)
    assert result.returncode == 0, result.stderr + result.stdout
    return Snapshot(frames / "final.json"), result


def simulate_feedback(model, root, **options):
    return simulate_feedback_run(model, root, **options)[0]


def params(**overrides):
    values = dict(requested_biomass_rate=5.0, volume_per_biomass_fmol=500.0)
    values.update(overrides)
    return FeedbackParameters(**values)


def test_reference_return_link_and_budget_without_double_allocation():
    enabled = simulate_volume_feedback(params(), 0.25, 8)
    disabled = simulate_volume_feedback(params(volume_feedback=False), 0.25, 8)
    readout_only = simulate_volume_feedback(params(biosynthesis_enabled=False), 0.25, 8)
    for row in enabled:
        for i in range(2):
            assert row["consumption_fmol_per_cell_min"][i] == pytest.approx(
                row["biomass_produced"][i] * 1.0 + row["unallocated_glucose"][i], abs=1e-12)
    assert enabled[-1]["total_volume_um3"][0] > disabled[-1]["total_volume_um3"][0] + 500.0
    assert enabled[-1]["consumption_fmol_per_cell_min"][0] > disabled[-1]["consumption_fmol_per_cell_min"][0] + 0.05
    assert enabled[-1]["biomass_produced"][0] > disabled[-1]["biomass_produced"][0] + 0.05
    assert enabled[-1]["glucose_mM"] < disabled[-1]["glucose_mM"] - 0.01
    # With volume coupling disabled, biosynthesis is a readout only: glucose,
    # uptake, consumption and pool are identical when it is enabled or absent.
    for left, right in zip(disabled, readout_only):
        assert left["glucose_mM"] == pytest.approx(right["glucose_mM"], abs=1e-12)
        assert left["uptake_fmol_per_cell_min"] == pytest.approx(right["uptake_fmol_per_cell_min"], abs=1e-12)
        assert left["consumption_fmol_per_cell_min"] == pytest.approx(
            right["consumption_fmol_per_cell_min"], abs=1e-12)
        assert left["intracellular_glucose_mM"] == pytest.approx(
            right["intracellular_glucose_mM"], abs=1e-12)
    budget = mass_budget(enabled, params(), 0.25)
    assert abs(budget["mass_residual_fmol"]) < 1e-6
    assert abs(budget["field_exchange_residual_fmol"]) < 1e-6
    assert budget["cumulative_consumption_fmol"] == pytest.approx(
        sum(sum(row["biomass_produced"]) + sum(row["unallocated_glucose"])
            for row in enabled) * 0.25, abs=1e-9)


def test_reference_allocation_includes_maintenance_once():
    parameters = params(maintenance_glucose_rate=0.1, requested_biomass_rate=1.0)
    rows = simulate_volume_feedback(parameters, 0.25, 8)
    for row in rows:
        for i in range(2):
            assert row["consumption_fmol_per_cell_min"][i] == pytest.approx(
                0.1 * row["maintenance_satisfied"][i]
                + row["biomass_produced"][i] * 1.0 + row["unallocated_glucose"][i],
                abs=1e-10)


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for feedback run")
def test_native_volume_feedback_matches_reference_and_feature_off(tmp_path):
    enabled = simulate_feedback(feedback_model(), tmp_path / "enabled")
    reference = simulate_volume_feedback(params(), 0.25, 8)
    final = reference[-1]
    assert enabled.simulation_time == pytest.approx(final["time_min"])
    assert float(enabled.substrate("glucose")[0]) == pytest.approx(final["glucose_mM"], abs=2e-5)
    np.testing.assert_allclose(enabled.cell_column("total_volume"),
                               final["total_volume_um3"], rtol=0, atol=1e-3)
    np.testing.assert_allclose(enabled.cell_column("fluid_fraction"),
                               final["fluid_fraction"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(enabled.cell_column("radius"),
                               final["radius_um"], rtol=0, atol=1e-5)
    np.testing.assert_allclose(enabled.cell_column("metabolic_uptake_glucose"),
                               final["uptake_fmol_per_cell_min"], rtol=0, atol=2e-5)
    np.testing.assert_allclose(enabled.cell_column("metabolic_consumption_glucose"),
                               final["consumption_fmol_per_cell_min"], rtol=0, atol=2e-5)
    np.testing.assert_allclose(enabled.cell_column("biomass_produced"),
                               final["biomass_produced"], rtol=0, atol=2e-5)
    np.testing.assert_allclose(enabled.cell_column("intracellular_glucose"),
                               final["intracellular_glucose_mM"], rtol=0, atol=2e-5)
    disabled = simulate_feedback(feedback_model(volume_per=None), tmp_path / "disabled")
    readout_only = simulate_feedback(feedback_model(biosynthesis=False), tmp_path / "readout")
    assert float(disabled.cell_column("total_volume")[0]) == pytest.approx(1200.0, abs=1e-4)
    assert float(disabled.substrate("glucose")[0]) > float(enabled.substrate("glucose")[0]) + 0.01
    np.testing.assert_allclose(disabled.substrate("glucose"), readout_only.substrate("glucose"),
                               rtol=0, atol=2e-5)
    for name in ("metabolic_uptake_glucose", "metabolic_consumption_glucose",
                 "intracellular_glucose", "total_volume"):
        np.testing.assert_allclose(disabled.cell_column(name), readout_only.cell_column(name),
                                   rtol=0, atol=2e-5)


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for feedback run")
def test_native_hybrid_sparse_non_neighbor_voxels_preserve_ids_and_budgets(tmp_path):
    def models():
        base = feedback_model(share=False)
        hybrid = feedback_model(share=True)
        for model in (base, hybrid):
            model["domain"].update(x_min=-30, x_max=30, y_min=-170, y_max=170,
                                   z_min=-25, z_max=25, dx=20, dy=20, dz=50, use_2D=True)
            # 3 x 17 voxels: --capacity 32 selects sorted_keys; --capacity 512 selects dense offsets.
            types = model["cell_definitions"]
            low = types[0]["phenotype"]
            low["mechanics"] = {"cell_cell_repulsion_strength": 0, "cell_cell_adhesion_strength": 0}
            low["metabolism"]["membrane"][0]["initial_concentration"] = 0.0
            high_phenotype = deepcopy(low)
            high_phenotype["metabolism"]["uptake"][0]["max_rate"] = 8.544
            high_phenotype["metabolism"]["membrane"][0]["initial_concentration"] = 0.4
            definition = deepcopy(types[0])
            definition.update(name="high", ID=1)
            definition["phenotype"] = high_phenotype
            types.append(definition)
        return base, hybrid

    base, hybrid = models()
    # Occupied voxels -20 and +20 are separated by an empty voxel. In voxel -20,
    # two identical HCT116 cells share, while a third same-type cell has a distinct
    # volume history and must stay separate. Voxel +20 has different demand/pools.
    cells = ("-20,0,0,HCT116,1200", "-20,0.2,0,HCT116,1200", "-20,0.4,0,HCT116,1500",
             "20,0,0,high,1200", "20,0.2,0,high,1500")
    header = "x,y,z,type,volume"
    diagnostic_env = dict(os.environ, PHYSICELL_REPORT_PHASE_TIMES="1", PHYSICELL_REPORT_STATE="1")
    base_final, _ = simulate_feedback_run(base, tmp_path / "base", cells=cells, capacity=512,
                                         csv_header=header)
    sparse_final, diagnostic = simulate_feedback_run(
        hybrid, tmp_path / "hybrid-sorted", cells=cells, capacity=32,
        csv_header=header, env=diagnostic_env)
    dense_final, _ = simulate_feedback_run(hybrid, tmp_path / "hybrid-dense", cells=cells,
                                           capacity=512, csv_header=header)
    initial = Snapshot(tmp_path / "hybrid-sorted/frames/initial.json")
    assert 32 < initial.fields().shape[0] <= 512

    def ordered(frame, name):
        order = np.argsort(frame.cell_column("ID"))
        return np.asarray(frame.cell_column(name))[order]

    frames = sorted((tmp_path / "hybrid-sorted/frames").glob("output*.json"))
    base_frames = sorted((tmp_path / "base/frames").glob("output*.json"))
    dense_frames = sorted((tmp_path / "hybrid-dense/frames").glob("output*.json"))
    assert len(frames) >= 6 and len(frames) == len(base_frames) == len(dense_frames)
    for left, right, dense in zip(frames, base_frames, dense_frames):
        h, b, d = Snapshot(left), Snapshot(right), Snapshot(dense)
        for other in (b, d):
            np.testing.assert_array_equal(ordered(h, "ID"), ordered(other, "ID"))
            for name in ("position", "total_volume", "intracellular_glucose",
                         "metabolic_uptake_glucose", "metabolic_consumption_glucose",
                         "biomass_produced"):
                np.testing.assert_allclose(ordered(h, name), ordered(other, name), rtol=0, atol=2e-5)
            np.testing.assert_allclose(h.fields(), other.fields(), rtol=0, atol=2e-5)
    # Same type in one voxel keeps distinct volume histories; exact peers still match.
    type_ids = np.asarray(initial.cell_column("cell_type"))
    low_type = type_ids[0]
    same_type = type_ids == low_type
    ids = np.asarray(initial.cell_column("ID"))
    final_ids = np.asarray(sparse_final.cell_column("ID"))
    order = np.argsort(final_ids)
    low_final_volumes = np.asarray(sparse_final.cell_column("total_volume"))[order][np.isin(final_ids[order], ids[same_type])]
    assert low_final_volumes.size == 3 and np.ptp(low_final_volumes) > 300

    # Budget closure separately in each occupied, disconnected voxel, matched by ID.
    initial_ordered = Snapshot(tmp_path / "hybrid-sorted/frames/initial.json")
    initial_ids = np.asarray(initial_ordered.cell_column("ID"))
    initial_x = np.asarray(initial_ordered.cell_column("position")[:, 0])
    all_frames = [Snapshot(path) for path in frames]
    dt = 0.25
    volume = initial_ordered.mesh.voxel_volume
    x_centers, y_centers, z_centers = (np.asarray(axis) for axis in initial_ordered.mesh.coordinates)
    for voxel_axis_value in (-20.0, 20.0):
        ix = int(np.argmin(np.abs(x_centers - voxel_axis_value)))
        iy = int(np.argmin(np.abs(y_centers)))
        iz = int(np.argmin(np.abs(z_centers)))
        voxel = (iz * len(y_centers) + iy) * len(x_centers) + ix
        voxel_ids = initial_ids[(initial_x < 0) == (voxel_axis_value < 0)]
        def by_id(frame):
            ids = np.asarray(frame.cell_column("ID"))
            return np.isin(ids, voxel_ids)
        initial_pool = float(np.sum(
            np.asarray(initial_ordered.cell_column("intracellular_glucose"), dtype=float)[by_id(initial_ordered)] *
            np.asarray(initial_ordered.cell_column("total_volume"), dtype=float)[by_id(initial_ordered)] * 1e-3))
        final_frame = all_frames[-1]
        final_pool = float(np.sum(
            np.asarray(final_frame.cell_column("intracellular_glucose"), dtype=float)[by_id(final_frame)] *
            np.asarray(final_frame.cell_column("total_volume"), dtype=float)[by_id(final_frame)] * 1e-3))
        consumed = sum(
            float(np.sum(np.asarray(frame.cell_column("metabolic_consumption_glucose"),
                                    dtype=float)[by_id(frame)]))
            for frame in all_frames) * dt
        initial_amount = initial_pool + float(initial_ordered.substrate("glucose")[voxel]) * volume / 1000.0
        final_amount = final_pool + float(final_frame.substrate("glucose")[voxel]) * volume / 1000.0
        assert initial_amount == pytest.approx(final_amount + consumed, abs=2e-4)

    # The flag must actually enter the grouped solver and share equivalent peers.
    text = diagnostic.stderr + diagnostic.stdout
    match = re.search(r"CUDA hybrid eligible (\d+) leaders (\d+) comparisons (\d+) "
                      r"voxel_solves (\d+) shared_saved (\d+)", text)
    assert match, text[-2000:]
    eligible, leaders, comparisons, solves, saved = map(int, match.groups())
    assert eligible > 0 and leaders > 0 and leaders < eligible and saved > 0
    assert comparisons > 0 and solves > 0

@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for feedback run")
def test_native_volume_feedback_restart_preserves_loop(tmp_path):
    state = tmp_path / "feedback.pc"
    original = simulate_feedback(feedback_model(), tmp_path / "original", checkpoint=state)
    resumed = simulate_feedback(feedback_model(), tmp_path / "resumed", resume=state)
    np.testing.assert_array_equal(original.cells(), resumed.cells())
    np.testing.assert_array_equal(original.fields(), resumed.fields())
    for name in ("total_volume", "fluid_fraction", "radius", "biomass_produced",
                 "metabolic_uptake_glucose", "metabolic_consumption_glucose"):
        np.testing.assert_array_equal(original.cell_column(name), resumed.cell_column(name))
