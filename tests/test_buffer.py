"""Explicit extracellular buffer equilibrium readout and native integration."""

import math

import numpy as np
import pytest
from physicell import BufferComponent, BufferModel, Model, Snapshot
from resident_cases import ROOT, launch, read_model, write_model

from examples.metabolism.buffer import (
    BICARBONATE_PKA,
    HEPES_PKA,
    buffer_capacity,
    buffer_residual,
    equilibrium_ph,
)

EXAMPLE = ROOT / "examples/metabolism/model.yaml"
COMPONENTS = (
    {"name": "HEPES", "kind": "closed", "pka": 7.3, "total_mM": 10.0, "co2_mM": 0.0},
    {"name": "CO2", "kind": "open_co2", "pka": 6.15, "total_mM": 0.0, "co2_mM": 1.2},
)
INITIAL_PH = 7.4
WATER_PKW = 13.62


def test_equilibrium_limits_capacity_and_acid_balance():
    assert equilibrium_ph(0.0, initial_ph=INITIAL_PH, water_p_kw=WATER_PKW,
                          components=COMPONENTS) == INITIAL_PH
    values = [equilibrium_ph(acid, initial_ph=INITIAL_PH, water_p_kw=WATER_PKW,
                             components=COMPONENTS) for acid in (0.5, 1.0, 5.0, 20.0)]
    assert all(0.0 < value < INITIAL_PH for value in values)
    assert values == sorted(values, reverse=True)
    for acid, ph in zip((0.5, 1.0, 5.0, 20.0), values):
        assert abs(buffer_residual(ph, acid, initial_ph=INITIAL_PH,
                                   water_p_kw=WATER_PKW, components=COMPONENTS)) < 1e-8
    # Closed HEPES capacity matches a finite difference of the acid balance.
    delta = 1e-5
    closed = [COMPONENTS[0]]
    beta = buffer_capacity(7.4, closed)
    slope = delta / (equilibrium_ph(delta, initial_ph=INITIAL_PH, water_p_kw=WATER_PKW,
                                    components=closed)
                     - equilibrium_ph(2 * delta, initial_ph=INITIAL_PH, water_p_kw=WATER_PKW,
                                      components=closed))
    assert beta == pytest.approx(slope, rel=1e-3)
    ratio = 10.0 ** (HEPES_PKA - 7.4)
    assert beta == pytest.approx(math.log(10) * 10.0 * ratio / (1.0 + ratio) ** 2, rel=1e-12)


def test_open_co2_hco3_equilibrium_and_lactate_independence():
    co2 = {"name": "CO2", "kind": "open_co2", "pka": BICARBONATE_PKA,
           "total_mM": 0.0, "co2_mM": 1.2}
    acid = 3.0
    ph = equilibrium_ph(acid, initial_ph=INITIAL_PH, water_p_kw=WATER_PKW, components=[co2])
    co2_consumed = 1.2 * (10.0 ** (INITIAL_PH - BICARBONATE_PKA)
                          - 10.0 ** (ph - BICARBONATE_PKA))
    h_change = 1000.0 * (10.0 ** (-ph) - 10.0 ** (-INITIAL_PH))
    oh_change = 1000.0 * (10.0 ** (ph - WATER_PKW) - 10.0 ** (INITIAL_PH - WATER_PKW))
    assert co2_consumed + h_change - oh_change == pytest.approx(acid, abs=1e-6)
    # The readout takes acid equivalents explicitly; lactate is not an input.
    assert "lactate" not in equilibrium_ph.__annotations__
    assert equilibrium_ph(acid, initial_ph=INITIAL_PH, water_p_kw=WATER_PKW,
                          components=[co2]) == ph


@pytest.mark.parametrize("acid", [-0.1, math.nan, math.inf, True, "1"])
def test_acid_input_must_be_finite_nonnegative(acid):
    with pytest.raises(ValueError, match="acid_equivalents_mM"):
        equilibrium_ph(acid, initial_ph=INITIAL_PH, water_p_kw=WATER_PKW, components=COMPONENTS)


def test_buffer_validation_rejects_unusable_inputs():
    base = {"name": "HEPES", "kind": "closed", "pka": 7.3, "total_mM": 10.0, "co2_mM": 0.0}
    cases = [
        ([], "At least one"),
        ([base] * 9, "At most eight"),
        ([base, dict(base)], "unique"),
        ([dict(base, total_mM=0)], "Closed buffer"),
        ([dict(base, co2_mM=1)], "Closed buffer"),
        ([dict(base, kind="open_co2", total_mM=0, co2_mM=0)], "Open CO2"),
        ([dict(base, kind="open_co2", total_mM=1, co2_mM=1)], "Open CO2"),
        ([dict(base, kind="buffer")], "Unknown buffer component"),
        ([dict(base, pka=15)], "pka"),
        ([dict(base, name=" ")], "name"),
    ]
    for components, message in cases:
        with pytest.raises(ValueError, match=message):
            equilibrium_ph(1.0, initial_ph=INITIAL_PH, water_p_kw=WATER_PKW,
                           components=components)
    with pytest.raises(ValueError, match="initial_ph"):
        equilibrium_ph(1.0, initial_ph=15, water_p_kw=WATER_PKW, components=[base])
    with pytest.raises(ValueError, match="water_p_kw"):
        equilibrium_ph(1.0, initial_ph=7.4, water_p_kw=0, components=[base])


def test_typed_buffer_model_round_trip_and_validation(tmp_path):
    hepes = BufferComponent(name="HEPES", pka=HEPES_PKA, total_mM=10.0)
    co2 = BufferComponent(name="CO2", kind="open_co2", pka=BICARBONATE_PKA, co2_mM=1.2)
    buffer = BufferModel(acid_field="acid", initial_ph=7.4, water_p_kw=13.62,
                         components=[hepes, co2], share_voxel_response=True)
    base = Model.from_yaml(EXAMPLE)
    model = Model(settings=base.settings, buffer_model=buffer)
    assert model.settings["buffer_model"]["components"][0]["name"] == "HEPES"
    path = tmp_path / "buffer.yaml"
    path.write_text(model.to_yaml())
    loaded = Model.from_yaml(path)
    assert BufferModel._read(loaded.settings["buffer_model"]) == buffer
    with pytest.raises(TypeError, match="BufferModel"):
        Model(settings=base.settings, buffer_model={})
    with pytest.raises(TypeError, match="share_voxel_response"):
        BufferModel(acid_field="acid", initial_ph=7.4, water_p_kw=13.62,
                    components=[hepes], share_voxel_response="true")
    with pytest.raises(ValueError, match="Closed buffer"):
        BufferComponent(name="clash", pka=7, total_mM=1, co2_mM=1)
    with pytest.raises(ValueError, match="pka"):
        BufferComponent(name="clash", pka=15, total_mM=1)
    with pytest.raises(ValueError, match="unique"):
        BufferModel(acid_field="acid", initial_ph=7.4, water_p_kw=13.62,
                    components=[hepes, hepes])


def buffer_model():
    model = read_model(EXAMPLE)
    model["overall"].update(max_time=0.25, dt_diffusion=0.25, dt_phenotype=0.25, dt_mechanics=0.25)
    model["save"]["full_data"]["interval"] = 0.25
    fields = model["microenvironment_setup"]["substrates"]
    fields.append(dict(fields[0], name="acid", initial_condition=0))
    cell = model["cell_definitions"][0]
    cell["custom_data"] = {"response": {"value": 0}}
    cell["phenotype"]["metabolism"] = {
        "uptake": [{"substrate": "glucose", "max_rate": 4.272, "half_saturation": 0.092}],
        "conversions": [{"substrate": "glucose", "product": "acid", "yield_per_uptake": 0.8}],
    }
    model["buffer_model"] = {
        "acid_field": "acid", "initial_ph": INITIAL_PH, "water_p_kw": WATER_PKW,
        "components": [dict(item) for item in COMPONENTS],
    }
    return model


def simulate_run(model, root, *flags, rules=None, env=None):
    root.mkdir()
    if rules:
        (root / "rules.csv").write_text(rules)
        model["cell_rules"] = [{"enabled": True, "folder": str(root), "filename": "rules.csv"}]
    path = root / "model.yaml"
    write_model(model, path)
    frames = root / "frames"
    result = launch(ROOT / "project_gpu", path, "--run-dir", frames,
                    "--snapshots", "on", "--snapshot-format", "compact", *flags, timeout=120, env=env)
    assert result.returncode == 0, result.stderr + result.stdout
    return Snapshot(frames / "final.json"), result


def simulate(model, root, *flags, rules=None, env=None):
    return simulate_run(model, root, *flags, rules=rules, env=env)[0]


def seed_cells(model, directory, cells):
    directory.mkdir(exist_ok=True)
    (directory / "cells.csv").write_text("x,y,z,type\n" + "\n".join(cells) + "\n")
    model["initial_conditions"] = {"cell_positions": {
        "enabled": True, "type": "csv", "folder": str(directory), "filename": "cells.csv"
    }}
    model["user_parameters"]["number_of_cells"]["value"] = 0


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for buffer run")
def test_native_buffer_snapshot_and_rule(tmp_path):
    model = buffer_model()
    final = simulate(model, tmp_path / "buffer", rules=(
        "HCT116,extracellular pH,increases,custom:response,2,1,1,0\n"))
    acid = float(final.substrate("acid")[0])
    ph = float(final.cell_column("extracellular_ph")[0])
    assert acid > 0
    assert ph == pytest.approx(equilibrium_ph(acid, initial_ph=INITIAL_PH,
                                              water_p_kw=WATER_PKW, components=COMPONENTS),
                               abs=1e-5)
    assert 0 < ph < INITIAL_PH
    assert float(final.cell_column("response")[0]) == pytest.approx(2 * ph / (1 + ph), rel=1e-4)


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for buffer run")
def test_native_buffer_feature_off_and_rule_validation(tmp_path):
    enabled = simulate(buffer_model(), tmp_path / "on")
    model = buffer_model()
    model.pop("buffer_model")
    plain = simulate(model, tmp_path / "off")
    assert not any(item["name"] == "extracellular_ph" for item in plain.metadata["cells"]["columns"])
    np.testing.assert_allclose(enabled.substrate("acid"), plain.substrate("acid"), rtol=0, atol=0)
    np.testing.assert_allclose(enabled.substrate("glucose"), plain.substrate("glucose"), rtol=0, atol=0)
    for column in ("metabolic_uptake_glucose", "metabolic_release_acid"):
        np.testing.assert_allclose(enabled.cell_column(column), plain.cell_column(column), rtol=0, atol=0)
    no_model = buffer_model()
    no_model.pop("buffer_model")
    with pytest.raises(AssertionError, match="No buffer_model configured"):
        simulate(no_model, tmp_path / "no-model", rules=(
            "HCT116,extracellular pH,increases,custom:response,2,1,1,0\n"))
    bad = buffer_model()
    bad["buffer_model"]["acid_field"] = "missing"
    with pytest.raises(AssertionError, match="Unknown buffer_model acid_field"):
        simulate(bad, tmp_path / "bad-field")


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for buffer run")
def test_native_buffer_initial_snapshot_and_division_reset(tmp_path):
    model = buffer_model()
    run = tmp_path / "initial"
    final = simulate(model, run)
    initial = Snapshot(run / "frames/initial.json")
    assert float(initial.cell_column("extracellular_ph")[0]) == pytest.approx(INITIAL_PH, abs=1e-6)
    assert float(final.substrate("acid")[0]) > 0

    model = buffer_model()
    model["overall"].update(max_time=0, dt_phenotype=0.25)
    model["cell_definitions"][0]["phenotype"]["cycle"] = {
        "code": 5, "phase_transition_rates": [
            {"start_index": 0, "end_index": 0, "fixed_duration": False, "value": 100}]}
    divided = simulate(model, tmp_path / "division", "--capacity", "4")
    assert divided.cell_count == 2
    ph = dict(zip(divided.cell_column("ID").tolist(),
                  divided.cell_column("extracellular_ph").tolist()))
    acid = float(divided.substrate("acid")[0])
    expected_parent = equilibrium_ph(acid, initial_ph=INITIAL_PH,
                                     water_p_kw=WATER_PKW, components=COMPONENTS)
    assert ph[0] == pytest.approx(expected_parent, abs=1e-5)
    assert 0 < ph[0] < INITIAL_PH
    assert ph[1] == pytest.approx(INITIAL_PH, abs=1e-6)


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for buffer run")
def test_native_shared_buffer_ph_sparse_dense_histories_and_cleanup(tmp_path):
    import os
    import re

    def model(shared):
        value = buffer_model()
        value["domain"].update(x_min=-30, x_max=30, y_min=-170, y_max=170,
                               z_min=-25, z_max=25, dx=20, dy=20, dz=50, use_2D=True)
        value["cell_definitions"][0]["phenotype"]["mechanics"] = {
            "cell_cell_repulsion_strength": 0, "cell_cell_adhesion_strength": 0}
        if shared:
            value["buffer_model"]["share_voxel_response"] = True
        return value

    cells = tmp_path / "cells.csv"
    cells.write_text("x,y,z,type,volume\n"
                     "-20,0,0,HCT116,1200\n"
                     "-20,0.2,0,HCT116,1500\n"
                     "-20,0.4,0,HCT116,1200\n"
                     "20,0,0,HCT116,900\n"
                     "1000,0,0,HCT116,1200\n")
    def configured(shared):
        value = model(shared)
        value["initial_conditions"] = {"cell_positions": {
            "enabled": True, "type": "csv", "folder": str(tmp_path), "filename": cells.name}}
        value["user_parameters"]["number_of_cells"]["value"] = 0
        return value

    baseline = simulate(configured(False), tmp_path / "baseline", "--capacity", "512")
    dense = simulate(configured(True), tmp_path / "dense", "--capacity", "512")
    diagnostic_env = dict(os.environ, PHYSICELL_REPORT_PHASE_TIMES="1", PHYSICELL_REPORT_STATE="1")
    sparse, diagnostic = simulate_run(configured(True), tmp_path / "sparse", "--capacity", "32",
                                      env=diagnostic_env)
    sparse_off = simulate(configured(True), tmp_path / "sparse-off", "--capacity", "32")

    def ordered(frame, name):
        order = np.argsort(frame.cell_column("ID"))
        return np.asarray(frame.cell_column(name))[order]

    for other in (dense, sparse, sparse_off):
        np.testing.assert_array_equal(ordered(baseline, "ID"), ordered(other, "ID"))
        np.testing.assert_allclose(ordered(baseline, "extracellular_ph"),
                                   ordered(other, "extracellular_ph"), rtol=0, atol=2e-5)
        np.testing.assert_allclose(baseline.fields(), other.fields(), rtol=0, atol=2e-5)
    ids = ordered(sparse, "ID")
    positions = ordered(sparse, "position")
    ph = ordered(sparse, "extracellular_ph")
    acid = np.asarray(sparse.substrate("acid"), dtype=float)
    x_centers, y_centers, z_centers = (np.asarray(axis) for axis in sparse.mesh.coordinates)
    for cell_id, position, value in zip(ids, positions, ph):
        if position[0] > 100:
            assert value == 0
            continue
        ix = int(np.argmin(np.abs(x_centers - position[0])))
        iy = int(np.argmin(np.abs(y_centers - position[1])))
        iz = int(np.argmin(np.abs(z_centers - position[2])))
        voxel = (iz * len(y_centers) + iy) * len(x_centers) + ix
        expected = equilibrium_ph(float(acid[voxel]), initial_ph=INITIAL_PH,
                                  water_p_kw=WATER_PKW, components=COMPONENTS)
        assert value == pytest.approx(expected, abs=2e-5)
    # Same voxel has three different volume histories but one pH solve.
    text = diagnostic.stderr + diagnostic.stdout
    match = re.search(r"CUDA buffer_shared voxel_solves (\d+) cells (\d+) cleared (\d+)", text)
    assert match, text[-2000:]
    solves, assigned, cleared = map(int, match.groups())
    assert solves > 0 and assigned > solves and cleared > 0


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for buffer run")
def test_native_buffer_type_change_resets_readout(tmp_path):
    from copy import deepcopy
    model = buffer_model()
    model["overall"].update(max_time=0, dt_phenotype=0.25)
    source = model["cell_definitions"][0]
    source["custom_data"] = {"response": {"value": 0}}
    target = dict(deepcopy(source), ID=1, name="converted")
    model["cell_definitions"].append(target)
    source["phenotype"]["cell_transformations"] = {
        "transformation_rates": [{"name": "converted", "value": 100}]}
    seed_cells(model, tmp_path / "cells", ["0,0,0,HCT116"])
    final = simulate(model, tmp_path / "run")
    assert final.cell_count == 1
    assert final.cell_column("cell_type").tolist() == [1]
    assert float(final.substrate("acid")[0]) > 0
    assert float(final.cell_column("extracellular_ph")[0]) == pytest.approx(INITIAL_PH, abs=1e-6)


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for buffer run")
def test_native_buffer_relocate_preserves_survivor_readout(tmp_path):
    from copy import deepcopy
    model = buffer_model()
    model["overall"].update(max_time=0, dt_phenotype=0.25, dt_mechanics=0.25)
    model["domain"].update(x_min=0, x_max=20, y_min=-5, y_max=5, z_min=-5, z_max=5,
                           dx=10, dy=10, dz=10, use_2D=True)
    base = deepcopy(model["cell_definitions"][0])
    eater, idle = base, dict(deepcopy(base), ID=1, name="idle")
    model["cell_definitions"] = [eater, idle]
    eater["phenotype"]["metabolism"] = {
        "uptake": [{"substrate": "glucose", "max_rate": 4.272, "half_saturation": 0.092}],
        "conversions": [{"substrate": "glucose", "product": "acid", "yield_per_uptake": 0.05}]}
    idle["phenotype"]["metabolism"] = {
        "uptake": [{"substrate": "glucose", "max_rate": 4.272, "half_saturation": 0.092}],
        "conversions": [{"substrate": "glucose", "product": "acid", "yield_per_uptake": 8.0}]}
    eater["phenotype"]["cell_interactions"] = {
        "live_phagocytosis_rates": [{"name": "idle", "value": 100}]}
    # The idle cell occupies slot 0 and the surviving eater is the tail in slot 1.
    seed_cells(model, tmp_path / "cells", ["5,0,0,idle", "15,0,0,HCT116"])
    final = simulate(model, tmp_path / "run", "--capacity", "8")
    assert final.cell_count == 1
    assert final.cell_column("ID").tolist() == [1]
    acid = final.substrate("acid")
    assert acid[0] > acid[1]
    expected = equilibrium_ph(float(acid[1]), initial_ph=INITIAL_PH,
                              water_p_kw=WATER_PKW, components=COMPONENTS)
    wrong = equilibrium_ph(float(acid[0]), initial_ph=INITIAL_PH,
                           water_p_kw=WATER_PKW, components=COMPONENTS)
    ph = float(final.cell_column("extracellular_ph")[0])
    assert ph == pytest.approx(expected, abs=1e-5)
    assert abs(ph - wrong) > 1e-3
