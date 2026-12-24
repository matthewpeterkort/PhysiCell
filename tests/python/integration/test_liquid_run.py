"""Volume and solute balances across real withdrawals, evaporation and refilling."""

import numpy as np
import pytest
from physicell import LiquidEvent, Model, Snapshot, WellFluid
from physicell.well_material import medium_receipts
from resident_cases import ROOT, launch, read_model, write_model
from resident_well import simulate, table, values
from well_cases import experiment_path

pytestmark = pytest.mark.gpu
WELL = ROOT / "tests/fixtures/wells/experiment.yaml#liquid"


@pytest.mark.parametrize("withdraw,evaporation,addition,incoming,volume,concentration,pmol", (
    (0.25, 0, 0, 0, 0.75, 2, 1500),
    (0, 0.25, 0, 0, 0.75, 8 / 3, 2000),
    (0, 0, 0.25, 0, 1.25, 1.6, 2000),
    (0.25, 0, 0.25, 10, 1, 4, 4000),
    (1, 0, 1, 10, 1, 10, 10000),
    (0.25, 0.25, 0.5, 1, 1, 2, 2000),
))
def test_independent_liquid_controls(tmp_path, withdraw, evaporation, addition, incoming, volume, concentration, pmol):
    event = LiquidEvent(time=1, withdraw_ml=withdraw, evaporate_ml=evaporation, add_ml=addition,
                        fresh_mM={"tracer": incoming * 0.001, "marker": 0} if addition else {})
    model = Model(settings=read_model(WELL), well_fluid=WellFluid(initial_ml=1, events=(event,)))
    model.validate()
    path, folder = tmp_path / "model.yaml", tmp_path / "well"
    path.write_text(model.to_yaml())
    final = simulate(path, folder)
    opening = Snapshot(folder / "initial.json")
    assert opening.cell_count == final.cell_count == 0
    assert opening.metadata["well_fluid"]["volume_ml"] == 1
    assert final.metadata["well_fluid"]["volume_ml"] == volume
    assert final.mesh.voxel_volume == pytest.approx(volume * 1e12)
    assert final.metadata["well_fluid"]["depth_um"] == pytest.approx(volume * 10000)
    assert float(final.substrate("tracer").item()) * 1000 == pytest.approx(concentration)
    amount = final.well_material_fmol()["field"]
    assert amount["tracer"] == pytest.approx(pmol * 1000)
    assert amount["marker"] == pytest.approx((1 - withdraw) * 1e6)
    committed = medium_receipts(folder / "medium_events.csv", model, opening)
    assert committed[1, "tracer"][1:] == pytest.approx((2e6, pmol * 1000))


@pytest.mark.parametrize("at", (2, 3))
def test_separate_sampling_and_refill_restore_geometry_and_do_not_repeat(tmp_path, at):
    folder, save = tmp_path / "fresh", tmp_path / "save.pc"
    final = simulate(WELL, folder, "--checkpoint", save, "--checkpoint-interval", str(at))
    sample = Snapshot(folder / "output00000002.json")
    assert sample.mesh.voxel_volume == pytest.approx(0.75e12)
    assert sample.metadata["medium_changes_applied"] == 2
    assert sample.metadata["well_fluid"]["events_applied"] == 1
    assert final.well_material_fmol()["field"] == pytest.approx({"tracer": 4e6, "marker": 0.75e6})
    restored = simulate(WELL, tmp_path / "restored", "--resume", save)
    np.testing.assert_array_equal(restored.fields(), final.fields())
    assert restored.metadata["well_fluid"] == final.metadata["well_fluid"]
    rows = table(folder / "medium_events.csv")
    assert table(tmp_path / "restored/medium_events.csv") == (rows[2:] if at == 2 else [])


def test_legacy_field_rows_and_mesh_capture_match_a_changing_fill(tmp_path):
    folder = tmp_path / "legacy"
    result = launch(ROOT / "project_gpu", WELL,
                    "--run-dir", folder, "--snapshots", "on",
                    "--snapshot-format", "legacy", "--capacity", "8", timeout=120)
    assert result.returncode == 0, result.stderr
    before = Snapshot(folder / "initial.json")
    sampled = Snapshot(folder / "output00000002.json")
    assert sampled.mesh.voxel_volume == pytest.approx(0.75e12)
    assert before.mesh.voxel_volume == pytest.approx(1e12)
    assert sampled.metadata["mesh"]["file"] != before.metadata["mesh"]["file"]
    assert sampled.well_material_fmol()["field"]["tracer"] == pytest.approx(1.5e6)


def test_exchange_commits_before_competing_cells_and_uses_new_voxel_capacity(tmp_path):
    settings = read_model(experiment_path("attachment"))
    del settings["plate_washes"], settings["medium_schedule"]
    settings["well_fluid"] = dict(initial_ml=1e-6, events=[
        dict(time=0, withdraw_ml=0, evaporate_ml=0.5e-6, add_ml=0, fresh_mM={})])
    settings["overall"]["max_time"] = 0.5
    # A fixed half-depth control starts at the same soluble concentration as the evaporated well.
    path, folder = tmp_path / "model.yaml", tmp_path / "evaporate"
    write_model(settings, path)
    actual = simulate(path, folder)
    initial = Snapshot(folder / "initial.json")
    assert values(initial, "ID") == [0, 1]
    event = table(folder / "medium_events.csv")[0]
    assert float(event["after_sum"]) == pytest.approx(0.02)
    del settings["well_fluid"]
    settings["domain"].update(z_min=-25, z_max=25, dz=50)
    for field in settings["microenvironment_setup"]["substrates"]:
        field["initial_condition"] = 2 * float(field["initial_condition"])
    write_model(settings, path)
    reference = simulate(path, tmp_path / "half")
    opening = initial.well_material_fmol()
    result = actual.well_material_fmol()
    assert opening["intracellular"]["membrane_tracer"] < result["intracellular"]["membrane_tracer"]
    assert opening["field"]["tracer"] + opening["intracellular"]["membrane_tracer"] == pytest.approx(
        result["field"]["tracer"] + result["intracellular"]["membrane_tracer"])
    assert result["field"] == pytest.approx(reference.well_material_fmol()["field"])
    assert result["intracellular"] == pytest.approx(reference.well_material_fmol()["intracellular"])


@pytest.mark.parametrize("defect", ("duplicate", "dry", "negative", "overflow", "composition", "initial", "unknown", "legacy"))
def test_liquid_rejects_impossible_or_ambiguous_inputs(tmp_path, defect):
    settings = read_model(WELL)
    fluid = settings["well_fluid"]
    sample, refill = fluid["events"]
    if defect == "duplicate":
        refill["time"] = 1
    elif defect == "dry":
        sample["evaporate_ml"] = 0.75
    elif defect == "negative":
        refill["add_ml"] = -0.1
    elif defect == "overflow":
        sample["withdraw_ml"] = 1.1
    elif defect == "composition":
        del refill["fresh_mM"]["marker"]
    elif defect == "initial":
        fluid["initial_ml"] = 2
    elif defect == "unknown":
        refill["fresh_mM"] = {"unknown": 1, "marker": 0}
    elif defect == "legacy":
        settings["medium_schedule"] = [dict(time=0, fraction=0.5, substrate="tracer", concentration=0)]
    with pytest.raises(ValueError):
        Model(settings=settings).validate()
    path = tmp_path / "bad.yaml"
    write_model(settings, path)
    result = launch(ROOT / "project_gpu", "--validate", path, timeout=30)
    assert result.returncode != 0 and "well_fluid" in result.stdout + result.stderr


def test_uniform_inventory_is_independent_of_lateral_mesh_and_step_and_returns_to_source(tmp_path):
    settings = read_model(WELL)
    settings["overall"].update(max_time=2.875, dt_diffusion=0.25)
    settings["domain"].update(dx=2500, dy=2500)
    change = dict(time=1.5, withdraw_ml=0.5, evaporate_ml=0, add_ml=0, fresh_mM={}, return_sample=True)
    settings["well_fluid"]["events"].insert(1, change)
    settings["microenvironment_setup"]["substrates"][0].update(units="uM", initial_condition=2)
    path, directory = tmp_path / "model.yaml", tmp_path / "refined"
    write_model(settings, path)
    fine = simulate(path, directory)
    assert fine.mesh.voxel_volume * 16 == pytest.approx(1e12)
    np.testing.assert_allclose(fine.substrate("tracer"), 4, rtol=2e-6)
    assert fine.well_material_fmol()["field"] == pytest.approx({"tracer": 4e6, "marker": 0.75e6})
    initial = Snapshot(directory / "initial.json")
    receipts = medium_receipts(directory / "medium_events.csv", Model(settings=settings), initial)
    assert receipts[6, "tracer"][1:] == pytest.approx([1.5e6] * 2)
    path = directory / "medium_events.csv"
    bad = tmp_path / "tampered.csv"
    bad.write_text(path.read_text().replace(",0.75,", ",0.9,", 1))
    with pytest.raises(ValueError, match="liquid receipt"):
        medium_receipts(bad, Model(settings=settings), initial)
