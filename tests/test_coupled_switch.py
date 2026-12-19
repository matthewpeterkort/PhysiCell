"""Coupled oxygen-switch benchmark: reference limits, budgets, pairwise and restart."""

import json
from pathlib import Path

import numpy as np
import pytest
from physicell import Snapshot

from examples.metabolism import coupled_switch
from examples.metabolism.coupled_switch import (
    DT,
    FINAL_TIME,
    FREEZE,
    VOLUME_UM3,
    _run_native,
    compare_native,
)

ROOT = Path(__file__).resolve().parents[1]


def amount(fields, name):
    return fields[name] * VOLUME_UM3 / 1000.0


def test_frozen_coupled_reference_limits_budgets_and_pairwise():
    frozen = json.loads(FREEZE.read_text())
    assert frozen["status"] == "frozen-before-native-run"
    assert set(frozen["cases"]) == {"full", "no_conversion", "no_glycolysis", "no_memory", "membrane", "membrane_assay"}
    full = frozen["cases"]["full"]["steps"]
    assert len(full) == int(round(FINAL_TIME / DT))
    for row in full:
        assert all(value >= 0 for value in row["fields_mM"].values())
        assert all(0.0 <= value <= 1.0 for value in row["hypoxia_memory"])
        expected_o2 = 0.02 if row["time_min"] <= 1.0 else 0.2
        assert row["fields_mM"]["oxygen"] == pytest.approx(expected_o2)
    initial_glucose = 0.5 * VOLUME_UM3 / 1000.0
    initial_glutamine = 2.0 * VOLUME_UM3 / 1000.0
    last = full[-1]
    assert initial_glucose - amount(last["fields_mM"], "glucose") == pytest.approx(last["cumulative_fmol"]["glucose"], abs=1e-9)
    assert amount(last["fields_mM"], "lactate") == pytest.approx(last["cumulative_fmol"]["lactate"], abs=1e-9)
    assert initial_glutamine - amount(last["fields_mM"], "glutamine") == pytest.approx(last["cumulative_fmol"]["glutamine"], abs=1e-9)
    assert amount(last["fields_mM"], "glutamate") == pytest.approx(last["cumulative_fmol"]["glutamate"], abs=1e-9)
    # Low-oxygen step is supply-limited by the one-voxel Dirichlet oxygen amount.
    first = full[0]
    oxygen_claimed = sum(first["uptake_fmol_per_cell_min"]["oxygen"]) * DT
    assert oxygen_claimed == pytest.approx(0.02 * VOLUME_UM3 / 1000.0, rel=1e-9)
    # Two equal cells start with identical fluxes; later glucose depletion limits both.
    assert first["uptake_fmol_per_cell_min"]["glucose"][0] == pytest.approx(first["uptake_fmol_per_cell_min"]["glucose"][1])
    assert last["fields_mM"]["glucose"] == 0.0
    assert full[3]["fields_mM"]["glucose"] > 0
    assert full[4]["fields_mM"]["glucose"] == 0.0

    no_conv = frozen["cases"]["no_conversion"]["steps"]
    no_gly = frozen["cases"]["no_glycolysis"]["steps"]
    no_mem = frozen["cases"]["no_memory"]["steps"]
    for i, row in enumerate(full):
        assert no_conv[i]["fields_mM"]["glutamate"] == 0.0
        assert no_conv[i]["release_fmol_per_cell_min"]["glutamate"] == [0.0, 0.0]
        for name in ("glucose", "oxygen", "lactate", "glutamine"):
            assert no_conv[i]["fields_mM"][name] == pytest.approx(row["fields_mM"][name], abs=1e-12)
        assert no_gly[i]["fields_mM"]["lactate"] == 0.0
        assert no_gly[i]["release_fmol_per_cell_min"]["lactate"] == [0.0, 0.0]
        for name in ("glucose", "oxygen", "glutamine", "glutamate"):
            assert no_gly[i]["fields_mM"][name] == pytest.approx(row["fields_mM"][name], abs=1e-12)
        assert no_mem[i]["hypoxia_memory"] == [0.0, 0.0]
    assert no_mem[-1]["fields_mM"]["lactate"] != pytest.approx(full[-1]["fields_mM"]["lactate"], abs=1e-4)
    assert no_mem[-1]["cumulative_fmol"]["oxygen"] != pytest.approx(full[-1]["cumulative_fmol"]["oxygen"], abs=1e-4)

    membrane = frozen["cases"]["membrane"]["steps"]
    for row in membrane:
        assert all(value >= 0 for value in row["intracellular_glucose_mM"])
        assert all(value >= 0 for value in row["consumption_fmol_per_cell_min"])
    final = membrane[-1]
    pool_amount = sum(value * frozen["geometry"]["membrane_cell_volume_um3"] * 1e-3
                      for value in final["intracellular_glucose_mM"])
    consumed_amount = sum(sum(row["consumption_fmol_per_cell_min"]) * DT for row in membrane)
    assert initial_glucose - amount(final["fields_mM"], "glucose") == pytest.approx(final["cumulative_fmol"]["glucose"], abs=1e-7)
    assert pool_amount + consumed_amount == pytest.approx(final["cumulative_fmol"]["glucose"], abs=1e-7)

    assay = frozen["cases"]["membrane_assay"]["steps"]
    assert assay[5]["time_min"] == 1.5 and assay[5]["medium_event_fmol"]["glucose"] > 0
    assert assay[6]["time_min"] == 1.75 and assay[6]["medium_event_fmol"]["lactate"] > 0
    assay_final = assay[-1]
    assert assay_final["fields_mM"]["glucose"] >= 0 and assay_final["fields_mM"]["lactate"] >= 0
    assert assay_final["cumulative_event_fmol"]["glutamine"] == 0
    assert assay_final["cumulative_event_fmol"]["glutamate"] == 0
    assert assay_final["cumulative_event_fmol"]["glucose"] == pytest.approx(
        assay[5]["medium_event_fmol"]["glucose"], abs=1e-12)
    assert assay_final["cumulative_event_fmol"]["lactate"] == pytest.approx(
        assay[6]["medium_event_fmol"]["lactate"], abs=1e-12)


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for coupled GPU run")
def test_native_gpu_coupled_cases_budgets_and_restart(tmp_path):
    frozen = json.loads(FREEZE.read_text())
    for case in ("full", "no_conversion", "no_glycolysis", "no_memory", "membrane", "membrane_assay"):
        directory = tmp_path / case
        completed = _run_native(case, directory, checkpoint_interval=1.1)
        assert completed.returncode == 0, completed.stderr + completed.stdout
        comparison = compare_native(case, directory)
        assert comparison["errors"] == [], comparison["errors"][:5]
        assert comparison["frames"] == int(round(FINAL_TIME / DT))
        for row in comparison["budget_rows"]:
            assert set(row["residual_fmol"]) == {"glucose", "glutamine", "lactate", "glutamate"}
            assert max(map(abs, row["residual_fmol"].values())) <= frozen["comparison_tolerances"]["budget_fmol_abs"]
    full = Snapshot(tmp_path / "full/run/final.json")
    no_conv = Snapshot(tmp_path / "no_conversion/run/final.json")
    no_gly = Snapshot(tmp_path / "no_glycolysis/run/final.json")
    no_mem = Snapshot(tmp_path / "no_memory/run/final.json")
    # Native budgets: all closed substrates balance and glucose is fully accounted.
    ref = frozen["cases"]["full"]["steps"][-1]
    for name in ("glucose", "lactate", "glutamine", "glutamate"):
        assert float(full.substrate(name)[0]) == pytest.approx(ref["fields_mM"][name], abs=1e-5)
    assert float(full.substrate("glutamate")[0]) > 0.0
    assert float(no_conv.substrate("glutamate")[0]) == 0.0
    assert np.array_equal(no_gly.substrate("lactate"), np.zeros_like(no_gly.substrate("lactate")))
    for name in ("glucose", "oxygen", "glutamine"):
        np.testing.assert_allclose(no_conv.substrate(name), full.substrate(name), atol=1e-7)
    for name in ("glucose", "oxygen", "glutamine", "glutamate"):
        np.testing.assert_allclose(no_gly.substrate(name), full.substrate(name), atol=1e-7)
    if any(item.get("name") == "hypoxia_memory" for item in no_mem.metadata["cells"]["columns"]):
        assert np.allclose(no_mem.cell_column("hypoxia_memory"), 0.0)
    # Restart at t=1.0 checkpoint resumes through the switch with identical final state.
    checkpoint = tmp_path / "switch.pc"
    original_dir = tmp_path / "restart-original"
    resumed_dir = tmp_path / "restart-resumed"
    first = _run_native("full", original_dir, checkpoint=checkpoint, checkpoint_interval=1.1)
    second = _run_native("full", resumed_dir, resume=checkpoint)
    assert first.returncode == 0 and second.returncode == 0
    original = Snapshot(original_dir / "run/final.json")
    resumed = Snapshot(resumed_dir / "run/final.json")
    np.testing.assert_array_equal(original.cells(), resumed.cells())
    np.testing.assert_array_equal(original.fields(), resumed.fields())
    resumed_times = [json.loads(path.read_text())["simulation_time"]
                     for path in sorted((resumed_dir / "run").glob("output*.json"))]
    assert resumed_times == [1.25, 1.5, 1.75, 2.0]
    for path in sorted((resumed_dir / "run").glob("output*.json")):
        before = Snapshot(original_dir / "run" / path.name)
        after = Snapshot(path)
        np.testing.assert_array_equal(after.cells(), before.cells())
        np.testing.assert_array_equal(after.fields(), before.fields())


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for coupled GPU run")
def test_native_gpu_membrane_restart_preserves_pool_and_fluxes(tmp_path):
    checkpoint = tmp_path / "membrane.pc"
    first = _run_native("membrane", tmp_path / "original", checkpoint=checkpoint, checkpoint_interval=1.1)
    second = _run_native("membrane", tmp_path / "resumed", resume=checkpoint)
    assert first.returncode == 0 and second.returncode == 0
    original = Snapshot(tmp_path / "original/run/final.json")
    resumed = Snapshot(tmp_path / "resumed/run/final.json")
    for name in ("intracellular_glucose", "metabolic_uptake_glucose",
                 "metabolic_consumption_glucose", "metabolic_release_lactate"):
        np.testing.assert_allclose(original.cell_column(name), resumed.cell_column(name), rtol=0, atol=0)
    np.testing.assert_array_equal(original.fields(), resumed.fields())
    assert original.substrate("glucose")[0] >= 0
    assert np.all(original.cell_column("intracellular_glucose") >= 0)
    assert np.all(original.cell_column("metabolic_consumption_glucose") >= 0)


def test_native_budget_detects_small_mass_leak(monkeypatch, tmp_path):
    """A concentration can pass its tolerance while the mass balance fails."""
    rows = json.loads(FREEZE.read_text())["cases"]["full"]["steps"]
    folder = tmp_path / "run"
    folder.mkdir()

    class Frame:
        def __init__(self, path):
            self.row = rows[int(path.stem[6:]) - 1]
            self.simulation_time = self.row["time_min"]

        def cell_column(self, name):
            if name == "ID":
                return [0, 1]
            if name == "hypoxia_memory":
                return self.row[name]
            _, direction, species = name.split("_")
            return self.row[f"{direction}_fmol_per_cell_min"][species]

        def substrate(self, name):
            value = self.row["fields_mM"][name]
            if name == "glucose" and self.simulation_time == FINAL_TIME:
                value += 7e-6
            return [value]

    for i in range(1, len(rows) + 1):
        (folder / f"output{i:08d}.json").touch()
    monkeypatch.setattr(coupled_switch, "Snapshot", Frame)
    report = compare_native("full", tmp_path)
    assert [(e["kind"], e["name"]) for e in report["errors"]] == [("budget", "glucose")]
    assert report["budget_rows"][-1]["residual_fmol"]["glucose"] == pytest.approx(-1.4e-4)
    monkeypatch.setattr(Frame, "substrate", lambda self, name: [float("nan")])
    with pytest.raises(ValueError, match="Nonfinite"):
        compare_native("full", tmp_path)


@pytest.mark.gpu
def test_membrane_balance_high_concentration_to_km_ratio(monkeypatch, tmp_path):
    """Stress the quadratic solve with nearly equal, highly concentrated pools."""
    monkeypatch.setitem(coupled_switch.INITIAL, "glucose", 25.0)
    monkeypatch.setattr(coupled_switch, "MEMBRANE_INITIAL", 25.0)
    monkeypatch.setattr(coupled_switch, "GLUCOSE_KM", 1e-5)
    result = _run_native("membrane", tmp_path)
    assert result.returncode == 0, result.stderr + result.stdout

    def total(frame):
        outside = float(frame.substrate("glucose")[0]) * frame.mesh.voxel_volume
        concentrations = frame.cell_column("intracellular_glucose").astype(np.float64)
        inside = np.dot(concentrations, frame.cell_column("total_volume").astype(np.float64))
        return (outside + inside) * 1e-3

    run = tmp_path / "run"
    initial = total(Snapshot(run / "initial.json"))
    consumed = 0.0
    paths = sorted(run.glob("output*.json"))
    assert len(paths) == round(FINAL_TIME / DT)
    for path in paths:
        frame = Snapshot(path)
        consumed += sum(map(float, frame.cell_column("metabolic_consumption_glucose"))) * DT
        assert total(frame) + consumed == pytest.approx(initial, rel=32 * float(np.finfo(np.float32).eps))
