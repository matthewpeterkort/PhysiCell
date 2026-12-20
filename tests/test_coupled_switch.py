"""Coupled oxygen-switch benchmark: reference limits, budgets, pairwise and restart."""

import json
import os
import re
from pathlib import Path

import numpy as np
import pytest
import yaml
from physicell import Snapshot
from resident_cases import launch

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
    assert set(frozen["cases"]) == {"full", "no_conversion", "no_glycolysis", "no_memory",
                                   "membrane", "membrane_assay", "membrane_buffer",
                                   "membrane_biosynthesis", "membrane_lactate",
                                   "membrane_fatty_acid", "membrane_carbon_entry",
                                   "membrane_glycolysis_acid"}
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
    for i in range(2):
        oxygen = final["uptake_fmol_per_cell_min"]["oxygen"][i]
        lactate = final["release_fmol_per_cell_min"]["lactate"][i]
        atp = final["atp_fmol_per_cell_min"]
        assert atp["oxygen_atp_linked"][i] == pytest.approx(0.7 * oxygen, abs=1e-12)
        assert atp["oxygen_leak"][i] == pytest.approx(0.2 * oxygen, abs=1e-12)
        assert atp["oxygen_unassigned"][i] == pytest.approx(0.1 * oxygen, abs=1e-12)
        assert atp["atp_oxidative"][i] == pytest.approx(
            5.45 * (0.7 * oxygen + 0.1 * 0.2 * oxygen), abs=1e-12)
        assert atp["atp_glycolytic"][i] == pytest.approx(lactate, abs=1e-12)
        assert atp["atp_total"][i] == pytest.approx(
            atp["atp_oxidative"][i] + atp["atp_glycolytic"][i], abs=1e-12)

    buffered = frozen["cases"]["membrane_buffer"]["steps"]
    assert buffered[-1]["fields_mM"]["acid"] > 0
    assert buffered[-1]["fields_mM"]["lactate"] > 0
    assert buffered[-1]["cumulative_fmol"]["acid"] == pytest.approx(
        amount(buffered[-1]["fields_mM"], "acid"), abs=1e-9)
    for row in buffered:
        expected_ph = coupled_switch.equilibrium_ph(
            row["fields_mM"]["acid"],
            initial_ph=coupled_switch.BUFFER_INITIAL_PH,
            water_p_kw=coupled_switch.BUFFER_WATER_PKW,
            components=coupled_switch.BUFFER_COMPONENTS)
        assert row["extracellular_ph"][0] == pytest.approx(expected_ph, abs=1e-12)
        assert row["extracellular_ph"][1] == pytest.approx(expected_ph, abs=1e-12)
        assert row["extracellular_ph"][0] <= 7.4
        assert row["atp_fmol_per_cell_min"]["atp_total"][0] >= 0
    synthesized = frozen["cases"]["membrane_biosynthesis"]["steps"]
    assert any(row["biosynthesis"]["biomass_produced"][0] > 0 for row in synthesized)
    for before, after in zip(buffered, synthesized):
        for name, value in before["fields_mM"].items():
            assert after["fields_mM"][name] == pytest.approx(value, abs=1e-12)
        assert after["biosynthesis"]["biomass_maintenance_satisfied"] == [1.0, 1.0]
        assert all(value >= 0 for value in after["biosynthesis"]["biomass_produced"])
    exchanged = frozen["cases"]["membrane_lactate"]["steps"]
    lactate_net = [row["uptake_fmol_per_cell_min"]["lactate"][0] for row in exchanged]
    assert any(value < 0 for value in lactate_net)
    assert any(value > 0 for value in lactate_net)
    assert all(row["release_fmol_per_cell_min"]["oxidized"][0] > 0 for row in exchanged)
    assert exchanged[-1]["fields_mM"]["oxidized"] > 0
    fatty = frozen["cases"]["membrane_fatty_acid"]["steps"]
    palmitate_net = [row["uptake_fmol_per_cell_min"]["palmitate"][0] for row in fatty]
    assert any(value < 0 for value in palmitate_net)
    assert any(value > 0 for value in palmitate_net)
    # Low-oxygen uptake consumes all available O2 before oxidation; after the
    # oxygen switch residual O2 supports palmitate oxidation/product release.
    assert all(row["release_fmol_per_cell_min"]["lipid_product"][0] == 0 for row in fatty[:4])
    assert all(row["release_fmol_per_cell_min"]["lipid_product"][0] > 0 for row in fatty[4:])
    assert all(row["oxygen_demand_for_palmitate_oxidation_fmol_per_cell_min"][0] > 0
               for row in fatty[4:])
    assert fatty[-1]["fields_mM"]["lipid_product"] > 0
    carbon = frozen["cases"]["membrane_carbon_entry"]["steps"]
    assert all(row["intracellular_stored_carbon_mM"][0] >= 0 for row in carbon)
    assert carbon[-1]["fields_mM"]["stored_carbon"] > 0
    assert carbon[-1]["intracellular_stored_carbon_mM"][0] > 0
    assert amount(carbon[-1]["fields_mM"], "stored_carbon") == pytest.approx(
        -carbon[-1]["cumulative_fmol"]["stored_carbon"], abs=1e-9)
    # Carbon entry consumes intracellular glucose, so it changes the shared
    # membrane/glycolysis/biosynthesis trajectory relative to lactate-only case.
    assert carbon[-1]["fields_mM"]["glucose"] != pytest.approx(
        exchanged[-1]["fields_mM"]["glucose"], abs=1e-6)
    glycolytic_acid = frozen["cases"]["membrane_glycolysis_acid"]["steps"]
    for row in glycolytic_acid:
        for i in range(2):
            assert row["release_fmol_per_cell_min"]["acid"][i] == pytest.approx(
                row["release_fmol_per_cell_min"]["lactate"][i] * 1.0, abs=1e-9)
        assert row["extracellular_ph"][0] <= 7.4
    assert glycolytic_acid[-1]["fields_mM"]["acid"] > 0
    assert amount(glycolytic_acid[-1]["fields_mM"], "acid") == pytest.approx(
        glycolytic_acid[-1]["cumulative_fmol"]["acid"], abs=1e-9)
    assert glycolytic_acid[-1]["fields_mM"]["acid"] != pytest.approx(
        exchanged[-1]["fields_mM"]["acid"], abs=1e-4)


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for coupled GPU run")
def test_native_gpu_coupled_cases_budgets_and_restart(tmp_path):
    frozen = json.loads(FREEZE.read_text())
    for case in ("full", "no_conversion", "no_glycolysis", "no_memory", "membrane",
                 "membrane_assay", "membrane_buffer", "membrane_biosynthesis",
                 "membrane_lactate", "membrane_fatty_acid", "membrane_carbon_entry",
                 "membrane_glycolysis_acid"):
        directory = tmp_path / case
        completed = _run_native(case, directory, checkpoint_interval=1.1)
        assert completed.returncode == 0, completed.stderr + completed.stdout
        comparison = compare_native(case, directory)
        assert comparison["errors"] == [], comparison["errors"][:5]
        assert comparison["frames"] == int(round(FINAL_TIME / DT))
        expected_species = {"glucose", "glutamine", "lactate", "glutamate"}
        if case in {"membrane_buffer", "membrane_biosynthesis", "membrane_lactate",
                    "membrane_fatty_acid", "membrane_carbon_entry", "membrane_glycolysis_acid"}:
            expected_species.add("acid")
        if case in {"membrane_lactate", "membrane_carbon_entry", "membrane_glycolysis_acid"}:
            expected_species.add("oxidized")
        if case == "membrane_fatty_acid":
            expected_species.add("palmitate")
            expected_species.add("lipid_product")
        if case == "membrane_carbon_entry":
            expected_species.add("stored_carbon")
        for row in comparison["budget_rows"]:
            assert set(row["residual_fmol"]) == expected_species
            assert max(map(abs, row["residual_fmol"].values())) <= frozen["comparison_tolerances"]["budget_fmol_abs"]
    full = Snapshot(tmp_path / "full/run/final.json")
    no_conv = Snapshot(tmp_path / "no_conversion/run/final.json")
    no_gly = Snapshot(tmp_path / "no_glycolysis/run/final.json")
    no_mem = Snapshot(tmp_path / "no_memory/run/final.json")
    buffered = Snapshot(tmp_path / "membrane_buffer/run/final.json")
    synthesized = Snapshot(tmp_path / "membrane_biosynthesis/run/final.json")
    exchanged = Snapshot(tmp_path / "membrane_lactate/run/final.json")
    fatty = Snapshot(tmp_path / "membrane_fatty_acid/run/final.json")
    carbon = Snapshot(tmp_path / "membrane_carbon_entry/run/final.json")
    glycolysis_acid = Snapshot(tmp_path / "membrane_glycolysis_acid/run/final.json")
    buffer_ref = frozen["cases"]["membrane_buffer"]["steps"][-1]
    assert float(buffered.substrate("acid")[0]) == pytest.approx(buffer_ref["fields_mM"]["acid"], abs=1e-5)
    np.testing.assert_allclose(buffered.cell_column("extracellular_ph"),
                               buffer_ref["extracellular_ph"], atol=1e-5, rtol=0)
    assert np.all(buffered.cell_column("extracellular_ph") < 7.4)
    assert np.all(buffered.cell_column("extracellular_ph") > 0.0)
    synth_ref = frozen["cases"]["membrane_biosynthesis"]["steps"][-1]
    np.testing.assert_allclose(synthesized.cell_column("biomass_produced"),
                               synth_ref["biosynthesis"]["biomass_produced"], atol=1e-5, rtol=0)
    np.testing.assert_allclose(synthesized.cell_column("biomass_maintenance_satisfied"),
                               synth_ref["biosynthesis"]["biomass_maintenance_satisfied"], atol=1e-6, rtol=0)
    np.testing.assert_array_equal(synthesized.fields(), buffered.fields())
    for name in ("metabolic_uptake_glucose", "metabolic_release_lactate"):
        np.testing.assert_array_equal(synthesized.cell_column(name), buffered.cell_column(name))
    lactate_ref = frozen["cases"]["membrane_lactate"]["steps"][-1]
    np.testing.assert_allclose(exchanged.cell_column("metabolic_uptake_lactate"),
                               lactate_ref["uptake_fmol_per_cell_min"]["lactate"],
                               atol=1e-5, rtol=0)
    np.testing.assert_allclose(exchanged.cell_column("metabolic_consumption_lactate"),
                               lactate_ref["consumption_lactate_fmol_per_cell_min"],
                               atol=1e-5, rtol=0)
    np.testing.assert_allclose(exchanged.cell_column("metabolic_release_oxidized"),
                               lactate_ref["release_fmol_per_cell_min"]["oxidized"],
                               atol=1e-5, rtol=0)
    assert float(exchanged.substrate("oxidized")[0]) == pytest.approx(
        lactate_ref["fields_mM"]["oxidized"], abs=1e-5)
    fatty_ref = frozen["cases"]["membrane_fatty_acid"]["steps"][-1]
    np.testing.assert_allclose(fatty.cell_column("metabolic_uptake_palmitate"),
                               fatty_ref["uptake_fmol_per_cell_min"]["palmitate"],
                               atol=1e-5, rtol=0)
    np.testing.assert_allclose(fatty.cell_column("metabolic_consumption_palmitate"),
                               fatty_ref["consumption_palmitate_fmol_per_cell_min"],
                               atol=1e-5, rtol=0)
    np.testing.assert_allclose(fatty.cell_column("metabolic_release_lipid_product"),
                               fatty_ref["release_fmol_per_cell_min"]["lipid_product"],
                               atol=1e-5, rtol=0)
    assert float(fatty.substrate("lipid_product")[0]) == pytest.approx(
        fatty_ref["fields_mM"]["lipid_product"], abs=1e-5)
    carbon_ref = frozen["cases"]["membrane_carbon_entry"]["steps"][-1]
    np.testing.assert_allclose(carbon.cell_column("intracellular_stored_carbon"),
                               carbon_ref["intracellular_stored_carbon_mM"], atol=5e-6, rtol=0)
    np.testing.assert_allclose(carbon.cell_column("intracellular_glucose"),
                               carbon_ref["intracellular_glucose_mM"], atol=5e-6, rtol=0)
    assert float(carbon.substrate("stored_carbon")[0]) == pytest.approx(
        carbon_ref["fields_mM"]["stored_carbon"], abs=1e-5)
    glycolysis_acid_ref = frozen["cases"]["membrane_glycolysis_acid"]["steps"][-1]
    np.testing.assert_allclose(glycolysis_acid.cell_column("metabolic_release_acid"),
                               glycolysis_acid_ref["release_fmol_per_cell_min"]["acid"],
                               atol=1e-5, rtol=0)
    np.testing.assert_allclose(glycolysis_acid.cell_column("metabolic_release_lactate"),
                               glycolysis_acid_ref["release_fmol_per_cell_min"]["lactate"],
                               atol=1e-5, rtol=0)
    assert float(glycolysis_acid.substrate("acid")[0]) == pytest.approx(
        glycolysis_acid_ref["fields_mM"]["acid"], abs=1e-5)
    for name in ("glucose", "oxygen", "lactate", "glutamine", "glutamate", "acid"):
        np.testing.assert_array_equal(fatty.substrate(name), synthesized.substrate(name))
    for name in ("metabolic_uptake_glucose", "metabolic_release_lactate",
                 "biomass_produced", "extracellular_ph", "atp_total"):
        np.testing.assert_array_equal(fatty.cell_column(name), synthesized.cell_column(name))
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
                 "metabolic_consumption_glucose", "metabolic_release_lactate",
                 "atp_oxidative", "atp_glycolytic", "atp_total",
                 "oxygen_atp_linked", "oxygen_leak", "oxygen_unassigned"):
        np.testing.assert_allclose(original.cell_column(name), resumed.cell_column(name), rtol=0, atol=0)
    np.testing.assert_array_equal(original.fields(), resumed.fields())
    assert original.substrate("glucose")[0] >= 0
    assert np.all(original.cell_column("intracellular_glucose") >= 0)
    assert np.all(original.cell_column("metabolic_consumption_glucose") >= 0)


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for coupled GPU run")
def test_native_gpu_buffer_restart_preserves_acidity_and_readout(tmp_path):
    checkpoint = tmp_path / "buffer.pc"
    first = _run_native("membrane_buffer", tmp_path / "original",
                        checkpoint=checkpoint, checkpoint_interval=1.1)
    second = _run_native("membrane_buffer", tmp_path / "resumed", resume=checkpoint)
    assert first.returncode == 0 and second.returncode == 0
    original = Snapshot(tmp_path / "original/run/final.json")
    resumed = Snapshot(tmp_path / "resumed/run/final.json")
    for name in ("extracellular_ph", "intracellular_glucose", "atp_total",
                 "metabolic_consumption_glucose", "metabolic_release_acid"):
        np.testing.assert_array_equal(original.cell_column(name), resumed.cell_column(name))
    np.testing.assert_array_equal(original.fields(), resumed.fields())
    assert original.substrate("acid")[0] > 0
    assert np.all(original.cell_column("extracellular_ph") < 7.4)


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for coupled GPU run")
def test_native_gpu_biosynthesis_restart_preserves_outputs(tmp_path):
    checkpoint = tmp_path / "biosynthesis.pc"
    first = _run_native("membrane_biosynthesis", tmp_path / "original",
                        checkpoint=checkpoint, checkpoint_interval=1.1)
    second = _run_native("membrane_biosynthesis", tmp_path / "resumed", resume=checkpoint)
    assert first.returncode == 0 and second.returncode == 0
    original = Snapshot(tmp_path / "original/run/final.json")
    resumed = Snapshot(tmp_path / "resumed/run/final.json")
    for name in ("biomass_produced", "biomass_maintenance_satisfied",
                 "biomass_maintenance_shortfall", "extracellular_ph", "atp_total"):
        np.testing.assert_array_equal(original.cell_column(name), resumed.cell_column(name))
    np.testing.assert_array_equal(original.fields(), resumed.fields())


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for coupled GPU run")
def test_native_gpu_lactate_restart_preserves_exchange_and_oxidation(tmp_path):
    checkpoint = tmp_path / "lactate.pc"
    first = _run_native("membrane_lactate", tmp_path / "original",
                        checkpoint=checkpoint, checkpoint_interval=1.1)
    second = _run_native("membrane_lactate", tmp_path / "resumed", resume=checkpoint)
    assert first.returncode == 0 and second.returncode == 0
    original = Snapshot(tmp_path / "original/run/final.json")
    resumed = Snapshot(tmp_path / "resumed/run/final.json")
    for name in ("metabolic_uptake_lactate", "metabolic_consumption_lactate",
                 "metabolic_release_oxidized", "intracellular_lactate",
                 "biomass_produced", "extracellular_ph", "atp_total"):
        np.testing.assert_array_equal(original.cell_column(name), resumed.cell_column(name))
    np.testing.assert_array_equal(original.fields(), resumed.fields())


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for coupled GPU run")
def test_native_gpu_fatty_acid_restart_preserves_storage_and_product(tmp_path):
    checkpoint = tmp_path / "fatty.pc"
    first = _run_native("membrane_fatty_acid", tmp_path / "original",
                        checkpoint=checkpoint, checkpoint_interval=1.1)
    second = _run_native("membrane_fatty_acid", tmp_path / "resumed", resume=checkpoint)
    assert first.returncode == 0 and second.returncode == 0
    original = Snapshot(tmp_path / "original/run/final.json")
    resumed = Snapshot(tmp_path / "resumed/run/final.json")
    for name in ("metabolic_uptake_palmitate", "metabolic_consumption_palmitate",
                 "metabolic_release_lipid_product", "intracellular_palmitate",
                 "biomass_produced", "extracellular_ph", "atp_total"):
        np.testing.assert_array_equal(original.cell_column(name), resumed.cell_column(name))
    np.testing.assert_array_equal(original.fields(), resumed.fields())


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


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for coupled GPU run")
def test_native_gpu_carbon_entry_restart_preserves_pools(tmp_path):
    checkpoint = tmp_path / "carbon.pc"
    first = _run_native("membrane_carbon_entry", tmp_path / "original",
                        checkpoint=checkpoint, checkpoint_interval=1.1)
    second = _run_native("membrane_carbon_entry", tmp_path / "resumed", resume=checkpoint)
    assert first.returncode == 0 and second.returncode == 0
    original = Snapshot(tmp_path / "original/run/final.json")
    resumed = Snapshot(tmp_path / "resumed/run/final.json")
    for name in ("intracellular_glucose", "intracellular_stored_carbon",
                 "metabolic_uptake_stored_carbon", "metabolic_release_oxidized",
                 "biomass_produced", "extracellular_ph", "atp_total"):
        np.testing.assert_array_equal(original.cell_column(name), resumed.cell_column(name))
    np.testing.assert_array_equal(original.fields(), resumed.fields())
    assert original.substrate("stored_carbon")[0] > 0
    assert np.all(original.cell_column("intracellular_stored_carbon") >= 0)


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for coupled GPU run")
def test_native_gpu_glycolysis_acid_restart_preserves_release_and_ph(tmp_path):
    checkpoint = tmp_path / "glycolysis-acid.pc"
    first = _run_native("membrane_glycolysis_acid", tmp_path / "original",
                        checkpoint=checkpoint, checkpoint_interval=1.1)
    second = _run_native("membrane_glycolysis_acid", tmp_path / "resumed", resume=checkpoint)
    assert first.returncode == 0 and second.returncode == 0
    original = Snapshot(tmp_path / "original/run/final.json")
    resumed = Snapshot(tmp_path / "resumed/run/final.json")
    for name in ("metabolic_release_acid", "metabolic_release_lactate", "extracellular_ph",
                 "intracellular_lactate", "biomass_produced", "atp_total"):
        np.testing.assert_array_equal(original.cell_column(name), resumed.cell_column(name))
    np.testing.assert_array_equal(original.fields(), resumed.fields())
    assert original.substrate("acid")[0] > 0
    assert np.all(original.cell_column("extracellular_ph") < 7.4)


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for coupled GPU run")
def test_native_shared_buffer_oxygen_switch_biomass_reuse_and_budget(tmp_path):
    cells_text = ("x,y,z,type,volume\n"
                  "-2,0,0,HCT116,1800\n"
                  "0,0,0,HCT116,2494\n"
                  "2,0,0,HCT116,3200\n")

    def run(name, shared, diagnostic=False):
        directory = tmp_path / name
        directory.mkdir()
        cells = directory / "cells.csv"
        cells.write_text(cells_text)
        settings = coupled_switch.build_settings("membrane_biosynthesis")
        assert "buffer_model" in settings and "biosynthesis" in settings["cell_definitions"][0]["phenotype"]["metabolism"]
        if shared:
            settings["buffer_model"]["share_voxel_response"] = True
        settings["initial_conditions"]["cell_positions"].update(
            folder=str(directory), filename=cells.name)
        model = directory / "model.yaml"
        model.write_text(yaml.safe_dump(settings, sort_keys=False))
        env = dict(os.environ, PHYSICELL_REPORT_PHASE_TIMES="1", PHYSICELL_REPORT_STATE="1") if diagnostic else None
        result = launch(ROOT / "project_gpu", model, "--run-dir", directory / "run",
                        "--snapshots", "on", "--snapshot-format", "compact", env=env, timeout=120)
        assert result.returncode == 0, result.stderr[-1000:] + result.stdout[-1000:]
        initial = {item["name"]: float(item["initial_condition"])
                   for item in settings["microenvironment_setup"]["substrates"]}
        return directory / "run", result, initial

    baseline_dir, _, initial = run("baseline", False)
    shared_dir, diagnostic, _ = run("shared", True, True)
    shared_off_dir, _, _ = run("shared-off", True, False)
    baseline_paths = sorted(baseline_dir.glob("output*.json"))
    shared_paths = sorted(shared_dir.glob("output*.json"))
    off_paths = sorted(shared_off_dir.glob("output*.json"))
    assert len(baseline_paths) == len(shared_paths) == len(off_paths) == 8

    frames = []
    for base_path, shared_path, off_path in zip(baseline_paths, shared_paths, off_paths):
        base, shared, off = Snapshot(base_path), Snapshot(shared_path), Snapshot(off_path)
        ids = np.asarray(base.cell_column("ID"))
        assert len(ids) == 3 and len(set(ids)) == 3
        np.testing.assert_array_equal(base.cell_column("ID"), shared.cell_column("ID"))
        np.testing.assert_array_equal(shared.cells(), off.cells())
        np.testing.assert_allclose(shared.cells(), base.cells(), rtol=0, atol=2e-5)
        np.testing.assert_allclose(shared.fields(), base.fields(), rtol=0, atol=2e-5)
        oxygen = float(shared.substrate("oxygen")[0])
        expected_oxygen = 0.02 if float(shared.simulation_time) <= 1.0 else 0.2
        assert oxygen == pytest.approx(expected_oxygen, abs=2e-5)
        acid = float(shared.substrate("acid")[0])
        expected_ph = coupled_switch.equilibrium_ph(
            acid, initial_ph=coupled_switch.BUFFER_INITIAL_PH,
            water_p_kw=coupled_switch.BUFFER_WATER_PKW,
            components=coupled_switch.BUFFER_COMPONENTS)
        ph = np.asarray(shared.cell_column("extracellular_ph"))
        assert ph[0] == ph[1] == ph[2] == pytest.approx(expected_ph, abs=2e-5)
        frames.append(shared)

    # Acid field budget closes from the released acid-equivalent rate, while
    # biosynthesis runs and cell volume histories stay distinct.
    scale = coupled_switch.VOLUME_UM3 / 1000.0
    dt = coupled_switch.DT
    cumulative_acid = sum(
        float(np.sum(frame.cell_column("metabolic_release_acid"))) * dt for frame in frames)
    final_acid = float(frames[-1].substrate("acid")[0]) * scale
    assert initial["acid"] * scale + cumulative_acid == pytest.approx(final_acid, abs=2e-5)
    final = frames[-1]
    assert float(final.cell_column("biomass_produced").max()) > 0
    assert np.ptp(np.asarray(final.cell_column("total_volume"))) > 500
    # Buffer sharing must evaluate once per occupied voxel, not once per cell.
    text = diagnostic.stderr + diagnostic.stdout
    match = re.search(r"CUDA buffer_shared voxel_solves (\d+) cells (\d+) cleared (\d+)", text)
    assert match, text[-2000:]
    solves, assigned, _ = map(int, match.groups())
    assert solves > 0 and assigned > solves


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for coupled GPU run")
def test_native_shared_hybrid_matches_predeclared_frozen_observable(tmp_path):
    # Predeclared regression observable on existing seen frozen data (not a
    # biological calibration): final extracellular pH and biomass production
    # for membrane_biosynthesis under matched single-voxel two-cell conditions.
    frozen = json.loads(coupled_switch.FREEZE.read_text())
    row = frozen["cases"]["membrane_biosynthesis"]["steps"][-1]
    tol = frozen["comparison_tolerances"]
    settings = coupled_switch.build_settings("membrane_biosynthesis")
    settings["buffer_model"]["share_voxel_response"] = True
    settings["cell_definitions"][0]["phenotype"]["metabolism"]["share_voxel_response"] = True
    settings["initial_conditions"]["cell_positions"].update(
        folder=str(coupled_switch.CELLS.parent), filename=coupled_switch.CELLS.name)
    model = tmp_path / "model.yaml"
    model.write_text(yaml.safe_dump(settings, sort_keys=False))
    result = launch(ROOT / "project_gpu", model, "--run-dir", tmp_path / "run",
                    "--snapshots", "on", "--snapshot-format", "compact", timeout=120)
    assert result.returncode == 0, result.stderr[-1200:] + result.stdout[-1200:]
    final = Snapshot(tmp_path / "run/final.json")
    assert float(final.simulation_time) == pytest.approx(row["time_min"])
    order = np.argsort(final.cell_column("ID"))
    np.testing.assert_allclose(np.asarray(final.cell_column("extracellular_ph"))[order],
                               row["extracellular_ph"], rtol=0, atol=tol["ph_abs"])
    np.testing.assert_allclose(np.asarray(final.cell_column("biomass_produced"))[order],
                               row["biosynthesis"]["biomass_produced"], rtol=0,
                               atol=tol["biosynthesis_fmol_abs"])
