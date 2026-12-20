"""Coupled oxygen-switch benchmark: reference limits, budgets, pairwise and restart."""

import json

import pytest
from metabolism_checks import coupled_switch
from metabolism_checks.coupled_switch import (
    DT,
    FINAL_TIME,
    FREEZE,
    VOLUME_UM3,
    compare_native,
)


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
