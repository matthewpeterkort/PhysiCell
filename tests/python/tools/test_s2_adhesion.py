"""Offline checks for the S2 observation protocol and published reference data."""

import csv
import re
from pathlib import Path

import pytest
from physicell.composition.sources import read_input

STUDY = Path(__file__).resolve().parents[3] / "examples/epithelial_mechanics/adhesion"
CONFIG = STUDY / "experiment.yaml"


@pytest.fixture
def experiment():
    return read_input(CONFIG, whole=True)


def test_source_manifest(experiment):
    sources = experiment["sources"]
    with (STUDY / sources["manifest"]).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    files = {row["id"]: row for row in rows}
    assert len(rows) == len(files) == 4
    assert files.keys() == {value for key, value in sources.items() if key != "manifest"}
    for row in rows:
        assert int(row["bytes"]) > 0
        assert re.fullmatch("[0-9a-f]{64}", row["sha256"])
    workbook = files[sources["measurements"]]
    assert workbook["doi"] == "10.1038/s41467-026-76793-w"
    assert workbook["version_id"] == "PMC13582967.1"
    assert workbook["filename"] == "41467_2026_76793_MOESM14_ESM.xlsx"
    assert workbook["verification"] == "computed_from_pmc"
    for role, file_id, label in (
        ("design", "4883952", "README.md"),
        ("time_series", "4883948", "TimeSeries"),
        ("laser", "4883947", "LaserAblation"),
    ):
        row = files[sources[role]]
        assert row["doi"] == "10.5061/dryad.m37pvmdjf"
        assert (row["version"], row["version_id"]) == ("v3", "454899")
        assert row["file_id"] == file_id and label in row["filename"]
        assert row["verification"] == "publisher_digest_pending_verification"


def test_matched_decma_cohorts(experiment):
    assert experiment["name"] == "s2_decma1"
    order = experiment["comparison"]["order"]
    assert len(order) == len(set(order)) == 5
    assert set(order) == experiment["records"].keys()
    arms = [read_input(f"{CONFIG}#{name}") for name in order]
    assert read_input(CONFIG) == arms[0] == experiment["records"]["sham"]
    assert [arm["group"] for arm in arms] == ["Control", "G2", "G3", "G4", "G5"]
    assert [arm["decma1_ug_ml"] for arm in arms] == [0, 2.5, 5, 7.5, 10]
    assert [arm["control"] for arm in arms] == [None] + ["sham"] * 4
    assert [arm["ablation_sites"] for arm in arms] == [50, 49, 50, 50, 27]
    for arm in arms:
        assert arm.keys() == {"group", "decma1_ug_ml", "control", "ablation_sites"}
    assert experiment["comparison"]["replicate"] == "island"
    assert experiment["protocol"]["islands"] == [f"island_{i}" for i in range(1, 5)]


def test_treatment_and_cut_clocks(experiment):
    protocol = experiment["protocol"]
    assert protocol["origin"] == "DECMA-1 or sham medium addition"
    imaging = protocol["imaging"]
    times = [imaging["first_min"] + i * imaging["interval_min"] for i in range(imaging["frames"])]
    assert times == list(range(90, 1531, 15))
    assert protocol["motion_min"] == [4 * 60, 24 * 60]
    assert protocol["steady_min"] == [23 * 60, 24 * 60]
    laser = protocol["laser"]
    assert laser["window_min"] == [12 * 60, 21 * 60]
    assert laser["origin"] == "ablation" and laser["interval_s"] == 1
    force = experiment["comparison"]["force_checks"]
    assert force["rms_traction"]["unit"] == "Pa"
    assert force["rms_traction"]["window"] == "steady_min"
    assert force["initial_recoil"]["unit"] == "um/s"
    assert laser[force["initial_recoil"]["window"]] == [0, 8]


def test_joint_readouts(experiment):
    comparison = experiment["comparison"]
    motion = comparison["fluidity"]
    assert motion["msd"] == {"unit": "um^2", "window": "motion_min", "lag_min": [15, 375]}
    slope = motion["gamma2"]
    assert slope["log_log_fit_lag_min"] == [2.5 * 60, 6.25 * 60]
    assert slope["unit"] == "dimensionless"
    diffusivity = motion["self_diffusivity"]
    assert diffusivity["unit"] == "um^2/h"
    relaxation = comparison["rearrangement"]
    assert relaxation["metric"] == "DDM relaxation time"
    assert relaxation["inverse_wave_number_um"] == 17
    assert relaxation["scattering_level"] == "1/e" and relaxation["unit"] == "h"
    for metric, row, direction in (
        (slope, 76, "increase"),
        (diffusivity, 90, "increase"),
        (relaxation, 103, "decrease"),
    ):
        assert metric["figure_1_row"] == row and metric["direction"] == direction
        assert len(metric["means"]) == len(comparison["order"])
        sham, *treated = metric["means"]
        for value in treated:
            assert value > sham if direction == "increase" else value < sham
    shape = comparison["shape"]
    assert shape["metric"] == "Voronoi perimeter / sqrt(area)"
    assert shape["unit"] == "dimensionless" and shape["window"] == "steady_min"
    assert shape["distribution"] == "P(q)" and shape["figure_1_row"] == 323
    sham, *treated = shape["means"]
    assert len(treated) == 4
    assert max(abs(q - sham) for q in treated) == pytest.approx(0.02982)
    assert motion["magnitude_tolerance"] is None
    assert relaxation["magnitude_tolerance_h"] is None
    assert shape["equivalence_margin"] is None and shape["distribution_tolerance"] is None
