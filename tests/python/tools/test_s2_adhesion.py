"""Offline checks for the S2 observation protocol and published reference data."""

import csv
import re
from pathlib import Path

import numpy as np
import pytest
from physicell.composition.sources import read_input
from physicell.microscopy import msd_exponent, track_msd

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


@pytest.fixture
def motion(experiment):
    protocol = experiment["protocol"]
    fluidity = experiment["comparison"]["fluidity"]
    imaging = protocol["imaging"]
    first, last = fluidity["msd"]["lag_min"]
    return {
        **imaging,
        "pixel_um": 0.5,  # Synthetic calibration
        "window_min": protocol[fluidity["msd"]["window"]],
        "lag_min": np.arange(first, last + 1, imaging["interval_min"]),
        "fit_min": fluidity["gamma2"]["log_log_fit_lag_min"],
    }


def test_island_motion_on_treatment_clock(experiment, motion):
    frames = range(motion["frames"])
    assert len(frames) == 97
    moving = []
    for i in frames:
        t = motion["first_min"] + i * motion["interval_min"]
        # 3 and 4 pixels per frame. Extreme positions just outside the window.
        xy = (3 * i, 4 * i) if 240 <= t <= 1440 else (10000, 20000)
        moving.append((7, i, *xy))
    stationary = [(7, i, 80, 32) for i in frames]
    a, b = experiment["protocol"]["islands"][:2]
    samples = {("sham", a): moving, ("sham", b): stationary, ("low", a): stationary}
    results = {sample: track_msd(rows, **motion) for sample, rows in samples.items()}
    curve = results.pop(("sham", a))
    k = np.arange(1, 26)
    np.testing.assert_array_equal(curve["lag_min"], 15 * k)
    np.testing.assert_array_equal(curve["pair_counts"], 81 - k)
    speed_um_min = 5 * 0.5 / 15
    np.testing.assert_allclose(curve["msd_um2"], speed_um_min**2 * (15 * k)**2)
    assert curve["gamma"] == pytest.approx(2)
    for still in results.values():
        np.testing.assert_array_equal(still["pair_counts"], 81 - k)
        np.testing.assert_array_equal(still["msd_um2"], 0)
        assert np.isnan(still["gamma"])


def test_fractional_frame_interval():
    curve = track_msd(
        [(0, i, i, 0) for i in range(4)], first_min=0, interval_min=0.1, frames=4,
        pixel_um=1, window_min=[0, 0.3], lag_min=np.arange(1, 4) * 0.1, fit_min=[0.2, 0.3],
    )
    np.testing.assert_array_equal(curve["pair_counts"], [3, 2, 1])
    assert curve["gamma"] == pytest.approx(2)


def test_equal_pair_weight_and_calibration(motion):
    rows = [(1, 10, 0, 0), (2, 11, 0, 6), (1, 12, 6, 0), (1, 11, 2, 0), (2, 10, 0, 0)]
    curve = track_msd(rows, **motion)
    # At one frame the two tracks contribute [1, 4] and [9] square microns.
    np.testing.assert_array_equal(curve["pair_counts"][:2], [3, 1])
    np.testing.assert_allclose(curve["msd_um2"][:2], [14 / 3, 9])
    motion["pixel_um"] *= 2
    doubled = track_msd(rows, **motion)
    np.testing.assert_allclose(doubled["msd_um2"], 4 * curve["msd_um2"])


def test_missing_frames_and_broken_identity(motion):
    # Two observations ten frames apart, then a new segment after a break.
    rows = [(1, 10, 1, 2), (1, 20, 7, 10), (2, 21, 100, 200)]
    curve = track_msd(rows, **motion)
    supported = curve["lag_min"] == 150
    np.testing.assert_array_equal(curve["pair_counts"], supported.astype(int))
    assert curve["msd_um2"][supported].item() == 25
    assert np.isnan(curve["msd_um2"][~supported]).all()
    assert np.isnan(curve["gamma"])
    empty = track_msd([], **motion)
    assert np.isnan(empty["msd_um2"]).all() and np.isnan(empty["gamma"])


def test_inclusive_long_lag_fit(motion):
    # Only the two fit endpoints have positive finite values inside the fit.
    lag = [15, 135, 150, 165, 180, 195, 375, 390]
    msd = [1, 81, 10, 0, np.nan, np.inf, 25, 1]
    assert msd_exponent(lag, msd, fit_min=motion["fit_min"]) == pytest.approx(1)
    # In base 2, log lags [0, 1, 2, 3] and log MSD [0, 3, 2, 3]
    # have centered cross-product 4 and lag sum of squares 5.
    assert msd_exponent([1, 2, 4, 8], [1, 8, 4, 8], fit_min=[1, 8]) == pytest.approx(4 / 5)
    with pytest.raises(ValueError):
        msd_exponent([1, 1], [2, 3], fit_min=[1, 2])


@pytest.mark.parametrize("row", [
    (1, 10, 3, 4), (1, 10, 1, 2), (-1, 10, 1, 2), (1, 10.5, 1, 2),
    (1, -1, 1, 2), (1, 97, 1, 2), (1, 11, np.nan, 2), (1, 11, 2, np.inf), (1, 11, 2),
])
def test_invalid_track_observation(motion, row):
    with pytest.raises(ValueError):
        track_msd([(1, 10, 1, 2), row], **motion)


@pytest.mark.parametrize(("key", "value"), [
    ("pixel_um", 0), ("pixel_um", np.nan), ("frames", 2.5), ("first_min", np.inf),
    ("interval_min", 0), ("interval_min", -1), ("window_min", [10, 5]), ("window_min", [0, np.nan]),
    ("lag_min", []), ("lag_min", [0]), ("lag_min", [15, 16]), ("lag_min", [15, 15]),
    ("lag_min", [30, 15]), ("lag_min", [np.inf]), ("fit_min", [0, 15]), ("fit_min", [30, 15]),
])
def test_invalid_motion_protocol(motion, key, value):
    motion[key] = value
    with pytest.raises(ValueError):
        track_msd([], **motion)
