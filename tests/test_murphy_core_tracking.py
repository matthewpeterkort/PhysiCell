"""Tests and calibration checks for calibrated Murphy brightfield core tracking."""

import math

import numpy as np
import pytest

from examples.tumor_biology import murphy_core_tracking as tracking


def test_figure_aa_overlay_calibration_table():
    rows = tracking.load_overlays()
    assert [row["panel"] for row in rows] == ["R15", "R18", "R17", "R16"]
    assert [row["time_hours"] for row in rows] == [0.0, 8.0, 16.0, 24.0]
    assert all(row["core_radius_px"] < row["outer_radius_px"] for row in rows)


def test_synthetic_brightfield_frame_segments_outer_and_core():
    if tracking.cv2 is None:
        pytest.skip("OpenCV unavailable")
    yy, xx = np.mgrid[0:240, 0:240]
    background = 200.0 + 0.05 * (xx - 120) - 0.03 * (yy - 120)
    gray = background.copy()
    outer = (xx - 120) ** 2 + (yy - 120) ** 2 <= 60 ** 2
    core = (xx - 135) ** 2 + (yy - 120) ** 2 <= 20 ** 2
    gray[outer] = 0.60 * background[outer]
    gray[core] = 0.02 * background[core]

    metrics = tracking.analyze_frame(gray, sensitivity_fractions=(0.04, 0.05, 0.06))
    assert metrics["core_present"]
    assert metrics["outer_radius_px"] == pytest.approx(60.0, abs=1.5)
    assert metrics["core_radius_px"] == pytest.approx(20.0, abs=1.5)
    assert metrics["outer_cx_px"] == pytest.approx(120.0, abs=1.5)
    assert metrics["core_cx_px"] == pytest.approx(135.0, abs=1.5)
    assert metrics["core_offset_over_outer_radius"] == pytest.approx(0.25, abs=0.03)
    assert metrics["core_fragments"] == 1
    assert set(metrics["sensitivity"]) == {"0.04", "0.05", "0.06"}


def test_calibrated_tracker_matches_published_figure_aa_overlays():
    if tracking.cv2 is None:
        pytest.skip("OpenCV unavailable")
    if not tracking.DEFAULT_FIGURE_DIR.exists():
        pytest.skip("Figure AA extracted panels are absent")
    calibration = tracking.calibrate_figure_aa()
    assert len(calibration["panels"]) == 4
    assert calibration["mean_abs_core_radius_error_px"] < 4.0
    assert calibration["mean_abs_outer_radius_error_px"] < 4.0
    assert calibration["mean_core_centroid_error_px"] < 4.0
    assert calibration["mean_outer_centroid_error_px"] < 4.0
    for panel in calibration["panels"]:
        assert math.isfinite(panel["core_centroid_error_px"])


def test_track_summary_reports_offset_and_sensitivity():
    rows = [
        {
            "time_hours": 0.0,
            "outer_radius_px": 100.0,
            "core_radius_px": 30.0,
            "core_area_px2": 900,
            "core_present": True,
            "core_offset_px": 10.0,
            "core_offset_over_outer_radius": 0.1,
            "core_fragments": 1,
            "sensitivity": {"0.05": {"core_area_px2": 900, "core_radius_px": 30.0,
                                     "core_offset_over_outer_radius": 0.1,
                                     "core_fragments": 1}},
        },
        {
            "time_hours": 24.0,
            "outer_radius_px": 110.0,
            "core_radius_px": 40.0,
            "core_area_px2": 1600,
            "core_present": True,
            "core_offset_px": 55.0,
            "core_offset_over_outer_radius": 0.5,
            "core_fragments": 2,
            "sensitivity": {"0.05": {"core_area_px2": 1600, "core_radius_px": 40.0,
                                     "core_offset_over_outer_radius": 0.5,
                                     "core_fragments": 2}},
        },
    ]
    summary = tracking.summarize_track(rows)
    assert summary["max_core_offset_over_outer_radius"] == pytest.approx(0.5)
    assert summary["max_core_offset_time_hours"] == 24.0
    assert summary["max_core_fragments"] == 2
    assert summary["threshold_sensitivity"]["0.05"]["max_core_offset_over_outer_radius"] == pytest.approx(0.5)
