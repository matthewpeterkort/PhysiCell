"""Synthetic checks for brightfield frame segmentation and tracking summaries."""

import numpy as np
import pytest

from examples.tumor_biology import murphy_core_tracking as tracking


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


def test_synthetic_ring_fit_and_background():
    yy, xx = np.mgrid[0:100, 0:100]
    mask = ((xx - 50) ** 2 + (yy - 40) ** 2 >= 18 ** 2) & ((xx - 50) ** 2 + (yy - 40) ** 2 <= 22 ** 2)
    cx, cy, radius = tracking.ring_fit(mask)
    assert cx == pytest.approx(50.0, abs=0.5)
    assert cy == pytest.approx(40.0, abs=0.5)
    assert radius == pytest.approx(20.0, abs=0.5)
    gray = 100.0 + 0.1 * xx
    background = tracking.fit_background(gray)
    assert background.shape == gray.shape
    assert np.isfinite(background).all()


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
