"""Frozen calibration/held-out check for HCT116 lactate yield."""

import pytest

from examples.metabolism.lactate_benchmark import (
    CALIBRATION,
    HELD_OUT,
    assess,
    fit_yield,
    manifest,
    proportional_yield,
)


def test_lactate_yield_calibration_transfer_fails_held_out():
    assert fit_yield() == pytest.approx(498.60 / 302.20)
    frozen = manifest()
    result = assess(frozen)
    predicted = proportional_yield(HELD_OUT.glucose_fmol_cell_h, fit_yield())
    assert result["held_out_prediction_fmol_cell_h"] == pytest.approx(predicted)
    assert result["held_out_prediction_fmol_cell_h"] == pytest.approx(834.85, abs=0.1)
    assert result["held_out_residual_fmol_cell_h"] == pytest.approx(-160.75, abs=0.1)
    assert result["held_out_tolerance_fmol_cell_h"] == pytest.approx(152.2, abs=1.0)
    assert result["held_out_passed"] is False
    assert result["held_out_z_score"] < -2.0
    assert result["reserved_only_residual_fmol_cell_h"] == pytest.approx(3.84, abs=0.1)
