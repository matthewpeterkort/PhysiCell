"""Checks for the 40-layer metabolism comparison."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
from examples.metabolism import spatial_exchange as spatial


def test_column_preserves_assay_geometry_and_carbon_accounting():
    medium = spatial.DEPTH**2 * spatial.THICKNESS * spatial.LAYERS / spatial.CELLS
    assert medium == pytest.approx(0.2e12 / 95_000)
    for membrane in (False, True):
        for sample in spatial.reference(0.50, pulse=False, membrane=membrane):
            values = sample["fields"]
            assert np.isfinite(values).all() and np.all(values >= 0)
            assert values[0, 0] < values[0, -1] < 0.50
            glucose, lactate, gln, glu = values.mean(axis=1)
            consumed = lactate / spatial.coupled.LACTATE_PER_GLUCOSE
            pool = sample["inside"] * spatial.mao.CELL_VOLUME_UM3 / medium
            assert glucose + pool + consumed == pytest.approx(0.50, abs=1e-8)
            assert gln + glu / spatial.coupled.GLUTAMATE_YIELD == pytest.approx(2.0, abs=1e-8)


def test_oxygen_pulse_acts_through_the_glucose_pathway():
    control = spatial.reference(0.50, pulse=False, membrane=True)
    pulse = spatial.reference(0.50, pulse=True, membrane=True)
    np.testing.assert_allclose(pulse[0]["fields"], control[0]["fields"], rtol=0, atol=1e-8)
    assert pulse[1]["memory"] > 0.99
    assert pulse[-1]["memory"] < 1e-6
    a, b = pulse[-1]["fields"], control[-1]["fields"]
    assert a[0].mean() < b[0].mean()
    assert a[1].mean() > b[1].mean()
    np.testing.assert_allclose(a[2:], b[2:], rtol=0, atol=1e-7)


@pytest.mark.gpu
@pytest.mark.skipif(not (Path(__file__).resolve().parents[1] / "project_gpu").exists(),
                    reason="build project_gpu for the spatial coupled check")
def test_native_oxygen_pulse_matches_independent_solver(tmp_path):
    rows = spatial.run_case(tmp_path, 0.50, pulse=True, dt=1 / 128, membrane=True)
    assert [r["time_min"] for r in rows] == [60, 120, 240]
    for row in rows:
        assert row["max_profile_error_mM"] <= spatial.FIELD_TOL_MM
        assert row["max_bulk_error_mM"] <= spatial.FIELD_TOL_MM
        assert row["glucose_cell_layer_mM"] < row["glucose_far_layer_mM"]
