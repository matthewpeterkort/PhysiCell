"""Checks for the WM793b reoxygenation adaptation benchmark."""

import pytest

from examples.tumor_biology.melanoma_adaptation import (
    HELD_OUT_SWITCH,
    TRAINING_SWITCH,
    build_manifest,
    mask_non_surrounding_hypoxia,
    post_switch_rows,
    prediction_loss,
    prediction_metrics,
)
from examples.tumor_biology.melanoma_benchmark import MEASUREMENTS, load_measurements


@pytest.fixture(scope="module")
def rows():
    return load_measurements()


def test_frozen_adaptation_splits(rows):
    manifest = build_manifest(rows, MEASUREMENTS)
    training = post_switch_rows(rows, TRAINING_SWITCH)
    held_out = post_switch_rows(rows, HELD_OUT_SWITCH)
    assert manifest["splits"]["constant_endpoint_calibration"]["n_spheroids"] == 93
    assert manifest["splits"]["adaptation_training_switch"]["n_spheroids"] == 55
    assert manifest["splits"]["adaptation_held_out_switch"]["n_spheroids"] == 23
    assert {row["fname"] for row in training}.isdisjoint({row["fname"] for row in held_out})
    assert all(row["day"] > 2 for row in training)
    assert all(row["day"] > 4 for row in held_out)
    assert manifest["initial_conditions"]["training_switch_day2_mean_outer_um"] == pytest.approx(
        manifest["initial_conditions"]["hypoxia_day2_mean_outer_um"]
    )
    assert manifest["hypoxic_rows_excluded"]["hypoxia"] == 7
    assert manifest["hypoxic_rows_excluded"]["held_out_day4_switch"] == 2


def test_non_surrounding_pimonidazole_is_masked_only_for_hypoxic_readout():
    rows = [
        {"fname": "a", "hypoxic": 20.0, "necrotic": 40.0, "outer": 100.0},
        {"fname": "b", "hypoxic": 50.0, "necrotic": 40.0, "outer": 100.0},
    ]
    masked, count = mask_non_surrounding_hypoxia(rows)
    assert count == 1
    assert masked[0]["hypoxic"] is None
    assert masked[0]["outer"] == 100.0
    assert masked[1]["hypoxic"] == 50.0
    assert rows[0]["hypoxic"] == 20.0


def test_perfect_prediction_metrics_are_zero():
    rows = [
        {"day": 6, "outer": 210.0, "inhibited": 20.0, "necrotic": 3.0, "hypoxic": 0.0},
        {"day": 8, "outer": 240.0, "inhibited": 35.0, "necrotic": 3.0, "hypoxic": 6.0},
    ]
    predictions = {
        row["day"]: {name: row[name] for name in ("outer", "inhibited", "necrotic", "hypoxic")}
        for row in rows
    }
    assert prediction_loss(rows, predictions) == 0
    metrics = prediction_metrics(rows, predictions, draws=10)
    for readout in ("outer", "inhibited", "necrotic", "hypoxic"):
        assert metrics[readout]["rmse_um"] == pytest.approx(0)


def test_wm164_fresh_cell_line_switch_validation_fails_all_readouts(rows, tmp_path):
    import json

    from examples.tumor_biology.melanoma_adaptation import run_fit

    manifest = build_manifest(rows, MEASUREMENTS, "WM164")
    assert manifest["splits"]["constant_endpoint_calibration"]["n_spheroids"] == 63
    assert manifest["splits"]["adaptation_training_switch"]["n_spheroids"] == 40
    assert manifest["splits"]["adaptation_held_out_switch"]["n_spheroids"] == 28
    assert manifest["hypoxic_rows_excluded"]["training_day2_switch"] == 6
    assert manifest["hypoxic_rows_excluded"]["held_out_day4_switch"] == 8
    assert manifest["initial_conditions"]["normoxia_day2_mean_outer_um"] == pytest.approx(288.73, abs=0.1)
    assert manifest["initial_conditions"]["hypoxia_day2_mean_outer_um"] == pytest.approx(236.16, abs=0.1)
    assert manifest["initial_conditions"]["held_out_switch_day4_mean_outer_um"] == pytest.approx(251.84, abs=0.1)
    run_fit(rows, manifest, tmp_path, "WM164")
    result = json.loads((tmp_path / "results.json").read_text())
    assert result["recovery_time_days"] == pytest.approx(0.546, abs=0.005)
    assert result["training"]["aggregate"]["weighted_rmse_um"] == pytest.approx(60.80, abs=0.1)
    assert result["held_out"]["aggregate"]["weighted_rmse_um"] == pytest.approx(67.44, abs=0.1)
    assert not any(result["acceptance"]["training"].values())
    assert result["acceptance"]["held_out"]["outer"] is True
    assert not any(value for key, value in result["acceptance"]["held_out"].items() if key != "outer")
    diagnostics = json.loads((tmp_path / "diagnostics.json").read_text())
    assert diagnostics["constant_normoxia"]["aggregate"]["weighted_rmse_um"] == pytest.approx(49.01, abs=0.1)
    assert diagnostics["constant_hypoxia"]["aggregate"]["weighted_rmse_um"] == pytest.approx(37.31, abs=0.1)
    norm = diagnostics["constant_normoxia"]["by_day"]
    assert norm["necrotic"]["3"]["bias_um"] == pytest.approx(70.5, abs=0.1)
    assert norm["necrotic"]["4"]["bias_um"] == pytest.approx(80.6, abs=0.1)
    assert norm["hypoxic"]["2"]["bias_um"] == pytest.approx(-55.5, abs=0.1)
    assert norm["inhibited"]["3"]["bias_um"] == pytest.approx(39.2, abs=0.1)
    hypoxia = diagnostics["constant_hypoxia"]["by_day"]
    assert hypoxia["hypoxic"]["4"]["bias_um"] == pytest.approx(54.8, abs=0.1)
    assert hypoxia["inhibited"]["8"]["bias_um"] == pytest.approx(-43.0, abs=0.1)
    held = diagnostics["held_out_day4_switch_by_day"]
    assert held["hypoxic"]["6"]["bias_um"] == pytest.approx(-52.95, abs=0.1)
    assert held["necrotic"]["6"]["bias_um"] == pytest.approx(-22.06, abs=0.1)
    assert held["hypoxic"]["8"]["bias_um"] == pytest.approx(-84.31, abs=0.1)
    assert held["necrotic"]["8"]["bias_um"] == pytest.approx(20.67, abs=0.1)


def test_separate_alpha_timescale_reduces_to_single_memory_when_equal():
    from examples.tumor_biology.melanoma_adaptation import switched_radii
    from examples.tumor_biology.melanoma_alpha_variant import switched_radii_alpha

    training = (0.25, 4.0, 270.0, 240.0)
    held_out = (0.05, 0.4, 300.0, 160.0)
    single = switched_radii(training, held_out, 0.08, 2.0, 200.0, 2, [3, 4, 6])
    separate = switched_radii_alpha(training, held_out, 0.08, 2.0, 2.0, 200.0, 2, [3, 4, 6])
    for day in (3, 4, 6):
        for readout in ("outer", "inhibited", "necrotic", "hypoxic"):
            assert separate[day][readout] == pytest.approx(single[day][readout], rel=1e-12, abs=1e-12)
