"""Synthetic checks for reduced-switch and observation-metric helpers."""

import pytest

from examples.tumor_biology.melanoma_adaptation import (
    mask_non_surrounding_hypoxia,
    prediction_loss,
    prediction_metrics,
    switched_radii,
)
from examples.tumor_biology.melanoma_alpha_variant import switched_radii_alpha


def test_non_surrounding_hypoxic_signal_is_masked_only_for_hypoxic_readout():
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


def test_separate_alpha_timescale_reduces_to_single_memory_when_equal():
    training = (0.25, 4.0, 270.0, 240.0)
    held_out = (0.05, 0.4, 300.0, 160.0)
    single = switched_radii(training, held_out, 0.08, 2.0, 200.0, 2, [3, 4, 6])
    separate = switched_radii_alpha(training, held_out, 0.08, 2.0, 2.0, 200.0, 2, [3, 4, 6])
    for day in (3, 4, 6):
        for readout in ("outer", "inhibited", "necrotic", "hypoxic"):
            assert separate[day][readout] == pytest.approx(single[day][readout], rel=1e-12, abs=1e-12)
