"""Synthetic checks for delayed necrotic-core adaptation helpers."""

import pytest

from examples.tumor_biology.melanoma_adaptation import switched_radii
from examples.tumor_biology.melanoma_core_variant import simulate_core


def test_zero_core_delay_reproduces_baseline_switch_model():
    training = (0.25, 4.0, 270.0, 240.0)
    held_out = (0.05, 0.4, 300.0, 160.0)
    adaptation = {"alpha_ratio": 0.08, "tau": 2.0}
    candidate = simulate_core((training, held_out), 200.0, 21.0, [3, 4, 6], 0.0,
                              switch_day=2, adaptation=adaptation)
    baseline = switched_radii(training, held_out, 0.08, 2.0, 200.0, 2, [3, 4, 6])
    for day in (3, 4, 6):
        for readout in ("outer", "inhibited", "necrotic", "hypoxic"):
            assert candidate[day][readout] == pytest.approx(baseline[day][readout], rel=1e-12, abs=1e-12)


def test_separate_formation_and_clearance_reduce_to_single_when_equal():
    training = (0.25, 4.0, 270.0, 240.0)
    held_out = (0.05, 0.4, 300.0, 160.0)
    adaptation = {"alpha_ratio": 0.08, "tau": 2.0}
    single = simulate_core((training, held_out), 200.0, 21.0, [3, 4, 6], 1.0,
                           switch_day=2, adaptation=adaptation)
    equal = simulate_core((training, held_out), 200.0, 21.0, [3, 4, 6], 1.0,
                          switch_day=2, adaptation=adaptation, tau_clear=1.0)
    for day in (3, 4, 6):
        for readout in ("outer", "inhibited", "necrotic", "hypoxic"):
            assert equal[day][readout] == pytest.approx(single[day][readout], rel=1e-12, abs=1e-12)
