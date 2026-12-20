"""Numerical checks for reduced radial spheroid equations."""

import math

import pytest

from examples.tumor_biology.melanoma_benchmark import (
    MODEL_CONSTANTS,
    hypoxic_radius,
    inhibited_radius,
    necrotic_radius,
    simulate_spatial,
)


def test_radius_roots_satisfy_model_relations():
    outer, critical, waste_scale = 280.0, 233.0, 226.0
    necrotic = necrotic_radius(outer, critical)
    assert 0 < necrotic < outer
    assert critical ** 2 == pytest.approx(
        outer ** 2 - 3 * necrotic ** 2 + 2 * necrotic ** 3 / outer, rel=1e-7
    )
    inhibited = inhibited_radius(outer, necrotic, critical, waste_scale)
    assert necrotic < inhibited < outer
    assert waste_scale ** 2 == pytest.approx(
        outer ** 2 - inhibited ** 2 - 2 * necrotic ** 3 * (1 / inhibited - 1 / outer), rel=1e-7
    )
    hypoxic = hypoxic_radius(outer, necrotic, critical, 21.0)
    assert necrotic < hypoxic < outer
    threshold = MODEL_CONSTANTS["hypoxic_o2_threshold_percent"]
    value = 21.0 * (
        1 - (outer ** 2 - hypoxic ** 2) / critical ** 2
        + 2 * necrotic ** 3 * (1 / hypoxic - 1 / outer) / critical ** 2
    )
    assert value == pytest.approx(threshold, rel=1e-7)


def test_no_necrosis_or_inhibition_recovers_exponential_growth():
    growth = 0.21
    predictions = simulate_spatial(growth, 0.0, 1e6, 1e6, 200.0, 21.0, [0, 2, 6])
    assert predictions[0]["necrotic"] == 0
    assert predictions[0]["inhibited"] == 0
    for day in (2, 6):
        assert predictions[day]["outer"] == pytest.approx(
            200.0 * math.exp(growth * day / 3.0), rel=1e-8
        )
