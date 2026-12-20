"""Synthetic checks for endpoint-consistent critical-radius switch equations."""

import math

from examples.tumor_biology.melanoma_core_fresh_switch import (
    critical_radius,
    memory_at,
    switched_core,
)


def test_memory_direction_and_repaired_endpoint_mapping():
    assert memory_at(0.0, 0.5, True) == 0.0
    assert memory_at(0.0, 0.5, False) == 1.0
    assert memory_at(100.0, 0.5, True) == 1.0
    assert memory_at(100.0, 0.5, False) == 0.0

    rc_n, rc_h, alpha = 290.0, 258.0, 0.12
    assert critical_radius(rc_n, rc_h, alpha, 0.0, "legacy") == rc_n
    assert critical_radius(rc_n, rc_h, alpha, 0.0, "repaired") == rc_n
    assert critical_radius(rc_n, rc_h, alpha, 1.0, "repaired") == rc_h
    assert not math.isclose(critical_radius(rc_n, rc_h, alpha, 1.0, "legacy"), rc_h)


def test_fresh_switch_predictions_use_repaired_mapping():
    normoxia = (0.29, 0.0, 290.0, 285.0)
    hypoxia = (0.37, 0.94, 258.0, 236.0)
    alpha = 0.12
    legacy = switched_core(normoxia, hypoxia, alpha, 0.5, 289.0, 2, [3, 4],
                           mapping="legacy", rising=True)
    repaired = switched_core(normoxia, hypoxia, alpha, 0.5, 289.0, 2, [3, 4],
                             mapping="repaired", rising=True)
    assert legacy[3]["hypoxic"] < repaired[3]["hypoxic"]
    assert repaired[3]["inhibited"] > legacy[3]["inhibited"]
