"""Independent and native biosynthesis-to-cycle biomass-gate checks."""

import math

import pytest
from metabolism_checks.biomass_growth import (
    biomass_cycle_entry_rate,
    response_activation,
)


def test_biomass_gate_limits_and_combined_factors():
    zero = biomass_cycle_entry_rate(10.0, 0.0, 0.5)
    assert zero.cycle_entry_rate == 0.0 and zero.biomass_activation == 0.0
    half = biomass_cycle_entry_rate(10.0, 0.5, 0.5)
    assert half.biomass_activation == pytest.approx(0.5)
    assert half.cycle_entry_rate == pytest.approx(5.0)
    above = biomass_cycle_entry_rate(10.0, 2.0, 0.5)
    below = biomass_cycle_entry_rate(10.0, 0.25, 0.5)
    assert below.cycle_entry_rate < half.cycle_entry_rate < above.cycle_entry_rate
    powered = biomass_cycle_entry_rate(10.0, 1.0, 1.0, power=2.0)
    assert powered.biomass_activation == pytest.approx(0.5)
    combined = biomass_cycle_entry_rate(
        10.0, 0.5, 0.5, nutrient_activation=0.4, crowding_activation=0.25)
    assert combined.cycle_entry_rate == pytest.approx(10.0 * 0.4 * 0.75 * 0.5)
    assert response_activation(0.0, 1.0) == 0.0
    assert response_activation(1.0, 1.0) == pytest.approx(0.5)


@pytest.mark.parametrize("kwargs", [
    {"entry_rate": -1.0}, {"biomass_production": -0.1},
    {"half_response": 0.0}, {"power": 0.0},
    {"nutrient_activation": 1.1}, {"crowding_activation": -0.1},
    {"half_response": math.nan},
])
def test_invalid_biomass_gate_inputs(kwargs):
    args = dict(entry_rate=1.0, biomass_production=1.0, half_response=1.0)
    args.update(kwargs)
    with pytest.raises(ValueError):
        biomass_cycle_entry_rate(**args)
