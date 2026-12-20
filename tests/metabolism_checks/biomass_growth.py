"""Cycle-entry response to realized biomass production.

GrowthControl gates leaving the first live phase by explicit nutrient,
crowding and biomass-production response curves. Biomass production is the
existing biosynthesis readout in fmol/cell/min; its Hill-style activation uses
a required half-response and optional positive power, matching the engine's
nutrient/crowding response curve. No HCT116 biomass threshold or absolute rate
is implied by this equation; both are caller inputs for numerical testing only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def _finite(name: str, value: float, *, positive: bool = False, fraction: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    if fraction and value > 1:
        raise ValueError(f"{name} must be between zero and one")
    return float(value)


def response_activation(value: float, half_response: float, power: float = 1.0) -> float:
    """Hill activation ``value^p / (half^p + value^p)`` with zero at zero input."""
    value = _finite("value", value)
    half = _finite("half_response", half_response, positive=True)
    exponent = _finite("power", power, positive=True)
    if value == 0:
        return 0.0
    return 1.0 / (1.0 + (half / value) ** exponent)


@dataclass(frozen=True)
class BiomassGrowthRate:
    cycle_entry_rate: float
    biomass_activation: float


def biomass_cycle_entry_rate(
    entry_rate: float,
    biomass_production: float,
    half_response: float,
    *,
    power: float = 1.0,
    nutrient_activation: float = 1.0,
    crowding_activation: float = 0.0,
) -> BiomassGrowthRate:
    """Combined cycle-entry rate from explicit nutrient, crowding and biomass gates."""
    base = _finite("entry_rate", entry_rate)
    biomass = _finite("biomass_production", biomass_production)
    nutrient = _finite("nutrient_activation", nutrient_activation, fraction=True)
    crowding = _finite("crowding_activation", crowding_activation, fraction=True)
    activation = response_activation(biomass, half_response, power)
    return BiomassGrowthRate(
        cycle_entry_rate=base * nutrient * (1.0 - crowding) * activation,
        biomass_activation=activation,
    )
