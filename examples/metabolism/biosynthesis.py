"""Explicit stoichiometric biomass demand with separate maintenance.

The allocation is a conserved substrate budget. Maintenance demands are paid
first, then biomass synthesis is limited by the least-supplied biomass
precursor after maintenance. Coefficients are explicit inputs; this module does
not install an unmeasured HCT116 biomass composition or rate.

Evidence context: Gaglio et al. 2020 (DOI 10.1186/s40170-020-00227-4) fitted an
HCT116 biomass reaction in arbitrary flux units with 15 precursors and omitted
complex lipids/nucleotides; Moscardo Garcia et al. 2021
(DOI 10.1016/j.isci.2021.103110) showed growth predictions depend on the
biomass formulation. Those data cannot provide an absolute HCT116 composition.
Callers must supply explicit stoichiometry and maintenance rates, with
numerical tests using clearly labeled synthetic values.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

_TOL = 1e-12


def _number(name: str, value: Any, *, zero_ok: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value < 0 or (not zero_ok and value == 0):
        raise ValueError(f"{name} must be {'nonnegative' if zero_ok else 'positive'}")
    return float(value)


def _name(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("substrate name must be a nonempty string")
    return value


@dataclass(frozen=True, kw_only=True)
class BiomassStoichiometry:
    """One precursor requirement: fmol substrate per fmol biomass."""

    substrate: str
    coefficient: float

    def __post_init__(self) -> None:
        _name(self.substrate)
        object.__setattr__(self, "coefficient", _number("coefficient", self.coefficient))


@dataclass(frozen=True, kw_only=True)
class MaintenanceDemand:
    """One non-growth substrate demand: fmol substrate per cell per minute."""

    substrate: str
    rate: float

    def __post_init__(self) -> None:
        _name(self.substrate)
        object.__setattr__(self, "rate", _number("rate", self.rate, zero_ok=True))


@dataclass(frozen=True, kw_only=True)
class BiosynthesisModel:
    """Explicit stoichiometry, maintenance and requested biomass production rate."""

    stoichiometry: Sequence[BiomassStoichiometry]
    maintenance: Sequence[MaintenanceDemand] = ()
    requested_biomass_rate: float = 0.0

    def __post_init__(self) -> None:
        stoichiometry = tuple(self.stoichiometry)
        maintenance = tuple(self.maintenance)
        if not stoichiometry:
            raise ValueError("At least one biomass stoichiometry component is required")
        if any(not isinstance(item, BiomassStoichiometry) for item in stoichiometry):
            raise TypeError("stoichiometry must contain BiomassStoichiometry values")
        if any(not isinstance(item, MaintenanceDemand) for item in maintenance):
            raise TypeError("maintenance must contain MaintenanceDemand values")
        if len({item.substrate for item in stoichiometry}) != len(stoichiometry):
            raise ValueError("Biomass stoichiometry requires unique substrate names")
        if len({item.substrate for item in maintenance}) != len(maintenance):
            raise ValueError("Maintenance demands require unique substrate names")
        requested = _number("requested_biomass_rate", self.requested_biomass_rate, zero_ok=True)
        object.__setattr__(self, "stoichiometry", stoichiometry)
        object.__setattr__(self, "maintenance", maintenance)
        object.__setattr__(self, "requested_biomass_rate", requested)


@dataclass(frozen=True)
class BiomassAllocation:
    """Allocation result with an explicit per-substrate supply budget."""

    biomass_produced: float
    requested_biomass_rate: float
    supplied: dict[str, float]
    maintenance_consumed: dict[str, float]
    maintenance_shortfall: dict[str, float]
    maintenance_satisfied: bool
    biomass_consumed: dict[str, float]
    leftover: dict[str, float]
    limiting_substrates: tuple[str, ...]


def budget_residuals(allocation: BiomassAllocation) -> dict[str, float]:
    """Return supplied - maintenance - biomass - leftover for each substrate."""
    return {
        name: allocation.supplied[name]
        - allocation.maintenance_consumed.get(name, 0.0)
        - allocation.biomass_consumed.get(name, 0.0)
        - allocation.leftover.get(name, 0.0)
        for name in allocation.supplied
    }


def allocate_biomass(
    model: BiosynthesisModel,
    available_rates: Mapping[str, float],
) -> BiomassAllocation:
    """Allocate explicit substrate supply to maintenance and biomass demand.

    ``available_rates`` are realized substrate supplies in fmol/cell/min. Every
    substrate named by stoichiometry or maintenance must be present. Maintenance
    is paid first; any shortfall blocks biomass synthesis for that step. If
    maintenance is satisfied, biomass production is the minimum of the requested
    rate and each precursor's remaining-supply limit. No unavailable substrate
    is consumed and every supplied amount appears in maintenance, biomass or
    leftover.
    """
    if not isinstance(model, BiosynthesisModel):
        raise TypeError("model must be a BiosynthesisModel")
    if not isinstance(available_rates, Mapping):
        raise TypeError("available_rates must be a mapping")
    supplied: dict[str, float] = {}
    for raw_name, raw_value in available_rates.items():
        name = _name(raw_name)
        value = _number(f"available_rates[{name}]", raw_value, zero_ok=True)
        if name in supplied:
            raise ValueError(f"Duplicate available substrate {name}")
        supplied[name] = value

    required = {item.substrate for item in model.stoichiometry}
    required.update(item.substrate for item in model.maintenance)
    missing = sorted(required - set(supplied))
    if missing:
        raise ValueError("Missing available substrate rates for " + ", ".join(missing))

    maintenance_consumed = {name: 0.0 for name in supplied}
    maintenance_shortfall = {name: 0.0 for name in supplied}
    maintenance_satisfied = True
    for demand in model.maintenance:
        available = supplied[demand.substrate]
        consumed = min(available, demand.rate)
        maintenance_consumed[demand.substrate] = consumed
        shortfall = max(0.0, demand.rate - consumed)
        maintenance_shortfall[demand.substrate] = shortfall
        if shortfall > _TOL * max(1.0, demand.rate):
            maintenance_satisfied = False

    remaining = {
        name: max(0.0, supplied[name] - maintenance_consumed.get(name, 0.0))
        for name in supplied
    }
    biomass_produced = 0.0
    limiting: tuple[str, ...] = ()
    if maintenance_satisfied and model.requested_biomass_rate > 0.0:
        capacities = {
            item.substrate: remaining[item.substrate] / item.coefficient
            for item in model.stoichiometry
        }
        maximum = min(capacities.values())
        biomass_produced = min(model.requested_biomass_rate, maximum)
        if model.requested_biomass_rate - biomass_produced > _TOL * max(1.0, model.requested_biomass_rate):
            limiting = tuple(sorted(
                name for name, capacity in capacities.items()
                if abs(capacity - maximum) <= _TOL * max(1.0, maximum)
            ))

    biomass_consumed = {name: 0.0 for name in supplied}
    for item in model.stoichiometry:
        biomass_consumed[item.substrate] = item.coefficient * biomass_produced
    leftover = {
        name: max(0.0, remaining[name] - biomass_consumed.get(name, 0.0))
        for name in supplied
    }
    allocation = BiomassAllocation(
        biomass_produced=biomass_produced,
        requested_biomass_rate=model.requested_biomass_rate,
        supplied=supplied,
        maintenance_consumed=maintenance_consumed,
        maintenance_shortfall=maintenance_shortfall,
        maintenance_satisfied=maintenance_satisfied,
        biomass_consumed=biomass_consumed,
        leftover=leftover,
        limiting_substrates=limiting,
    )
    residual = max(abs(value) for value in budget_residuals(allocation).values())
    if residual > 1e-9 * max(1.0, max(supplied.values(), default=1.0)):
        raise AssertionError(f"Biosynthesis substrate budget failed: residual {residual}")
    return allocation
