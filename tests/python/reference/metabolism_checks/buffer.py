"""Equilibrium extracellular buffer readout (PMC6486606).

The model uses explicit monoprotic weak-acid/base buffers and/or an open
CO2/HCO3- component. Acid equivalents are an explicit input; pH is never
inferred from lactate concentration alone.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

# Michl, Park & Swietach, Commun Biol 2019, DOI 10.1038/s42003-019-0393-7
# (PMC6486606): pKa(CO2/HCO3-) 6.15 at 37 C, CO2 solubility 0.024 M/atm;
# 5% CO2 gives 1.2 mM dissolved CO2; HEPES pKa 7.3 at 37 C.
BICARBONATE_PKA = 6.15
CO2_SOLUBILITY_M_PER_ATM = 0.024
CO2_5_PERCENT_MM = 1.2
HEPES_PKA = 7.3


def _number(name: str, value: Any, *, zero_ok: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value < 0 or (not zero_ok and value == 0):
        raise ValueError(f"{name} must be positive" if not zero_ok else f"{name} must be nonnegative")
    return float(value)


def _components(components: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if not components:
        raise ValueError("At least one buffer component is required")
    if len(components) > 8:
        raise ValueError("At most eight buffer components are supported")
    result = []
    names = set()
    for component in components:
        name = str(component.get("name", ""))
        if not name.strip() or name in names:
            raise ValueError("Buffer components require unique nonempty names")
        names.add(name)
        kind = component.get("kind", "closed")
        pka = _number("pka", component.get("pka"))
        if pka > 14.0:
            raise ValueError("pka must be at most fourteen")
        total = _number("total_mM", component.get("total_mM", 0), zero_ok=True)
        co2 = _number("co2_mM", component.get("co2_mM", 0), zero_ok=True)
        if kind == "closed":
            if total <= 0 or co2 != 0:
                raise ValueError("Closed buffer requires positive total_mM and zero co2_mM")
        elif kind == "open_co2":
            if co2 <= 0 or total != 0:
                raise ValueError("Open CO2 buffer requires positive co2_mM and zero total_mM")
        else:
            raise ValueError("Unknown buffer component kind")
        result.append({"name": name, "kind": kind, "pka": pka, "total_mM": total, "co2_mM": co2})
    return result


def _base_at_ph(component: Mapping[str, Any], ph: float) -> float:
    if component["kind"] == "closed":
        return component["total_mM"] / (1.0 + 10.0 ** (component["pka"] - ph))
    return component["co2_mM"] * 10.0 ** (ph - component["pka"])


def buffer_residual(ph: float, acid_equivalents_mM: float, *, initial_ph: float,
                    water_p_kw: float, components: Sequence[Mapping[str, Any]]) -> float:
    """Residual of the proton balance: added acid minus buffer/water response."""
    h = 1000.0 * 10.0 ** (-ph)
    oh = 1000.0 * 10.0 ** (ph - water_p_kw)
    h0 = 1000.0 * 10.0 ** (-initial_ph)
    oh0 = 1000.0 * 10.0 ** (initial_ph - water_p_kw)
    consumed = sum(_base_at_ph(c, initial_ph) - _base_at_ph(c, ph) for c in components)
    consumed += (h - h0) - (oh - oh0)
    return consumed - acid_equivalents_mM


def equilibrium_ph(acid_equivalents_mM: float, *, initial_ph: float, water_p_kw: float,
                   components: Sequence[Mapping[str, Any]]) -> float:
    """Solve explicit buffer proton balance for extracellular pH (0..14)."""
    acid = _number("acid_equivalents_mM", acid_equivalents_mM, zero_ok=True)
    initial = _number("initial_ph", initial_ph)
    if not 0.0 <= initial <= 14.0:
        raise ValueError("initial_ph must be between zero and fourteen")
    kw = _number("water_p_kw", water_p_kw)
    parsed = _components(components)
    if acid == 0.0:
        return initial
    low, high = 0.0, 14.0
    for _ in range(80):
        mid = 0.5 * (low + high)
        residual = buffer_residual(mid, acid, initial_ph=initial, water_p_kw=kw, components=parsed)
        if residual > 0:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def buffer_capacity(ph: float, components: Sequence[Mapping[str, Any]]) -> float:
    """Closed-buffer differential capacity beta = d(acid)/d(-pH) in mM/pH.

    Open CO2 is not included in this closed capacity diagnostic.
    """
    slope = 0.0
    for component in _components(components):
        if component["kind"] != "closed":
            continue
        ratio = 10.0 ** (component["pka"] - ph)
        slope += 2.302585092994046 * component["total_mM"] * ratio / (1.0 + ratio) ** 2
    return slope
