"""Explicit acid-equivalent release coupled to glycolytic lactate export.

Lactic acid is monoprotic with pKa 3.86, so near physiological pH each exported
lactate can carry an explicitly supplied acid-equivalent stoichiometry. The
coefficient is a required caller input: it is not inferred from pH or lactate
alone, and no HCT116 acid-load parameter is implied. Buffer chemistry follows
Michl, Park & Swietach 2019 (PMC6486606); see tests/python/reference/metabolism_checks/buffer.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def _finite(name: str, value: float, *, upper: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value < 0 or (upper is not None and value > upper):
        boundary = f"between zero and {upper}" if upper is not None else "nonnegative"
        raise ValueError(f"{name} must be {boundary}")
    return float(value)


@dataclass(frozen=True)
class GlycolyticAcidRelease:
    lactate_fmol_per_min: float
    acid_fmol_per_min: float
    lactate_yield: float


def glycolytic_acid_release(
    source_glucose_flux: float,
    lactate_per_glucose: float,
    acid_per_lactate: float,
    *,
    memory: float = 0.0,
    hypoxic_lactate_per_glucose: float | None = None,
) -> GlycolyticAcidRelease:
    """Compute lactate and acid-equivalent release from realized glucose supply.

    Fluxes are fmol/cell/min; yields are mol product per mol glucose and acid
    equivalents per mol lactate. Memory linearly interpolates the lactate yield
    from normoxic to hypoxic values, matching the existing glycolysis kernel.
    """
    source = _finite("source_glucose_flux", source_glucose_flux)
    normal = _finite("lactate_per_glucose", lactate_per_glucose, upper=2.0)
    hypoxic = normal if hypoxic_lactate_per_glucose is None else _finite(
        "hypoxic_lactate_per_glucose", hypoxic_lactate_per_glucose, upper=2.0)
    acid_per = _finite("acid_per_lactate", acid_per_lactate)
    if acid_per == 0:
        raise ValueError("acid_per_lactate must be positive")
    memory_value = _finite("memory", memory, upper=1.0)
    lactate_yield = normal + memory_value * (hypoxic - normal)
    lactate = source * lactate_yield
    return GlycolyticAcidRelease(
        lactate_fmol_per_min=lactate,
        acid_fmol_per_min=lactate * acid_per,
        lactate_yield=lactate_yield,
    )
