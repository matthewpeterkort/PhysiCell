"""Explicit biomass-to-volume growth coupling reference.

Each fmol of realized biomass production can add an explicitly supplied volume
of cell material (um^3 per fmol). The increment preserves the cell's current
fluid fraction by allocating the same fraction to fluid and the remainder to
cytoplasmic solid; nuclear volume is unchanged. This is an opt-in geometric
coupling with a required caller coefficient, not a measured HCT116 dry-mass to
volume relation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

FOUR_THIRDS_PI = 4.188790204786391


def _finite(name: str, value: float, *, nonnegative: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if nonnegative and value < 0:
        raise ValueError(f"{name} must be nonnegative")
    if not nonnegative and value <= 0:
        raise ValueError(f"{name} must be positive")
    return float(value)


@dataclass(frozen=True)
class BiomassVolumeResult:
    total_volume: float
    fluid_volume: float
    nuclear_volume: float
    cytoplasmic_volume: float
    cytoplasmic_fluid: float
    cytoplasmic_solid: float
    fluid_fraction: float
    radius: float
    surface_area: float


def biomass_volume_increment(biomass_produced_fmol_per_min: float,
                             volume_per_biomass_fmol: float,
                             dt: float) -> float:
    """Return added cell volume in um^3 over dt, requiring a positive coefficient."""
    biomass = _finite("biomass_produced_fmol_per_min", biomass_produced_fmol_per_min)
    coefficient = _finite("volume_per_biomass_fmol", volume_per_biomass_fmol, nonnegative=False)
    step = _finite("dt", dt, nonnegative=False)
    return biomass * coefficient * step


def apply_biomass_volume(total_volume: float, fluid_volume: float,
                         nuclear_volume: float, cytoplasmic_volume: float,
                         cytoplasmic_fluid: float, cytoplasmic_solid: float,
                         increment: float) -> BiomassVolumeResult:
    """Apply a nonnegative volume increment preserving fluid fraction and nuclear volume."""
    total = _finite("total_volume", total_volume)
    fluid = _finite("fluid_volume", fluid_volume)
    nuclear = _finite("nuclear_volume", nuclear_volume)
    cytoplasmic = _finite("cytoplasmic_volume", cytoplasmic_volume)
    cyto_fluid = _finite("cytoplasmic_fluid", cytoplasmic_fluid)
    cyto_solid = _finite("cytoplasmic_solid", cytoplasmic_solid)
    added = _finite("increment", increment)
    if abs(nuclear + cytoplasmic - total) > 1e-8 * max(1.0, total):
        raise ValueError("nuclear + cytoplasmic volume must equal total_volume")
    if abs(cyto_fluid + cyto_solid - cytoplasmic) > 1e-8 * max(1.0, cytoplasmic):
        raise ValueError("cytoplasmic fluid + solid must equal cytoplasmic_volume")
    if fluid > total + 1e-8 * max(1.0, total):
        raise ValueError("fluid_volume cannot exceed total_volume")
    if added == 0:
        fraction = fluid / (1e-16 + total)
        radius = (total / FOUR_THIRDS_PI) ** (1.0 / 3.0) if total > 0 else 0.0
        surface = (total / radius) * 3.0 if radius > 0 else 0.0
        return BiomassVolumeResult(total, fluid, nuclear, cytoplasmic,
                                   cyto_fluid, cyto_solid, fraction, radius, surface)
    if total <= 0:
        raise ValueError("positive volume increment requires positive total_volume")
    fraction = min(1.0, max(0.0, fluid / total))
    added_fluid = added * fraction
    new_fluid = fluid + added_fluid
    new_cyto_fluid = cyto_fluid + added_fluid
    new_cyto_solid = cyto_solid + added - added_fluid
    new_cytoplasmic = cytoplasmic + added
    new_total = total + added
    radius = (new_total / FOUR_THIRDS_PI) ** (1.0 / 3.0)
    surface = (new_total / radius) * 3.0
    return BiomassVolumeResult(
        total_volume=new_total,
        fluid_volume=new_fluid,
        nuclear_volume=nuclear,
        cytoplasmic_volume=new_cytoplasmic,
        cytoplasmic_fluid=new_cyto_fluid,
        cytoplasmic_solid=new_cyto_solid,
        fluid_fraction=new_fluid / new_total,
        radius=radius,
        surface_area=surface,
    )
