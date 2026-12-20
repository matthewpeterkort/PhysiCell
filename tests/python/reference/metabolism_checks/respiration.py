"""Independent oxygen, carbon and ATP rate checks with explicit inputs."""

from __future__ import annotations

import math

GLUCOSE_CARBONS = 6.0
LACTATE_CARBONS = 3.0


def atp_production_rate(oxygen_fmol_cell_min: float, lactate_fmol_cell_min: float, *,
                        p_to_o2: float, leak_weight: float, atp_linked_fraction: float,
                        leak_fraction: float, glycolytic_atp_per_lactate: float) -> dict:
    """Return ATP production rates in fmol/cell/min using Desousa et al. (2023), Eqs. 2–4."""
    for name, value in (("oxygen", oxygen_fmol_cell_min), ("lactate", lactate_fmol_cell_min)):
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} rate must be finite and nonnegative")
    for name, value in (("p_to_o2", p_to_o2), ("glycolytic_atp_per_lactate", glycolytic_atp_per_lactate)):
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    for name, value in (("leak_weight", leak_weight), ("atp_linked_fraction", atp_linked_fraction),
                        ("leak_fraction", leak_fraction)):
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be finite and between zero and one")
    if atp_linked_fraction + leak_fraction > 1.0 + 1e-12:
        raise ValueError("atp_linked_fraction and leak_fraction cannot sum above one")
    oxygen_atp_linked = atp_linked_fraction * oxygen_fmol_cell_min
    oxygen_leak = leak_fraction * oxygen_fmol_cell_min
    atp_oxidative = p_to_o2 * (oxygen_atp_linked + leak_weight * oxygen_leak)
    atp_glycolytic = glycolytic_atp_per_lactate * lactate_fmol_cell_min
    return {
        "oxygen_total_fmol_cell_min": oxygen_fmol_cell_min,
        "oxygen_atp_linked_fmol_cell_min": oxygen_atp_linked,
        "oxygen_leak_fmol_cell_min": oxygen_leak,
        "oxygen_unassigned_fmol_cell_min": oxygen_fmol_cell_min - oxygen_atp_linked - oxygen_leak,
        "lactate_release_fmol_cell_min": lactate_fmol_cell_min,
        "atp_oxidative_fmol_cell_min": atp_oxidative,
        "atp_glycolytic_fmol_cell_min": atp_glycolytic,
        "atp_total_fmol_cell_min": atp_oxidative + atp_glycolytic,
    }


def carbon_to_lactate_fraction(glucose_fmol_cell_h: float, lactate_fmol_cell_h: float) -> float:
    """Fraction of measured glucose carbon appearing as released lactate (max 1)."""
    return (LACTATE_CARBONS * lactate_fmol_cell_h) / (GLUCOSE_CARBONS * glucose_fmol_cell_h)


def stoichiometric_bound(glucose_fmol_cell_h: float, lactate_fmol_cell_h: float,
                         oxygen_fmol_cell_h: float) -> dict:
    if glucose_fmol_cell_h <= 0 or oxygen_fmol_cell_h <= 0:
        raise ValueError("Fractional budgets require positive glucose and oxygen rates")
    glycolytic_glucose = lactate_fmol_cell_h / 2.0
    residual_glucose = glucose_fmol_cell_h - glycolytic_glucose
    oxygen_for_residual_glucose = 6.0 * max(residual_glucose, 0.0)
    oxygen_gap = oxygen_fmol_cell_h - oxygen_for_residual_glucose
    return {
        "glucose_fmol_cell_h": glucose_fmol_cell_h,
        "lactate_fmol_cell_h": lactate_fmol_cell_h,
        "lactate_per_glucose": lactate_fmol_cell_h / glucose_fmol_cell_h,
        "glucose_carbon_to_lactate_fraction": carbon_to_lactate_fraction(
            glucose_fmol_cell_h, lactate_fmol_cell_h),
        "glycolytic_glucose_if_lactate_from_glucose": glycolytic_glucose,
        "residual_glucose_for_oxidation": residual_glucose,
        "o2_for_residual_glucose_if_fully_oxidized": oxygen_for_residual_glucose,
        "o2_max_fmol_cell_h": oxygen_fmol_cell_h,
        "o2_gap_fmol_cell_h": oxygen_gap,
        "o2_gap_fraction": oxygen_gap / oxygen_fmol_cell_h,
    }
