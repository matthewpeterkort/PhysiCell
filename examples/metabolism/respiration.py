"""Carbon and oxygen accounting for explicit exchange inputs in fmol/cell/hour."""

GLUCOSE_CARBONS = 6.0
LACTATE_CARBONS = 3.0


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
