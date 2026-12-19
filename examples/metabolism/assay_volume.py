"""Well-mixed assay volume, sampling, refresh, evaporation, and storage bounds."""

from __future__ import annotations

import math


def concentration_to_amount(concentration_mM: float, volume_uL: float) -> float:
    return concentration_mM * volume_uL


def amount_to_concentration(amount_nmol: float, volume_uL: float) -> float:
    if volume_uL <= 0:
        raise ValueError("volume must be positive")
    return amount_nmol / volume_uL


def remove_sample(amount_nmol: float, volume_uL: float,
                  sample_uL: float) -> tuple[float, float]:
    if sample_uL < 0 or sample_uL > volume_uL:
        raise ValueError("sample volume must be within well volume")
    remaining_fraction = 1.0 - sample_uL / volume_uL
    return amount_nmol * remaining_fraction, volume_uL - sample_uL


def replace_sample(amount_nmol: float, volume_uL: float, sample_uL: float,
                   fresh_concentration_mM: float) -> tuple[float, float]:
    remaining, _ = remove_sample(amount_nmol, volume_uL, sample_uL)
    added = concentration_to_amount(fresh_concentration_mM, sample_uL)
    return remaining + added, volume_uL


def serial_sample_series(concentration_mM: float, volume_uL: float,
                         sample_uL: float, samples: int,
                         fresh_concentration_mM: float | None = None) -> list[dict]:
    amount = concentration_to_amount(concentration_mM, volume_uL)
    concentration = concentration_mM
    volume = volume_uL
    history = [{"sample": 0, "amount_nmol": amount, "volume_uL": volume,
                "concentration_mM": concentration},]
    for index in range(1, samples + 1):
        if fresh_concentration_mM is None:
            amount, volume = remove_sample(amount, volume, sample_uL)
        else:
            amount, volume = replace_sample(amount, volume, sample_uL,
                                            fresh_concentration_mM)
        concentration = amount_to_concentration(amount, volume)
        history.append({"sample": index, "amount_nmol": amount, "volume_uL": volume,
                        "concentration_mM": concentration})
    return history


def partial_refresh(amount_nmol: float, volume_uL: float, removed_fraction: float,
                    fresh_concentration_mM: float = 0.0) -> tuple[float, float]:
    if removed_fraction < 0 or removed_fraction > 1:
        raise ValueError("removed fraction must be between 0 and 1")
    removed_volume = volume_uL * removed_fraction
    remaining = amount_nmol * (1.0 - removed_fraction)
    added = concentration_to_amount(fresh_concentration_mM, removed_volume)
    return remaining + added, volume_uL


def evaporation_concentration(amount_nmol: float, initial_volume_uL: float,
                              remaining_volume_uL: float) -> float:
    if remaining_volume_uL <= 0 or remaining_volume_uL > initial_volume_uL:
        raise ValueError("remaining volume must be within initial volume")
    return amount_to_concentration(amount_nmol, remaining_volume_uL)


def mao_serial_sampling_bounds(initial_concentration_mM: float = 0.10,
                                volume_uL: float = 200.0,
                                sample_uL: float = 5.0,
                                samples: int = 3) -> dict:
    no_replacement = serial_sample_series(
        initial_concentration_mM, volume_uL, sample_uL, samples)
    zero_fresh = serial_sample_series(
        initial_concentration_mM, volume_uL, sample_uL, samples,
        fresh_concentration_mM=0.0)
    initial_fresh = serial_sample_series(
        initial_concentration_mM, volume_uL, sample_uL, samples,
        fresh_concentration_mM=initial_concentration_mM)
    return {
        "initial_mM": initial_concentration_mM,
        "volume_uL": volume_uL,
        "sample_uL": sample_uL,
        "samples": samples,
        "remove_only_final_concentration_mM": no_replacement[-1]["concentration_mM"],
        "replace_zero_final_concentration_mM": zero_fresh[-1]["concentration_mM"],
        "replace_initial_final_concentration_mM": initial_fresh[-1]["concentration_mM"],
        "max_zero_fresh_fractional_change": (
            zero_fresh[-1]["concentration_mM"] / initial_concentration_mM - 1.0),
        "note": "Serial 5 uL sampling alone cannot explain the Mao low-supply residual; mixing, sampling depth, plate geometry, or an active transport pool remains missing.",
    }


def blondeel_volume_bound(glucose_day4_mM: float = 16.775,
                          lactate_day4_mM: float = 4.525,
                          glucose_day11_mM: float = 13.85,
                          lactate_day11_mM: float = 20.125,
                          initial_volume_uL: float = 200.0) -> dict:
    ratio = (lactate_day4_mM + 2.0 * glucose_day4_mM) / (
        lactate_day11_mM + 2.0 * glucose_day11_mM)
    water_loss = 1.0 - ratio
    mean_daily_fraction = water_loss / 7.0
    proportional_daily_fraction = 1.0 - ratio ** (1.0 / 7.0)
    fixed_volume_excess = (
        lactate_day11_mM - lactate_day4_mM
        - 2.0 * (glucose_day4_mM - glucose_day11_mM)
    ) * initial_volume_uL
    return {
        "required_volume_ratio_day11_over_day4": ratio,
        "required_water_loss_fraction_days4_11": water_loss,
        "required_mean_daily_volume_loss_fraction": mean_daily_fraction,
        "required_mean_daily_volume_loss_uL_from_200": initial_volume_uL * mean_daily_fraction,
        "required_proportional_daily_loss_fraction": proportional_daily_fraction,
        "required_first_day_proportional_volume_loss_uL_from_200": initial_volume_uL * proportional_daily_fraction,
        "required_volume_loss_uL_from_200": initial_volume_uL * water_loss,
        "fixed_volume_excess_lactate_nmol": fixed_volume_excess,
        "excess_lactate_nmol_at_required_loss": 0.0,
        "note": "Fixed-volume excess is 1950 nmol lactate; the alternative water-loss scenario closes it exactly only with 20.39% total loss over 7 days. Mean daily loss is 2.91%/day (5.82 uL/day if linearly applied to the initial volume); constant proportional loss is 3.20%/day (6.41 uL on day 1, declining thereafter). Neither is a measured well volume; a cell-free evaporation control below total 20.4% is required to attribute residual to storage/other substrates/death.",
    }


def blondeel_excess_for_water_loss(water_loss_fraction: float,
                                   glucose_day4_mM: float = 16.775,
                                   lactate_day4_mM: float = 4.525,
                                   glucose_day11_mM: float = 13.85,
                                   lactate_day11_mM: float = 20.125,
                                   initial_volume_uL: float = 200.0) -> dict:
    if water_loss_fraction < 0.0 or water_loss_fraction >= 1.0:
        raise ValueError("water loss fraction must be in [0, 1)")
    final_volume = initial_volume_uL * (1.0 - water_loss_fraction)
    glucose_loss = glucose_day4_mM * initial_volume_uL - glucose_day11_mM * final_volume
    lactate_gain = lactate_day11_mM * final_volume - lactate_day4_mM * initial_volume_uL
    excess = lactate_gain - 2.0 * glucose_loss
    return {
        "water_loss_fraction": water_loss_fraction,
        "final_volume_uL": final_volume,
        "glucose_loss_nmol": glucose_loss,
        "maximum_glucose_only_lactate_gain_nmol": 2.0 * glucose_loss,
        "lactate_gain_nmol": lactate_gain,
        "excess_lactate_nmol": excess,
    }


def blondeel_storage_bound(diameter_um: float = 500.0,
                          cell_volume_fraction: float = 0.6,
                          excess_lactate_nmol: float = 1950.0) -> dict:
    if diameter_um <= 0 or cell_volume_fraction <= 0 or cell_volume_fraction > 1:
        raise ValueError("diameter and cell volume fraction must be positive")
    volume_nL = (4.0 / 3.0) * math.pi * (diameter_um / 2.0) ** 3 * 1e-6
    volume_uL = volume_nL * 1e-3
    glucose_equivalents_nmol = excess_lactate_nmol / 2.0
    concentration_mM = glucose_equivalents_nmol / volume_uL
    cell_volume_uL = volume_uL * cell_volume_fraction
    cell_concentration_mM = glucose_equivalents_nmol / cell_volume_uL
    glucose_mass_ug = glucose_equivalents_nmol * 180.156e-3
    wet_mass_ug = volume_nL
    return {
        "assumed_diameter_um": diameter_um,
        "spheroid_volume_nL": volume_nL,
        "excess_lactate_nmol": excess_lactate_nmol,
        "glucose_equiv_nmol": glucose_equivalents_nmol,
        "required_storage_mM_per_spheroid_volume": concentration_mM,
        "required_storage_mM_per_cell_volume": cell_concentration_mM,
        "glucose_equiv_mass_ug": glucose_mass_ug,
        "spheroid_wet_mass_ug": wet_mass_ug,
        "mass_fraction_of_spheroid": glucose_mass_ug / wet_mass_ug,
        "note": "Assumes fixed well volume and that the entire late lactate excess comes from pre-stored glucose equivalents inside the spheroid. Blondeel spheroid size is not reported in the recorded evidence, so this is an explicit size-scenario bound, not a measured cell pool.",
    }
