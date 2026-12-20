"""Well-mixed assay volume, sampling, refresh and evaporation bookkeeping."""

from __future__ import annotations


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
                "concentration_mM": concentration}]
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
