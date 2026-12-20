"""Independent fatty-acid uptake, storage and oxidation reference.

Exogenous fatty acid is transported across the cell membrane with the explicit
Mao et al. 2018 S1 Eq. S8 law, retained in an intracellular storage/lipid pool,
or oxidized through an explicit intracellular Michaelis-Menten capacity. The
oxidation product and oxygen demand use caller-supplied stoichiometry; no
HCT116 uptake, oxidation or lipid-storage rate is assumed.

Evidence context: Lin et al. 2024 (DOI 10.1016/j.aca.2024.342511) reports
HCT116 uptake and esterification of 100 uM BSA-[U-13C16]palmitate with minor
TCA labeling, while Itzenhauser et al. 2026, Giudetti et al. 2026 and Zaytseva
et al. 2015 provide relative lipid-droplet/FAO context without absolute
per-cell uptake/oxidation flux. Tests here use explicitly synthetic numeric
inputs; storage is the retained intracellular pool without resolving lipid
classes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from examples.metabolism.transport_step import membrane_step


@dataclass(frozen=True)
class FattyAcidStep:
    external_mM: float
    internal_amount_fmol: float
    net_uptake_fmol_per_min: float
    oxidation_fmol_per_min: float
    product_release_fmol_per_min: float
    oxygen_demand_fmol_per_min: float


@dataclass(frozen=True)
class OxidationStepValues:
    oxidation_rate: float
    oxygen_used_rate: float
    product_release_rate: float
    unassigned_rate: float
    remaining_internal_amount_fmol: float
    remaining_oxygen_amount_fmol: float
    product_amount_fmol: float


def allocate_oxidation(
    internal_amount_fmol: float,
    cell_volume_um3: float,
    *,
    max_rate: float,
    half_saturation: float,
    oxygen_amount_fmol: float,
    oxygen_per_substrate: float,
    product_per_substrate: float,
    dt: float,
) -> OxidationStepValues:
    """Pure oxygen- and pool-limited Michaelis-Menten oxidation allocation."""
    internal = _check_nonnegative("internal_amount_fmol", internal_amount_fmol)
    volume = _check_positive("cell_volume_um3", cell_volume_um3)
    maximum = _check_nonnegative("max_rate", max_rate)
    half = _check_positive("half_saturation", half_saturation)
    oxygen = _check_nonnegative("oxygen_amount_fmol", oxygen_amount_fmol)
    oxygen_per = _check_positive("oxygen_per_substrate", oxygen_per_substrate)
    product_per = _check_nonnegative("product_per_substrate", product_per_substrate)
    dt = _check_positive("dt", dt)
    concentration = internal / (volume * 1e-3)
    requested = maximum * concentration / (half + concentration) if concentration > 0 else 0.0
    rate = min(requested, internal / dt, oxygen / (oxygen_per * dt))
    oxidized = rate * dt
    oxygen_used = oxidized * oxygen_per
    return OxidationStepValues(
        oxidation_rate=rate,
        oxygen_used_rate=oxygen_used / dt,
        product_release_rate=oxidized * product_per / dt,
        unassigned_rate=max(0.0, requested - rate),
        remaining_internal_amount_fmol=max(0.0, internal - oxidized),
        remaining_oxygen_amount_fmol=max(0.0, oxygen - oxygen_used),
        product_amount_fmol=oxidized * product_per,
    )


@dataclass(frozen=True)
class OxygenCoupledFattyAcidStep:
    external_mM: float
    oxygen_mM: float
    product_mM: float
    internal_amount_fmol: float
    net_uptake_fmol_per_min: float
    oxidation_fmol_per_min: float
    oxygen_used_fmol_per_min: float
    product_release_fmol_per_min: float


def _check_nonnegative(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return float(value)


def _check_positive(name: str, value: float) -> float:
    value = _check_nonnegative(name, value)
    if value == 0:
        raise ValueError(f"{name} must be positive")
    return value


def fatty_acid_step(
    external_mM: float,
    internal_amount_fmol: float,
    *,
    cell_volume_um3: float,
    medium_volume_um3: float,
    kin: float,
    kout: float,
    oxidation_max: float,
    oxidation_km: float,
    product_yield: float,
    oxygen_per_fatty_acid: float,
    dt: float,
) -> FattyAcidStep:
    """One explicit well-mixed membrane exchange + storage + oxidation step."""
    cell_volume_um3 = _check_positive("cell_volume_um3", cell_volume_um3)
    medium_volume_um3 = _check_positive("medium_volume_um3", medium_volume_um3)
    oxidation_max = _check_nonnegative("oxidation_max", oxidation_max)
    oxidation_km = _check_positive("oxidation_km", oxidation_km)
    product_yield = _check_nonnegative("product_yield", product_yield)
    oxygen_per = _check_nonnegative("oxygen_per_fatty_acid", oxygen_per_fatty_acid)
    per_fmol = 1000.0 / medium_volume_um3
    external_after, xs, fluxes, consumptions = membrane_step(
        external_mM, [internal_amount_fmol], [cell_volume_um3],
        kin=kin, kout=kout, uptake_max=[oxidation_max], half_saturation=oxidation_km,
        dt=dt, concentration_per_fmol=per_fmol)
    oxidation = consumptions[0]
    return FattyAcidStep(
        external_mM=external_after,
        internal_amount_fmol=xs[0] * cell_volume_um3 * 1e-3,
        net_uptake_fmol_per_min=fluxes[0],
        oxidation_fmol_per_min=oxidation,
        product_release_fmol_per_min=oxidation * product_yield,
        oxygen_demand_fmol_per_min=oxidation * oxygen_per,
    )


def oxygen_coupled_fatty_acid_step(
    external_mM: float,
    oxygen_mM: float,
    internal_amount_fmol: float,
    product_mM: float,
    *,
    cell_volume_um3: float,
    medium_volume_um3: float,
    kin: float,
    kout: float,
    oxidation_max: float,
    oxidation_km: float,
    product_yield: float,
    oxygen_per_fatty_acid: float,
    dt: float,
) -> OxygenCoupledFattyAcidStep:
    """Explicit storage step plus oxygen-limited intracellular oxidation.

    First exchanges fatty acid across the membrane without intracellular
    consumption, then allocates the requested Michaelis-Menten oxidation to the
    available intracellular pool and extracellular oxygen. Oxygen, fatty acid
    and product budgets close explicitly; caller supplies all stoichiometry and
    kinetics. The operator split is an explicit numerical reference, not a
    fitted biological rate.
    """
    cell_volume_um3 = _check_positive("cell_volume_um3", cell_volume_um3)
    medium_volume_um3 = _check_positive("medium_volume_um3", medium_volume_um3)
    external_mM = _check_nonnegative("external_mM", external_mM)
    oxygen_mM = _check_nonnegative("oxygen_mM", oxygen_mM)
    internal_amount_fmol = _check_nonnegative("internal_amount_fmol", internal_amount_fmol)
    product_mM = _check_nonnegative("product_mM", product_mM)
    oxidation_max = _check_nonnegative("oxidation_max", oxidation_max)
    oxidation_km = _check_positive("oxidation_km", oxidation_km)
    product_yield = _check_nonnegative("product_yield", product_yield)
    oxygen_per = _check_positive("oxygen_per_fatty_acid", oxygen_per_fatty_acid)
    dt = _check_positive("dt", dt)
    per_fmol = 1000.0 / medium_volume_um3
    external_after, xs, fluxes, _ = membrane_step(
        external_mM, [internal_amount_fmol], [cell_volume_um3],
        kin=kin, kout=kout, uptake_max=[0.0], half_saturation=oxidation_km,
        dt=dt, concentration_per_fmol=per_fmol)
    after_exchange = xs[0] * cell_volume_um3 * 1e-3
    oxygen_amount = oxygen_mM * medium_volume_um3 / 1000.0
    values = allocate_oxidation(
        after_exchange, cell_volume_um3, max_rate=oxidation_max, half_saturation=oxidation_km,
        oxygen_amount_fmol=oxygen_amount, oxygen_per_substrate=oxygen_per,
        product_per_substrate=product_yield, dt=dt)
    oxygen_after = values.remaining_oxygen_amount_fmol * 1000.0 / medium_volume_um3
    product_after = product_mM + values.product_release_rate * dt * per_fmol
    return OxygenCoupledFattyAcidStep(
        external_mM=external_after,
        oxygen_mM=oxygen_after,
        product_mM=product_after,
        internal_amount_fmol=values.remaining_internal_amount_fmol,
        net_uptake_fmol_per_min=fluxes[0],
        oxidation_fmol_per_min=values.oxidation_rate,
        oxygen_used_fmol_per_min=values.oxygen_used_rate,
        product_release_fmol_per_min=values.product_release_rate,
    )
