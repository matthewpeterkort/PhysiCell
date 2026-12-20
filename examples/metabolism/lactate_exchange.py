"""Independent reversible lactate exchange/oxidation reference.

Lactate transport uses the explicit Mao et al. 2018 S1 Eq. S8 membrane law
with caller-supplied permeability and uptake/oxidation inputs. No HCT116
kinetic or oxidation rate is assumed here; the native engine represents this
configuration with `Metabolism.membrane` plus an optional conversion.

Evidence context: Barnes et al. 2020 (DOI 10.1038/s41416-020-0777-y) observed
persistent net lactate release at acidic pH while 13C3-lactate entered pyruvate
and citrate; Montal et al. 2019 and Don et al. 2018 provide relative HCT116
utilization and MCT context. Absolute HCT116 lactate-import/oxidation kinetics
remain unmeasured, so tests use clearly synthetic numeric inputs.
"""

from __future__ import annotations

from dataclasses import dataclass

from examples.metabolism.transport_step import (
    _finite_nonnegative,
    _finite_positive,
    membrane_step,
)


@dataclass(frozen=True)
class LactateExchangeStep:
    external_mM: float
    internal_amount_fmol: float
    net_uptake_fmol_per_min: float
    consumption_fmol_per_min: float
    oxidized_release_fmol_per_min: float


def lactate_step(
    external_mM: float,
    internal_amount_fmol: float,
    *,
    cell_volume_um3: float,
    medium_volume_um3: float,
    kin: float,
    kout: float,
    uptake_max: float,
    half_saturation: float,
    oxidation_yield: float,
    dt: float,
    glycolytic_release_fmol_per_min: float = 0.0,
) -> LactateExchangeStep:
    """One explicit well-mixed step with optional oxidation product release."""
    cell_volume_um3 = _finite_positive("cell_volume_um3", cell_volume_um3)
    medium_volume_um3 = _finite_positive("medium_volume_um3", medium_volume_um3)
    oxidation_yield = _finite_nonnegative("oxidation_yield", oxidation_yield)
    release = _finite_nonnegative("glycolytic_release_fmol_per_min", glycolytic_release_fmol_per_min)
    per_fmol = 1000.0 / medium_volume_um3
    external_after, xs, fluxes, consumptions = membrane_step(
        external_mM, [internal_amount_fmol], [cell_volume_um3],
        kin=kin, kout=kout, uptake_max=[uptake_max], half_saturation=half_saturation,
        dt=dt, concentration_per_fmol=per_fmol)
    # Glycolytic release is added to the extracellular field after exchange,
    # matching the engine's release-column ordering.
    external_after += release * dt * per_fmol
    consumed = consumptions[0]
    return LactateExchangeStep(
        external_mM=external_after,
        internal_amount_fmol=xs[0] * cell_volume_um3 * 1e-3,
        net_uptake_fmol_per_min=fluxes[0],
        consumption_fmol_per_min=consumed,
        oxidized_release_fmol_per_min=consumed * oxidation_yield,
    )
