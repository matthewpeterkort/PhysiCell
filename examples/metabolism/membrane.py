"""Reference mass-transfer functions for reversible membrane exchange.

The flux uses surface scaling V^(2/3) with mass-transfer coefficients in
micron/min and concentrations in mM (1 mM = 1e-3 fmol/micron^3). All volumes,
capacities, rates and times are explicit caller inputs.
"""

from __future__ import annotations

from math import log

from scipy.integrate import solve_ivp
from scipy.optimize import brentq


def membrane_flux(outside: float, inside: float, kin: float, kout: float,
                  volume_um3: float) -> float:
    surface = volume_um3 ** (2.0 / 3.0)
    return 1e-3 * surface * (kin * outside - kout * inside)


def membrane_remaining_s8(initial: float, maximum: float, half: float, kin: float, kout: float, *,
                          volume_um3: float, medium_fmol_per_mM: float,
                          time: float) -> float:
    cell_fmol_per_mM = volume_um3 * 1e-3

    def rate(_t, state):
        outside, inside = state
        flux = membrane_flux(outside, inside, kin, kout, volume_um3)
        consumption = maximum * inside / (half + inside) if inside > 0 else 0.0
        return [-flux / medium_fmol_per_mM, (flux - consumption) / cell_fmol_per_mM]

    solution = solve_ivp(rate, [0.0, time], [initial, 0.0], method="BDF", rtol=1e-8, atol=1e-10)
    return float(solution.y[0, -1])


def direct_remaining(initial: float, *, maximum: float, half: float,
                     medium_fmol_per_mM: float, time: float) -> float:
    demand = maximum * time / medium_fmol_per_mM

    def residual(concentration: float) -> float:
        return initial - concentration + half * log(initial / concentration) - demand

    return brentq(residual, 1e-12, initial)
