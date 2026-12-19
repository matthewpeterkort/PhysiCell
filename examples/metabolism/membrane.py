"""Test HCT116 glucose membrane exchange against the Mao et al. monolayer check.

Assay: 95,000 HCT116 cells in 0.2 mL, oxygen abundant, glucose measured at 1, 2
and 4 h. The 4 h reference values are approximate means read from Figure 2B of
Mao et al., PLoS Comput Biol 14(10): e1006469 (2018). The direct extracellular
curve uses the published monolayer maximum 5.4 fmol/cell/min and Km 0.092 mM.
The membrane model adds a representative intracellular volume (1.2 pL median
cell volume) and the reversible Mao S1 Eq. S8 membrane law
U = (K_in C_ex - K_out C_in) V^(2/3), with K_in and K_out in micron/min and
C in fmol/micron^3 (1 mM = 1e-3 fmol/micron^3). The older membrane_rate
wrapper converts a conductance in 1/min through K = rate * V^(1/3) for
symmetric exchange.
"""

from math import log

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, least_squares

WELL_VOLUME_UM3 = 0.2e12
CELL_COUNT = 95_000
MEDIUM_PER_CELL_UM3 = WELL_VOLUME_UM3 / CELL_COUNT
MEDIUM_FMOL_PER_MM = MEDIUM_PER_CELL_UM3 * 1e-3
CELL_VOLUME_UM3 = 1200.0
CELL_FMOL_PER_MM = CELL_VOLUME_UM3 * 1e-3
TIME_MINUTES = 240.0
KM_MM = 0.092
DIRECT_MAX = 5.4
MEASURED_4H_MM = {0.10: 0.07, 0.50: 0.22, 1.32: 0.80}
FIT_POINTS = (0.50, 1.32)
HELD_OUT_POINT = 0.10


def direct_remaining(initial: float, *,
                     maximum: float = DIRECT_MAX, half: float = KM_MM, time: float = TIME_MINUTES) -> float:
    demand = maximum * time / MEDIUM_FMOL_PER_MM

    def residual(concentration: float) -> float:
        return initial - concentration + half * log(initial / concentration) - demand

    return brentq(residual, 1e-12, initial)


def membrane_flux(outside: float, inside: float, kin: float, kout: float) -> float:
    surface = CELL_VOLUME_UM3 ** (2.0 / 3.0)
    return 1e-3 * surface * (kin * outside - kout * inside)


def membrane_remaining_s8(initial: float, maximum: float, half: float, kin: float, kout: float, *,
                          time: float = TIME_MINUTES) -> float:
    def rate(t, state):
        outside, inside = state
        flux = membrane_flux(outside, inside, kin, kout)
        consumption = maximum * inside / (half + inside) if inside > 0 else 0.0
        return [-flux / MEDIUM_FMOL_PER_MM, (flux - consumption) / CELL_FMOL_PER_MM]

    solution = solve_ivp(rate, [0.0, time], [initial, 0.0], method="BDF", rtol=1e-8, atol=1e-10)
    return float(solution.y[0, -1])


def membrane_remaining(initial: float, maximum: float, half: float, membrane_rate: float, *,
                       time: float = TIME_MINUTES) -> float:
    kin = membrane_rate * CELL_VOLUME_UM3 ** (1.0 / 3.0)
    return membrane_remaining_s8(initial, maximum, half, kin, kin, time=time)


def fit_membrane(half: float = KM_MM):
    def residuals(parameters):
        maximum, membrane_rate = parameters
        return [membrane_remaining(initial, maximum, half, membrane_rate) - MEASURED_4H_MM[initial]
                for initial in FIT_POINTS]

    result = least_squares(residuals, [DIRECT_MAX, 4.0], bounds=([1e-4, 1e-3], [1e4, 1e4]))
    return float(result.x[0]), float(result.x[1]), float(result.cost)


def fit_membrane_s8(half: float = KM_MM):
    def residuals(parameters):
        maximum, kin = parameters
        return [membrane_remaining_s8(initial, maximum, half, kin, kin) - MEASURED_4H_MM[initial]
                for initial in FIT_POINTS]

    result = least_squares(residuals, [DIRECT_MAX, 80.0], bounds=([1e-4, 1e-3], [1e4, 1e5]))
    maximum, kin = (float(value) for value in result.x)
    return maximum, kin, kin, float(result.cost)


def main() -> None:
    print("Direct extracellular curve:")
    for initial in (0.10, 0.50, 1.32):
        print(f"  {initial:.2f} mM -> {direct_remaining(initial):8.5f} mM (observed ~{MEASURED_4H_MM[initial]:.2f})")
    maximum, membrane_rate, cost = fit_membrane()
    print(f"Membrane fit on {FIT_POINTS}: max={maximum:.4f} fmol/cell/min, "
          f"membrane_rate={membrane_rate:.3f} 1/min, cost={cost:.2e}")
    s8_maximum, kin, kout, s8_cost = fit_membrane_s8()
    print(f"S8 symmetric fit: max={s8_maximum:.4f} fmol/cell/min, kin={kin:.3f} micron/min, "
          f"kout={kout:.3f} micron/min, cost={s8_cost:.2e}")
    for initial in (0.10, 0.50, 1.32):
        predicted = membrane_remaining(initial, maximum, KM_MM, membrane_rate)
        print(f"  {initial:.2f} mM -> {predicted:8.5f} mM (observed ~{MEASURED_4H_MM[initial]:.2f})")
    print(f"Held-out low-supply residual: {membrane_remaining(HELD_OUT_POINT, maximum, KM_MM, membrane_rate) - MEASURED_4H_MM[HELD_OUT_POINT]:+.4f} mM")
    # Also report sensitivity of the direct model to the rounded calibration readings.
    for delta in (-0.005, 0.005):
        calibrated = {initial: MEASURED_4H_MM[initial] + delta for initial in FIT_POINTS}
        def residuals(parameters):
            maximum_direct, half = parameters
            return [direct_remaining(initial, maximum=maximum_direct, half=half) - target
                    for initial, target in calibrated.items()]
        fit = least_squares(residuals, [DIRECT_MAX, KM_MM], bounds=([1e-4, 1e-4], [1e4, 100]))
        low = direct_remaining(HELD_OUT_POINT, maximum=fit.x[0], half=fit.x[1])
        print(f"  direct fit endpoint shift {delta:+.3f} mM -> low-supply prediction {low:.4f} mM")


if __name__ == "__main__":
    main()
