"""Shared explicit membrane-transport numerical step for metabolite references."""

from __future__ import annotations

import math


def _finite_nonnegative(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return float(value)


def _finite_positive(name: str, value: float) -> float:
    value = _finite_nonnegative(name, value)
    if value == 0:
        raise ValueError(f"{name} must be positive")
    return value


def membrane_step(
    external: float,
    amounts: list[float],
    volumes: list[float],
    *,
    kin: float,
    kout: float,
    uptake_max: list[float],
    half_saturation: float,
    dt: float,
    concentration_per_fmol: float,
) -> tuple[float, list[float], list[float], list[float]]:
    """Coupled backward-Euler membrane exchange + intracellular consumption.

    Returns one-cell external concentration after exchange, intracellular
    amounts, signed net inward fluxes and intracellular consumption rates
    (all fmol/cell/min for rates). `amounts` are fmol and `volumes` um^3.
    """
    kin = _finite_positive("kin", kin)
    kout = _finite_positive("kout", kout)
    half = _finite_positive("half_saturation", half_saturation)
    dt = _finite_positive("dt", dt)
    per = _finite_positive("concentration_per_fmol", concentration_per_fmol)
    if not amounts or len(amounts) != len(volumes) or len(amounts) != len(uptake_max):
        raise ValueError("amounts, volumes and uptake_max must have the same nonempty length")
    external = _finite_nonnegative("external", external)
    for i, (amount, volume, maximum) in enumerate(zip(amounts, volumes, uptake_max)):
        _finite_nonnegative(f"amounts[{i}]", amount)
        _finite_positive(f"volumes[{i}]", volume)
        _finite_nonnegative(f"uptake_max[{i}]", maximum)
        if volume <= 0:
            raise ValueError("cell volume must be positive")

    def evaluate(guess: float):
        xs, fluxes, consumptions = [], [], []
        for amount, volume, maximum in zip(amounts, volumes, uptake_max):
            cap = volume * 1e-3
            surface = volume ** (2.0 / 3.0)
            g_in = kin * surface * 1e-3
            g_out = kout * surface * 1e-3
            r = amount + dt * g_in * guess
            if r > 0:
                aq = cap + dt * g_out
                bq = aq * half + dt * maximum - r
                disc = bq * bq + 4.0 * aq * r * half
                root = math.sqrt(disc)
                x = (root - bq) / (2.0 * aq) if bq < 0 else 2.0 * r * half / (bq + root)
                consumed = maximum * x / (half + x)
            else:
                x = 0.0
                consumed = 0.0
            xs.append(x)
            fluxes.append(g_in * guess - g_out * x)
            consumptions.append(consumed)
        return xs, fluxes, consumptions

    internal_equiv = sum(amount * per for amount in amounts)
    high = external + internal_equiv
    low = 0.0
    guess = external if high > 0 else 0.0
    if high > 0:
        for _ in range(32):
            xs, fluxes, consumptions = evaluate(guess)
            # The slope is needed for the safeguarded Newton update.
            total_flux = sum(fluxes)
            slope = 0.0
            for volume, maximum, x in zip(volumes, uptake_max, xs):
                surface = volume ** (2.0 / 3.0)
                g_in = kin * surface * 1e-3
                g_out = kout * surface * 1e-3
                cap = volume * 1e-3
                occupancy = half + x if x > 0 else half
                curvature = dt * maximum * half / (occupancy * occupancy)
                slope += g_in * (cap + curvature) / (cap + dt * g_out + curvature)
            residual = guess - external + per * dt * total_flux
            derivative = 1.0 + per * dt * slope
            if residual > 0:
                high = guess
            else:
                low = guess
            if residual == 0:
                break
            nxt = guess - residual / derivative if derivative > 0 else 0.5 * (low + high)
            if not (low < nxt < high):
                nxt = 0.5 * (low + high)
            if abs(nxt - guess) <= 1e-10 * (1.0 + high):
                guess = nxt
                break
            guess = nxt
    else:
        guess = 0.0
    xs, fluxes, consumptions = evaluate(guess)
    return guess, xs, fluxes, consumptions
