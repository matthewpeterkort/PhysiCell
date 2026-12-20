"""Reduced oxygen/waste-inhibited radial spheroid equations.

The radius relations follow the Greenspan-style reduced model adapted in
Murphy et al., PLoS Comput Biol 19(1): e1010833 (2023). Constants below are
explicit numerical test inputs, not biological defaults.
"""

from __future__ import annotations

READOUTS = ("outer", "inhibited", "necrotic", "hypoxic")
MODEL_CONSTANTS = {
    "normoxia_o2_percent": 21.0,
    "hypoxia_o2_percent": 2.0,
    "hypoxic_o2_threshold_percent": 1.32,
    "day_origin": 2,
    "simulation_step_days": 0.05,
}


def necrotic_radius(outer: float, critical: float) -> float:
    if outer <= 0 or critical <= 0 or outer <= critical:
        return 0.0
    rho = critical / outer
    target = rho * rho
    low, high = 0.0, 1.0
    for _ in range(24):
        middle = 0.5 * (low + high)
        value = 1.0 - 3.0 * middle * middle + 2.0 * middle ** 3
        if value > target:
            low = middle
        else:
            high = middle
    return outer * 0.5 * (low + high)


def inhibited_radius(outer: float, necrotic: float, critical: float, scale: float) -> float:
    if outer <= 0 or scale <= 0:
        return 0.0
    if necrotic >= outer:
        return 0.0
    if necrotic > 0:
        available = outer * outer - necrotic * necrotic - 2.0 * necrotic ** 3 * (1.0 / necrotic - 1.0 / outer)
    else:
        available = outer * outer
    target = scale * scale
    if target > available * (1.0 + 1e-12):
        return 0.0
    low, high = necrotic, outer
    for _ in range(24):
        middle = 0.5 * (low + high)
        if middle > 0:
            value = outer * outer - middle * middle - 2.0 * necrotic ** 3 * (1.0 / middle - 1.0 / outer)
        else:
            value = available
        if value > target:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def hypoxic_radius(outer: float, necrotic: float, critical: float, partial_pressure: float) -> float:
    threshold = MODEL_CONSTANTS["hypoxic_o2_threshold_percent"]
    if outer <= 0 or critical <= 0 or partial_pressure <= threshold:
        return 0.0
    if necrotic > 0:
        inner = necrotic
        inner_value = 0.0
    else:
        inner = 0.0
        inner_value = partial_pressure * (1.0 - (outer / critical) ** 2)
    if inner_value >= threshold:
        return 0.0
    low, high = inner, outer
    for _ in range(24):
        middle = 0.5 * (low + high)
        if middle <= 0:
            value = inner_value
        else:
            value = partial_pressure * (
                1.0 - (outer * outer - middle * middle) / (critical * critical)
                + 2.0 * necrotic ** 3 * (1.0 / middle - 1.0 / outer) / (critical * critical)
            )
        if value < threshold:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def radii_at(outer: float, partial_pressure: float, critical: float, waste_scale: float):
    necrotic = necrotic_radius(outer, critical)
    inhibited = inhibited_radius(outer, necrotic, critical, waste_scale)
    hypoxic = hypoxic_radius(outer, necrotic, critical, partial_pressure)
    return outer, necrotic, inhibited, hypoxic


def derivative(outer: float, growth: float, loss: float, critical: float, waste_scale: float) -> float:
    if outer <= 0:
        return 0.0
    necrotic = necrotic_radius(outer, critical)
    inhibited = inhibited_radius(outer, necrotic, critical, waste_scale)
    removed = max(necrotic, inhibited) ** 3
    return (growth / 3.0 * (outer ** 3 - removed) - loss * necrotic ** 3) / (outer * outer)


def simulate_spatial(growth: float, loss: float, critical: float, waste_scale: float,
                     initial_outer: float, partial_pressure: float, days: list[int]) -> dict:
    target_days = sorted(set(days))
    step = MODEL_CONSTANTS["simulation_step_days"]
    max_day = max(target_days)
    steps = int(round(max_day / step))
    target_steps = {int(round(day / step)): day for day in target_days}
    outer = initial_outer
    result = {}

    def record(day: int) -> None:
        ro, rn, ri, rp = radii_at(outer, partial_pressure, critical, waste_scale)
        result[day] = {"outer": ro, "necrotic": rn, "inhibited": ri, "hypoxic": rp}

    if 0 in target_days:
        record(0)
    for index in range(1, steps + 1):
        k1 = derivative(outer, growth, loss, critical, waste_scale)
        k2 = derivative(outer + 0.5 * step * k1, growth, loss, critical, waste_scale)
        k3 = derivative(outer + 0.5 * step * k2, growth, loss, critical, waste_scale)
        k4 = derivative(outer + step * k3, growth, loss, critical, waste_scale)
        outer = max(1e-9, outer + step * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0)
        if index in target_steps:
            record(target_steps[index])
    return result
