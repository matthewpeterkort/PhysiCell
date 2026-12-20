"""Reusable endpoint-consistent critical-radius and delayed-core switch equations.

These are numerical model helpers driven by caller-supplied endpoint tuples and
synthetic day lists; no empirical measurements or fitted splits are embedded.
"""

from __future__ import annotations

import math

from examples.tumor_biology.melanoma_adaptation import PARTIAL_HYPOXIA, PARTIAL_NORMOXIA
from examples.tumor_biology.melanoma_benchmark import (
    MODEL_CONSTANTS,
    READOUTS,
    hypoxic_radius,
    inhibited_radius,
    necrotic_radius,
)


def memory_at(offset: float, tau: float, rising: bool) -> float:
    if rising:
        return 1.0 - math.exp(-offset / tau) if offset < 50.0 * tau else 1.0
    return math.exp(-offset / tau) if offset < 50.0 * tau else 0.0


def critical_radius(rc_normoxia: float, rc_hypoxia: float, alpha_ratio: float,
                    memory: float, mapping: str) -> float:
    if mapping == "legacy":
        return rc_normoxia / math.sqrt(1.0 + memory * (alpha_ratio - 1.0))
    if mapping == "repaired":
        return rc_normoxia + memory * (rc_hypoxia - rc_normoxia)
    raise ValueError(f"Unknown mapping: {mapping}")


def switched_core(normoxia: tuple, hypoxia: tuple, alpha_ratio: float, tau: float,
                  outer0: float, switch_day: int, output_days: list[int], *,
                  mapping: str, rising: bool, tau_core: float = 0.0) -> dict:
    step = MODEL_CONSTANTS["simulation_step_days"]
    days = sorted(output_days)
    max_day = max(days)
    steps = int(round((max_day - switch_day) / step))
    target_steps = {int(round((day - switch_day) / step)): day for day in days}
    outer = outer0

    def params(offset: float):
        memory = memory_at(offset, tau, rising)
        growth = normoxia[0] + memory * (hypoxia[0] - normoxia[0])
        loss = normoxia[1] + memory * (hypoxia[1] - normoxia[1])
        waste = normoxia[3] + memory * (hypoxia[3] - normoxia[3])
        critical = critical_radius(normoxia[2], hypoxia[2], alpha_ratio, memory, mapping)
        return growth, loss, critical, waste

    pressure = PARTIAL_HYPOXIA if rising else PARTIAL_NORMOXIA
    start_critical = params(0.0)[2]
    necrotic = necrotic_radius(outer0, start_critical) if tau_core > 0.0 else None

    def rates(day: float, ro: float, rn: float):
        growth, loss, critical, waste = params(day - switch_day)
        if tau_core > 0.0:
            inhibited = inhibited_radius(ro, rn, critical, waste)
            removed = max(rn, inhibited) ** 3
            dro = (growth / 3.0 * (ro ** 3 - removed) - loss * rn ** 3) / (ro * ro) if ro > 0 else 0.0
            target = necrotic_radius(ro, critical)
            return dro, (target - rn) / tau_core
        inhibited = inhibited_radius(ro, necrotic_radius(ro, critical), critical, waste)
        removed = max(necrotic_radius(ro, critical), inhibited) ** 3
        dro = (growth / 3.0 * (ro ** 3 - removed) - loss * necrotic_radius(ro, critical) ** 3) / (ro * ro) if ro > 0 else 0.0
        return dro, 0.0

    result = {}

    def record(day: int):
        growth, loss, critical, waste = params(day - switch_day)
        current_necrotic = necrotic if tau_core > 0.0 else necrotic_radius(outer, critical)
        values = (
            outer,
            current_necrotic,
            inhibited_radius(outer, current_necrotic, critical, waste),
            hypoxic_radius(outer, current_necrotic, critical, pressure),
        )
        result[day] = dict(zip(READOUTS, values))

    for index in range(1, steps + 1):
        day = switch_day + (index - 1) * step
        if tau_core > 0.0:
            k1 = rates(day, outer, necrotic)
            k2 = rates(day + 0.5 * step, outer + 0.5 * step * k1[0], necrotic + 0.5 * step * k1[1])
            k3 = rates(day + 0.5 * step, outer + 0.5 * step * k2[0], necrotic + 0.5 * step * k2[1])
            k4 = rates(day + step, outer + step * k3[0], necrotic + step * k3[1])
            outer = max(1e-9, outer + step * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]) / 6.0)
            necrotic = max(0.0, necrotic + step * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]) / 6.0)
        else:
            k1 = rates(day, outer, 0.0)[0]
            k2 = rates(day + 0.5 * step, outer + 0.5 * step * k1, 0.0)[0]
            k3 = rates(day + 0.5 * step, outer + 0.5 * step * k2, 0.0)[0]
            k4 = rates(day + step, outer + step * k3, 0.0)[0]
            outer = max(1e-9, outer + step * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0)
        if index in target_steps:
            record(target_steps[index])
    return result


def simulate_spatial_with_core(parameters: tuple, outer0: float, pressure: float,
                               days: list[int], tau_core: float) -> dict:
    step = MODEL_CONSTANTS["simulation_step_days"]
    target_days = sorted({day for day in days})
    max_day = max(target_days)
    steps = int(round(max_day / step))
    target_steps = {int(round(day / step)): day for day in target_days}
    outer = outer0
    growth, loss, critical, waste = parameters
    necrotic = necrotic_radius(outer, critical)
    result = {}

    def record(day: int):
        values = (outer, necrotic, inhibited_radius(outer, necrotic, critical, waste),
                  hypoxic_radius(outer, necrotic, critical, pressure))
        result[day] = dict(zip(READOUTS, values))

    if 0 in target_days:
        record(0)
    for index in range(1, steps + 1):
        def rates(ro: float, rn: float):
            inhibited = inhibited_radius(ro, rn, critical, waste)
            removed = max(rn, inhibited) ** 3
            dro = (growth / 3.0 * (ro ** 3 - removed) - loss * rn ** 3) / (ro * ro) if ro > 0 else 0.0
            target = necrotic_radius(ro, critical)
            return dro, (target - rn) / tau_core

        k1 = rates(outer, necrotic)
        k2 = rates(outer + 0.5 * step * k1[0], necrotic + 0.5 * step * k1[1])
        k3 = rates(outer + 0.5 * step * k2[0], necrotic + 0.5 * step * k2[1])
        k4 = rates(outer + step * k3[0], necrotic + step * k3[1])
        outer = max(1e-9, outer + step * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]) / 6.0)
        necrotic = max(0.0, necrotic + step * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]) / 6.0)
        if index in target_steps:
            record(target_steps[index])
    return result


def daily_residuals(rows: list[dict], predictions: dict) -> dict:
    result = {}
    for readout in READOUTS:
        by_day = {}
        for day in sorted({row["day"] for row in rows}):
            errors = [predictions[day][readout] - row[readout]
                      for row in rows if row["day"] == day and row[readout] is not None]
            if not errors:
                continue
            by_day[str(day)] = {
                "n": len(errors),
                "bias_um": sum(errors) / len(errors),
                "rmse_um": math.sqrt(sum(error * error for error in errors) / len(errors)),
            }
        result[readout] = by_day
    return result
