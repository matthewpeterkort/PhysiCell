"""Reduced-switch helper with a separate alpha recovery timescale."""

from __future__ import annotations

import math

from examples.tumor_biology.melanoma_adaptation import PARTIAL_NORMOXIA
from examples.tumor_biology.melanoma_benchmark import MODEL_CONSTANTS, derivative, radii_at


def switched_radii_alpha(training: tuple, held_out: tuple, alpha_ratio: float,
                         tau: float, tau_alpha: float, outer0: float, switch_day: int,
                         output_days: list[int]) -> dict:
    step = MODEL_CONSTANTS["simulation_step_days"]
    max_day = max(output_days)
    steps = int(round((max_day - switch_day) / step))
    target_steps = {int(round((day - switch_day) / step)): day for day in output_days}
    growth_n, loss_n, rc_n, rd_n = training
    growth_h, loss_h, _rc_h, rd_h = held_out
    outer = outer0
    result = {}

    def params(offset):
        memory = math.exp(-offset / tau) if offset < 50 * tau else 0.0
        alpha_memory = math.exp(-offset / tau_alpha) if offset < 50 * tau_alpha else 0.0
        growth = growth_n + memory * (growth_h - growth_n)
        loss = loss_n + memory * (loss_h - loss_n)
        waste = rd_n + memory * (rd_h - rd_n)
        alpha = 1.0 + alpha_memory * (alpha_ratio - 1.0)
        critical = rc_n / math.sqrt(alpha)
        return growth, loss, critical, waste

    def derivative_at(offset, radius):
        growth, loss, critical, waste = params(offset)
        return derivative(radius, growth, loss, critical, waste)

    def record(day):
        growth, loss, critical, waste = params(day - switch_day)
        ro, rn, ri, rp = radii_at(outer, PARTIAL_NORMOXIA, critical, waste)
        result[day] = {"outer": ro, "necrotic": rn, "inhibited": ri, "hypoxic": rp}

    if switch_day in output_days:
        record(switch_day)
    for index in range(1, steps + 1):
        offset = (index - 1) * step
        k1 = derivative_at(offset, outer)
        k2 = derivative_at(offset + 0.5 * step, outer + 0.5 * step * k1)
        k3 = derivative_at(offset + 0.5 * step, outer + 0.5 * step * k2)
        k4 = derivative_at(offset + step, outer + step * k3)
        outer = max(1e-9, outer + step * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0)
        if index in target_steps:
            record(target_steps[index])
    return result
