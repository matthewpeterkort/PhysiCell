"""Reusable delayed core formation/clearance numerical helper."""

from __future__ import annotations

import math

from examples.tumor_biology.melanoma_adaptation import (
    PARTIAL_NORMOXIA,
    switched_radii,
)
from examples.tumor_biology.melanoma_benchmark import (
    MODEL_CONSTANTS,
    hypoxic_radius,
    inhibited_radius,
    necrotic_radius,
    simulate_spatial,
)


def _params_function(training, held_out, alpha_ratio, tau, switch_day):
    gn, ln, rcn, rdn = training
    gh, lh, _rch, rdh = held_out

    def params(absolute_day):
        offset = absolute_day - switch_day
        memory = math.exp(-offset / tau) if offset < 50 * tau else 0.0
        growth = gn + memory * (gh - gn)
        loss = ln + memory * (lh - ln)
        waste = rdn + memory * (rdh - rdn)
        alpha = 1.0 + memory * (alpha_ratio - 1.0)
        critical = rcn / math.sqrt(alpha)
        return growth, loss, critical, waste

    return params


def _record(outer, necrotic, critical, waste, partial_pressure):
    return {
        "outer": outer,
        "necrotic": necrotic,
        "inhibited": inhibited_radius(outer, necrotic, critical, waste),
        "hypoxic": hypoxic_radius(outer, necrotic, critical, partial_pressure),
    }


def simulate_core(parameters, outer0, partial_pressure, days, tau_core,
                  switch_day=None, adaptation=None, tau_clear=None):
    if tau_core <= 0.0 or tau_core >= 1e6:
        if switch_day is None:
            growth, loss, critical, waste = parameters
            predictions = simulate_spatial(growth, loss, critical, waste, outer0,
                                           partial_pressure, [d - MODEL_CONSTANTS["day_origin"] for d in days])
            return {day - MODEL_CONSTANTS["day_origin"] + MODEL_CONSTANTS["day_origin"]: pred
                    for day, pred in zip(sorted(days), [predictions[d - MODEL_CONSTANTS["day_origin"]] for d in sorted(days)])}
        return switched_radii(*parameters, adaptation["alpha_ratio"], adaptation["tau"], outer0,
                              switch_day, sorted(days))

    step = MODEL_CONSTANTS["simulation_step_days"]
    if switch_day is None:
        start_day = MODEL_CONSTANTS["day_origin"]
        pressure = partial_pressure

        def param_at(day):
            return parameters
    else:
        start_day = switch_day
        param_at = _params_function(parameters[0], parameters[1], adaptation["alpha_ratio"],
                                    adaptation["tau"], switch_day)
        pressure = PARTIAL_NORMOXIA

    outer = outer0
    critical0 = param_at(start_day)[2]
    necrotic = necrotic_radius(outer0, critical0)
    max_offset = max(days) - start_day
    steps = int(round(max_offset / step))
    target_steps = {int(round((day - start_day) / step)): day for day in days}

    def derivatives(day, ro, rn):
        growth, loss, critical, waste = param_at(day)
        inhibited = inhibited_radius(ro, rn, critical, waste)
        removed = max(rn, inhibited) ** 3
        dro = (growth / 3.0 * (ro ** 3 - removed) - loss * rn ** 3) / (ro * ro) if ro > 0 else 0.0
        target = necrotic_radius(ro, critical)
        clearance = tau_core if tau_clear is None else tau_clear
        rate = tau_core if target > rn else clearance
        drn = (target - rn) / rate
        return dro, drn

    result = {}
    if start_day in target_steps.values() or 0 in target_steps:
        day = start_day
        growth, loss, critical, waste = param_at(day)
        result[day] = _record(outer, necrotic, critical, waste, pressure)
    for index in range(1, steps + 1):
        day = start_day + (index - 1) * step
        k1 = derivatives(day, outer, necrotic)
        k2 = derivatives(day + 0.5 * step, outer + 0.5 * step * k1[0], necrotic + 0.5 * step * k1[1])
        k3 = derivatives(day + 0.5 * step, outer + 0.5 * step * k2[0], necrotic + 0.5 * step * k2[1])
        k4 = derivatives(day + step, outer + step * k3[0], necrotic + step * k3[1])
        outer = max(1e-9, outer + step * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]) / 6.0)
        necrotic = max(0.0, necrotic + step * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]) / 6.0)
        if index in target_steps:
            output_day = target_steps[index]
            growth, loss, critical, waste = param_at(output_day)
            result[output_day] = _record(outer, necrotic, critical, waste, pressure)
    return result
