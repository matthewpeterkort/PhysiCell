"""Reusable reduced-switch simulation and explicit numerical observation helpers.

Callers supply endpoint tuples and synthetic rows; no empirical measurements or
fitted parameters are embedded. Shared radius equations are in
``melanoma_benchmark.py``.
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from examples.tumor_biology.melanoma_benchmark import MODEL_CONSTANTS, READOUTS, derivative, radii_at

PARTIAL_NORMOXIA = MODEL_CONSTANTS["normoxia_o2_percent"]
PARTIAL_HYPOXIA = MODEL_CONSTANTS["hypoxia_o2_percent"]


def mask_non_surrounding_hypoxia(rows: list[dict]) -> tuple[list[dict], int]:
    masked = []
    excluded = 0
    for row in rows:
        item = dict(row)
        if (item["hypoxic"] is not None and item["necrotic"] is not None
                and item["hypoxic"] < item["necrotic"]):
            item["hypoxic"] = None
            excluded += 1
        masked.append(item)
    return masked, excluded


def switched_radii(training: tuple, held_out: tuple, alpha_ratio: float, tau: float,
                   outer0: float, switch_day: int, output_days: list[int]) -> dict:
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
        growth = growth_n + memory * (growth_h - growth_n)
        loss = loss_n + memory * (loss_h - loss_n)
        waste = rd_n + memory * (rd_h - rd_n)
        alpha = 1.0 + memory * (alpha_ratio - 1.0)
        critical = rc_n / math.sqrt(alpha)
        return growth, loss, critical, waste

    def derivative_at(offset, radius):
        growth, loss, critical, waste = params(offset)
        return derivative(radius, growth, loss, critical, waste)

    def record(day):
        offset = day - switch_day
        growth, loss, critical, waste = params(offset)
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


def readout_weights(rows: list[dict]) -> dict[str, float]:
    counts = {name: sum(row[name] is not None for row in rows) for name in READOUTS}
    return {name: 1.0 / (len(READOUTS) * counts[name]) for name in READOUTS if counts[name]}


def prediction_loss(rows: list[dict], predictions: dict) -> float:
    weights = readout_weights(rows)
    total = 0.0
    for row in rows:
        for readout in READOUTS:
            observed = row[readout]
            if observed is None:
                continue
            total += weights[readout] * (predictions[row["day"]][readout] - observed) ** 2
    return total


def prediction_metrics(rows: list[dict], predictions: dict, seed: int = 20260113,
                       draws: int = 2000) -> dict:
    result = {}
    for readout in READOUTS:
        errors = [(row["day"], predictions[row["day"]][readout] - row[readout])
                  for row in rows if row[readout] is not None]
        if not errors:
            continue
        array = np.array([value for _, value in errors])
        entry = {
            "n": len(errors),
            "bias_um": float(np.mean(array)),
            "mae_um": float(np.mean(np.abs(array))),
            "rmse_um": float(np.sqrt(np.mean(array ** 2))),
        }
        strata = defaultdict(list)
        for day, value in errors:
            strata[day].append(value)
        rng = np.random.default_rng(seed)
        samples = []
        for _ in range(draws):
            values = []
            for group in strata.values():
                group_array = np.asarray(group)
                values.extend(group_array[rng.integers(0, len(group_array), len(group_array))].tolist())
            samples.append(float(np.sqrt(np.mean(np.asarray(values) ** 2))))
        entry["rmse_95ci_um"] = [float(np.percentile(samples, 2.5)),
                                 float(np.percentile(samples, 97.5))]
        result[readout] = entry
    present = [value["rmse_um"] for value in result.values()]
    result["aggregate"] = {"weighted_rmse_um": math.sqrt(sum(value ** 2 for value in present) / len(present))}
    return result


def daily_diagnostics(rows: list[dict], predictions: dict, *, absolute_days: bool) -> dict:
    result = {}
    for readout in READOUTS:
        by_day = defaultdict(list)
        for row in rows:
            observed = row[readout]
            if observed is None:
                continue
            key = row["day"] if absolute_days else row["day"] - MODEL_CONSTANTS["day_origin"]
            by_day[row["day"]].append(predictions[key][readout] - observed)
        result[readout] = {
            str(day): {
                "n": len(errors),
                "bias_um": float(np.mean(errors)),
                "rmse_um": float(np.sqrt(np.mean(np.asarray(errors) ** 2))),
            }
            for day, errors in sorted(by_day.items())
        }
    return result
