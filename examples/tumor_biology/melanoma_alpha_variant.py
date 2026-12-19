"""Test a separate oxygen-consumption adaptation timescale on frozen melanoma switches.

Uses the same frozen manifests and baseline endpoint fits as
`melanoma_adaptation.py` but lets alpha (oxygen consumption) recover with a
separate tau_alpha while growth, loss and waste retain tau. Fitted only on each
cell line's day-2 reoxygenation training split; day-4 switch is held out.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples.tumor_biology.melanoma_adaptation import (
    HELD_OUT_SWITCH,
    PARTIAL_HYPOXIA,
    PARTIAL_NORMOXIA,
    TRAINING_SWITCH,
    TRANSFER_SWITCH_DAY,
    build_manifest,
    mask_non_surrounding_hypoxia,
    post_switch_rows,
    prediction_loss,
    prediction_metrics,
    unpack_parameters,
)
from examples.tumor_biology.melanoma_benchmark import (
    MEASUREMENTS,
    MODEL_CONSTANTS,
    derivative,
    fit_spatial,
    load_measurements,
    nelder_mead,
    radii_at,
)
from examples.tumor_biology.melanoma_benchmark import ROOT as _ROOT

ROOT = Path(__file__).resolve().parents[2]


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


def evaluate_cell_line(rows: list[dict], cell_line: str) -> dict:
    manifest = build_manifest(rows, MEASUREMENTS, cell_line)
    masked, _ = mask_non_surrounding_hypoxia(rows)
    norm_rows = [row for row in masked if row["cell_line"] == cell_line and row["condition"] in
                 (17, 18, 19, 15, 16) and row["day"] in (2, 3, 4, 6, 8)]
    hyp_rows = [row for row in masked if row["cell_line"] == cell_line and row["condition"] in (1, 2, 3, 4)]
    norm, _ = fit_spatial(norm_rows, manifest["initial_conditions"]["normoxia_day2_mean_outer_um"],
                          PARTIAL_NORMOXIA)
    hyp, _ = fit_spatial(hyp_rows, manifest["initial_conditions"]["hypoxia_day2_mean_outer_um"],
                         PARTIAL_HYPOXIA)
    ne = unpack_parameters(norm)
    he = unpack_parameters(hyp)
    alpha_ratio = (PARTIAL_HYPOXIA / PARTIAL_NORMOXIA) * (
        norm["critical_radius_um"] / hyp["critical_radius_um"]) ** 2
    training = post_switch_rows(masked, TRAINING_SWITCH, cell_line)
    held_out = post_switch_rows(masked, HELD_OUT_SWITCH, cell_line)
    training_days = sorted({row["day"] for row in training})
    held_days = sorted({row["day"] for row in held_out})
    training_outer = manifest["initial_conditions"]["training_switch_day2_mean_outer_um"]
    held_outer = manifest["initial_conditions"]["held_out_switch_day4_mean_outer_um"]

    starts = [(1.0, 1.0), (2.0, 2.0), (3.0, 1.0)]
    def objective(log_parameters):
        tau = math.exp(log_parameters[0])
        tau_alpha = math.exp(log_parameters[1])
        if tau < 0.02 or tau > 15.0 or tau_alpha < 0.02 or tau_alpha > 15.0:
            return 1e12
        predictions = switched_radii_alpha(ne, he, alpha_ratio, tau, tau_alpha, training_outer,
                                           TRANSFER_SWITCH_DAY[TRAINING_SWITCH], training_days)
        return prediction_loss(training, predictions)

    best, best_value = None, math.inf
    for start in starts:
        candidate, value = nelder_mead(objective, np.log(np.array(start)), step=0.15,
                                       max_iterations=1200, tolerance=1e-8)
        if value < best_value:
            best, best_value = candidate, value
    tau = math.exp(best[0])
    tau_alpha = math.exp(best[1])
    tr_pred = switched_radii_alpha(ne, he, alpha_ratio, tau, tau_alpha, training_outer,
                                   TRANSFER_SWITCH_DAY[TRAINING_SWITCH], training_days)
    ho_pred = switched_radii_alpha(ne, he, alpha_ratio, tau, tau_alpha, held_outer,
                                   TRANSFER_SWITCH_DAY[HELD_OUT_SWITCH], held_days)
    return {
        "cell_line": cell_line,
        "tau_days": tau,
        "tau_alpha_days": tau_alpha,
        "training_aggregate_rmse_um": prediction_metrics(training, tr_pred)["aggregate"]["weighted_rmse_um"],
        "held_out_aggregate_rmse_um": prediction_metrics(held_out, ho_pred)["aggregate"]["weighted_rmse_um"],
        "held_out_rmse_um": {
            readout: prediction_metrics(held_out, ho_pred)[readout]["rmse_um"]
            for readout in ("outer", "inhibited", "necrotic", "hypoxic")
            if readout in prediction_metrics(held_out, ho_pred)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=_ROOT / "output/tumor-biology/melanoma-alpha-variant.json")
    args = parser.parse_args()
    rows = load_measurements()
    result = {cell: evaluate_cell_line(rows, cell) for cell in ("WM164", "WM793")}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
