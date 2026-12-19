"""Test a minimal delayed necrotic-core state on frozen melanoma spheroids.

The baseline reduced model sets necrotic radius instantaneously from outer and
critical radius. This candidate adds one necrotic-radius relaxation time
(tau_core) so core formation/clearance lags the instantaneous target, while
keeping baseline endpoint parameters and adaptation recovery time fixed.
tau_core is fitted on constant normoxia/hypoxia plus day-2 training switches;
day-4 switches remain held out.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.tumor_biology.melanoma_adaptation import (
    HELD_OUT_SWITCH,
    PARTIAL_HYPOXIA,
    PARTIAL_NORMOXIA,
    TRAINING_SWITCH,
    TRANSFER_SWITCH_DAY,
    build_manifest,
    half_interval,
    mask_non_surrounding_hypoxia,
    post_switch_rows,
    prediction_loss,
    prediction_metrics,
    select_rows,
    switched_radii,
    unpack_parameters,
)
from examples.tumor_biology.melanoma_benchmark import (
    MEASUREMENTS,
    MODEL_CONSTANTS,
    fit_spatial,
    inhibited_radius,
    hypoxic_radius,
    load_measurements,
    necrotic_radius,
    nelder_mead,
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
        growth, loss, critical, waste = parameters
        param_at = lambda day: (growth, loss, critical, waste)
        pressure_at = lambda day: partial_pressure
    else:
        start_day = switch_day
        param_at = _params_function(parameters[0], parameters[1], adaptation["alpha_ratio"],
                                    adaptation["tau"], switch_day)
        pressure_at = lambda day: PARTIAL_NORMOXIA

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
        result[day] = _record(outer, necrotic, critical, waste, pressure_at(day))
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
            result[output_day] = _record(outer, necrotic, critical, waste, pressure_at(output_day))
    return result


def evaluate_cell_line(rows, cell_line):
    manifest = build_manifest(rows, MEASUREMENTS, cell_line)
    masked, _ = mask_non_surrounding_hypoxia(rows)
    norm = select_rows(masked, "normoxia", cell_line)
    hyp = select_rows(masked, "hypoxia", cell_line)
    training = post_switch_rows(masked, TRAINING_SWITCH, cell_line)
    held_out = post_switch_rows(masked, HELD_OUT_SWITCH, cell_line)
    norm_fit = fit_spatial(norm, manifest["initial_conditions"]["normoxia_day2_mean_outer_um"],
                           PARTIAL_NORMOXIA)[0]
    hyp_fit = fit_spatial(hyp, manifest["initial_conditions"]["hypoxia_day2_mean_outer_um"],
                          PARTIAL_HYPOXIA)[0]
    norm_tuple = unpack_parameters(norm_fit)
    hyp_tuple = unpack_parameters(hyp_fit)
    alpha_ratio = (PARTIAL_HYPOXIA / PARTIAL_NORMOXIA) * (
        norm_fit["critical_radius_um"] / hyp_fit["critical_radius_um"]) ** 2
    # Fit single-memory recovery time on training switch for baseline comparison.
    training_days = sorted({row["day"] for row in training})
    training_outer = manifest["initial_conditions"]["training_switch_day2_mean_outer_um"]

    def training_objective(log_tau):
        tau = math.exp(log_tau)
        preds = switched_radii(norm_tuple, hyp_tuple, alpha_ratio, tau, training_outer,
                               TRANSFER_SWITCH_DAY[TRAINING_SWITCH], training_days)
        return prediction_loss(training, preds)

    tau = math.exp(half_interval(training_objective, math.log(0.02), math.log(10.0)))
    adaptation = {"alpha_ratio": alpha_ratio, "tau": tau}
    norm_days = sorted({row["day"] for row in norm})
    hyp_days = sorted({row["day"] for row in hyp})
    held_days = sorted({row["day"] for row in held_out})

    def objective(log_tau_core):
        tau_core = math.exp(log_tau_core)
        npred = simulate_core(norm_tuple, manifest["initial_conditions"]["normoxia_day2_mean_outer_um"],
                              PARTIAL_NORMOXIA, norm_days, tau_core)
        hpred = simulate_core(hyp_tuple, manifest["initial_conditions"]["hypoxia_day2_mean_outer_um"],
                              PARTIAL_HYPOXIA, hyp_days, tau_core)
        tpred = simulate_core((norm_tuple, hyp_tuple),
                              training_outer, PARTIAL_NORMOXIA, training_days, tau_core,
                              TRANSFER_SWITCH_DAY[TRAINING_SWITCH], adaptation)
        return (prediction_loss(norm, npred) + prediction_loss(hyp, hpred)
                + prediction_loss(training, tpred))

    tau_core = math.exp(half_interval(objective, math.log(0.01), math.log(10.0)))
    npred = simulate_core(norm_tuple, manifest["initial_conditions"]["normoxia_day2_mean_outer_um"],
                          PARTIAL_NORMOXIA, norm_days, tau_core)
    hpred = simulate_core(hyp_tuple, manifest["initial_conditions"]["hypoxia_day2_mean_outer_um"],
                          PARTIAL_HYPOXIA, hyp_days, tau_core)
    tpred = simulate_core((norm_tuple, hyp_tuple), training_outer, PARTIAL_NORMOXIA,
                          training_days, tau_core, TRANSFER_SWITCH_DAY[TRAINING_SWITCH], adaptation)
    hopred = simulate_core((norm_tuple, hyp_tuple),
                           manifest["initial_conditions"]["held_out_switch_day4_mean_outer_um"],
                           PARTIAL_NORMOXIA, held_days, tau_core,
                           TRANSFER_SWITCH_DAY[HELD_OUT_SWITCH], adaptation)

    def objective_split(log_values):
        tau_form = math.exp(log_values[0])
        tau_clear = math.exp(log_values[1])
        if tau_form < 0.01 or tau_form > 10.0 or tau_clear < 0.01 or tau_clear > 10.0:
            return 1e12
        np2 = simulate_core(norm_tuple, manifest["initial_conditions"]["normoxia_day2_mean_outer_um"],
                            PARTIAL_NORMOXIA, norm_days, tau_form, tau_clear=tau_clear)
        hp2 = simulate_core(hyp_tuple, manifest["initial_conditions"]["hypoxia_day2_mean_outer_um"],
                            PARTIAL_HYPOXIA, hyp_days, tau_form, tau_clear=tau_clear)
        tp2 = simulate_core((norm_tuple, hyp_tuple), training_outer, PARTIAL_NORMOXIA,
                            training_days, tau_form, TRANSFER_SWITCH_DAY[TRAINING_SWITCH],
                            adaptation, tau_clear=tau_clear)
        return prediction_loss(norm, np2) + prediction_loss(hyp, hp2) + prediction_loss(training, tp2)

    starts = [(math.log(tau_core), math.log(tau_core)),
              (math.log(0.2), math.log(2.0)), (math.log(2.0), math.log(0.2))]
    best_split, best_value = None, math.inf
    for start in starts:
        candidate, value = nelder_mead(objective_split, np.array(start), step=0.15,
                                       max_iterations=600, tolerance=1e-7)
        if value < best_value:
            best_split, best_value = candidate, value
    tau_form = math.exp(best_split[0])
    tau_clear = math.exp(best_split[1])
    npred_split = simulate_core(norm_tuple, manifest["initial_conditions"]["normoxia_day2_mean_outer_um"],
                                PARTIAL_NORMOXIA, norm_days, tau_form, tau_clear=tau_clear)
    hpred_split = simulate_core(hyp_tuple, manifest["initial_conditions"]["hypoxia_day2_mean_outer_um"],
                                PARTIAL_HYPOXIA, hyp_days, tau_form, tau_clear=tau_clear)
    tpred_split = simulate_core((norm_tuple, hyp_tuple), training_outer, PARTIAL_NORMOXIA,
                                training_days, tau_form, TRANSFER_SWITCH_DAY[TRAINING_SWITCH],
                                adaptation, tau_clear=tau_clear)
    hopred_split = simulate_core((norm_tuple, hyp_tuple),
                                 manifest["initial_conditions"]["held_out_switch_day4_mean_outer_um"],
                                 PARTIAL_NORMOXIA, held_days, tau_form,
                                 TRANSFER_SWITCH_DAY[HELD_OUT_SWITCH], adaptation, tau_clear=tau_clear)
    baseline_np = simulate_core(norm_tuple, manifest["initial_conditions"]["normoxia_day2_mean_outer_um"],
                                PARTIAL_NORMOXIA, norm_days, 0.0)
    baseline_hp = simulate_core(hyp_tuple, manifest["initial_conditions"]["hypoxia_day2_mean_outer_um"],
                                PARTIAL_HYPOXIA, hyp_days, 0.0)
    baseline_tp = simulate_core((norm_tuple, hyp_tuple), training_outer, PARTIAL_NORMOXIA,
                                training_days, 0.0, TRANSFER_SWITCH_DAY[TRAINING_SWITCH], adaptation)
    baseline_hop = simulate_core((norm_tuple, hyp_tuple),
                                 manifest["initial_conditions"]["held_out_switch_day4_mean_outer_um"],
                                 PARTIAL_NORMOXIA, held_days, 0.0,
                                 TRANSFER_SWITCH_DAY[HELD_OUT_SWITCH], adaptation)
    return {
        "cell_line": cell_line,
        "tau_core_days": tau_core,
        "training_recovery_time_days": tau,
        "tau_form_days": tau_form,
        "tau_clear_days": tau_clear,
        "candidate": {
            "training_aggregate_rmse_um": prediction_metrics(training, tpred)["aggregate"]["weighted_rmse_um"],
            "held_out_aggregate_rmse_um": prediction_metrics(held_out, hopred)["aggregate"]["weighted_rmse_um"],
            "held_out_rmse_um": {rd: prediction_metrics(held_out, hopred)[rd]["rmse_um"]
                                 for rd in ("outer", "inhibited", "necrotic", "hypoxic")},
        },
        "separate_candidate": {
            "training_aggregate_rmse_um": prediction_metrics(training, tpred_split)["aggregate"]["weighted_rmse_um"],
            "held_out_aggregate_rmse_um": prediction_metrics(held_out, hopred_split)["aggregate"]["weighted_rmse_um"],
            "held_out_rmse_um": {rd: prediction_metrics(held_out, hopred_split)[rd]["rmse_um"]
                                 for rd in ("outer", "inhibited", "necrotic", "hypoxic")},
        },
        "baseline": {
            "training_aggregate_rmse_um": prediction_metrics(training, baseline_tp)["aggregate"]["weighted_rmse_um"],
            "held_out_aggregate_rmse_um": prediction_metrics(held_out, baseline_hop)["aggregate"]["weighted_rmse_um"],
            "held_out_rmse_um": {rd: prediction_metrics(held_out, baseline_hop)[rd]["rmse_um"]
                                 for rd in ("outer", "inhibited", "necrotic", "hypoxic")},
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "output/tumor-biology/melanoma-core-variant.json")
    args = parser.parse_args()
    rows = load_measurements()
    result = {cell: evaluate_cell_line(rows, cell) for cell in ("WM164", "WM793")}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
