"""Fresh-switch check of endpoint-consistent critical-radius mapping and core delay.

The legacy adaptation mapping uses critical = rc_n / sqrt(alpha(m)), which does
not equal rc_h when the memory reaches its hypoxic endpoint. This script repairs
the mapping by interpolating critical radius directly between the fitted
normoxic and hypoxic endpoints, then scores the repaired model against the
previously untouched deoxygenation switch (WM164 default; WM983 fixed-transfer validation supported). It also tests whether the
delayed necrotic-core state from the reoxygenation analysis helps on this fresh
switch. Fits use constant endpoints and day-2 reoxygenation training only.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.tumor_biology.melanoma_adaptation import (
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
    unpack_parameters,
)
from examples.tumor_biology.melanoma_benchmark import (
    MEASUREMENTS,
    MODEL_CONSTANTS,
    READOUTS,
    fit_spatial,
    inhibited_radius,
    hypoxic_radius,
    load_measurements,
    necrotic_radius,
    radii_at,
    simulate_spatial,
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


def fit_recovery_tau(rows: list[dict], normoxia: tuple, hypoxia: tuple,
                     alpha_ratio: float, outer0: float, mapping: str) -> float:
    days = sorted({row["day"] for row in rows})
    switch_day = TRANSFER_SWITCH_DAY[TRAINING_SWITCH]

    def objective(log_tau: float) -> float:
        tau = math.exp(log_tau)
        predictions = switched_core(
            normoxia, hypoxia, alpha_ratio, tau, outer0, switch_day, days,
            mapping=mapping, rising=False,
        )
        return prediction_loss(rows, predictions)

    return math.exp(half_interval(objective, math.log(0.02), math.log(10.0)))


def fit_core_tau(normoxia_rows: list[dict], hypoxia_rows: list[dict],
                 training_rows: list[dict], normoxia: tuple, hypoxia: tuple,
                 alpha_ratio: float, tau: float, normoxia_outer: float,
                 hypoxia_outer: float, training_outer: float) -> float:
    normox_days = sorted({row["day"] for row in normoxia_rows})
    hypoxia_days = sorted({row["day"] for row in hypoxia_rows})
    training_days = sorted({row["day"] for row in training_rows})
    switch_day = TRANSFER_SWITCH_DAY[TRAINING_SWITCH]

    def objective(log_tau_core: float) -> float:
        tau_core = math.exp(log_tau_core)
        normoxia_predictions = simulate_spatial_with_core(
            normoxia, normoxia_outer, PARTIAL_NORMOXIA, normox_days, tau_core)
        hypoxia_predictions = simulate_spatial_with_core(
            hypoxia, hypoxia_outer, PARTIAL_HYPOXIA, hypoxia_days, tau_core)
        training_predictions = switched_core(
            normoxia, hypoxia, alpha_ratio, tau, training_outer, switch_day,
            training_days, mapping="repaired", rising=False, tau_core=tau_core)
        return (
            prediction_loss(normoxia_rows, normoxia_predictions)
            + prediction_loss(hypoxia_rows, hypoxia_predictions)
            + prediction_loss(training_rows, training_predictions)
        )

    return math.exp(half_interval(objective, math.log(0.01), math.log(10.0)))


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

def decision_text(cell_line: str, fresh_switch: str = "deoxygenation") -> str:
    delayed = ("delayed core remains unpromoted if it worsens this fresh switch."
               if cell_line != "WM983" else
               "delayed core was not scored on this switch because tau_core was not trained in this line.")
    return (
        f"Fresh {cell_line} {fresh_switch} comparison only; no engine mechanism is promoted. "
        "The endpoint-consistent critical-radius repair is retained as a diagnostic improvement only "
        "if it reduces fresh-switch error relative to the legacy mapping; all frozen tolerances still "
        f"apply and original failed predictions are preserved; {delayed}"
    )


def evaluate(cell_line: str = "WM164", fixed_tau: float | None = None) -> dict:
    rows = load_measurements()
    masked, _ = mask_non_surrounding_hypoxia(rows)
    manifest = build_manifest(rows, MEASUREMENTS, cell_line)
    normoxia_rows = select_rows(masked, "normoxia", cell_line)
    hypoxia_rows = select_rows(masked, "hypoxia", cell_line)
    training_rows = post_switch_rows(masked, TRAINING_SWITCH, cell_line)
    fresh_rows = [row for row in select_rows(masked, "deoxygenation", cell_line) if row["day"] > 2]
    normoxia_fit = fit_spatial(
        normoxia_rows, manifest["initial_conditions"]["normoxia_day2_mean_outer_um"], PARTIAL_NORMOXIA)[0]
    hypoxia_fit = fit_spatial(
        hypoxia_rows, manifest["initial_conditions"]["hypoxia_day2_mean_outer_um"], PARTIAL_HYPOXIA)[0]
    normoxia = unpack_parameters(normoxia_fit)
    hypoxia = unpack_parameters(hypoxia_fit)
    alpha_ratio = (PARTIAL_HYPOXIA / PARTIAL_NORMOXIA) * (normoxia[2] / hypoxia[2]) ** 2
    training_outer = manifest["initial_conditions"]["training_switch_day2_mean_outer_um"]
    fresh_days = sorted({row["day"] for row in fresh_rows})
    fresh_outer = manifest["initial_conditions"]["normoxia_day2_mean_outer_um"]

    if fixed_tau is None:
        tau_legacy = fit_recovery_tau(
            training_rows, normoxia, hypoxia, alpha_ratio, training_outer, "legacy")
        tau_repaired = fit_recovery_tau(
            training_rows, normoxia, hypoxia, alpha_ratio, training_outer, "repaired")
    else:
        tau_legacy = fixed_tau
        tau_repaired = fixed_tau
    tau_core = None
    candidates = {
        "legacy_endpoint_mapping": switched_core(
            normoxia, hypoxia, alpha_ratio, tau_legacy, fresh_outer, 2, fresh_days,
            mapping="legacy", rising=True),
        "repaired_endpoint_mapping": switched_core(
            normoxia, hypoxia, alpha_ratio, tau_repaired, fresh_outer, 2, fresh_days,
            mapping="repaired", rising=True),
    }
    if fixed_tau is None and training_rows:
        tau_core = fit_core_tau(
            normoxia_rows, hypoxia_rows, training_rows, normoxia, hypoxia, alpha_ratio,
            tau_repaired, manifest["initial_conditions"]["normoxia_day2_mean_outer_um"],
            manifest["initial_conditions"]["hypoxia_day2_mean_outer_um"], training_outer)
        candidates["repaired_endpoint_delayed_core"] = switched_core(
            normoxia, hypoxia, alpha_ratio, tau_repaired, fresh_outer, 2, fresh_days,
            mapping="repaired", rising=True, tau_core=tau_core)
    tolerances = manifest["tolerances_um"]["calibration_condition_day_sd"]
    frozen_benchmark = ROOT / "output/tumor-biology/melanoma/freeze.json"
    if cell_line == "WM983" and frozen_benchmark.exists():
        loaded = json.loads(frozen_benchmark.read_text(encoding="utf-8"))
        tolerances = loaded["tolerances_um"]["calibration_median_within_day_sd"]
    results = {}
    for name, predictions in candidates.items():
        metrics = prediction_metrics(fresh_rows, predictions)
        results[name] = {
            "aggregate_rmse_um": metrics["aggregate"]["weighted_rmse_um"],
            "readout_rmse_um": {readout: metrics[readout]["rmse_um"]
                                for readout in READOUTS if readout in metrics},
            "predictions_by_day": predictions,
            "daily_residuals": daily_residuals(fresh_rows, predictions),
            "passes_tolerance": {
                readout: metrics[readout]["rmse_um"] <= tolerances[readout]
                for readout in READOUTS if readout in metrics
            },
        }
    return {
        "cell_line": cell_line,
        "fresh_switch": "deoxygenation",
        "fresh_days": fresh_days,
        "fresh_rows": len(fresh_rows),
        "mapping_note": "legacy critical=rc_n/sqrt(alpha(m)) misses rc_h at m=1; repaired critical=rc_n+m*(rc_h-rc_n)",
        "tau_legacy_days": tau_legacy,
        "tau_repaired_days": tau_repaired,
        "tau_core_repaired_days": tau_core,
        "fixed_tau_transfer_days": fixed_tau,
        "endpoint_parameters": {"normoxia": normoxia_fit, "hypoxia": hypoxia_fit,
                                "alpha_ratio": alpha_ratio},
        "frozen_tolerances_um": tolerances,
        "candidates": results,
        "decision": decision_text(cell_line, "deoxygenation"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell-line", default="WM164")
    parser.add_argument("--fixed-tau", type=float, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    output = args.output
    if output is None:
        output = (ROOT / "output/tumor-biology/melanoma-core-fresh-switch.json"
                  if args.cell_line == "WM164" else
                  ROOT / f"output/tumor-biology/melanoma-core-fresh-switch-{args.cell_line.lower()}.json")
    result = evaluate(args.cell_line, args.fixed_tau)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
