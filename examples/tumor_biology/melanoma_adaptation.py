"""Test one-memory oxygen adaptation on WM793b reoxygenation switches.

Data: Murphy et al. (2023) published workbooks (see melanoma_benchmark.py for
provenance). Separate from the WM983b benchmark: WM793b is a different human
melanoma cell line. Calibration uses constant WM793b normoxia/hypoxia for the
two endpoint parameter sets and the day-2 reoxygenation switch for one recovery
time. The day-4 reoxygenation switch is held out.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples.tumor_biology.melanoma_benchmark import (
    ASSAY,
    MODEL_CONSTANTS,
    READOUTS,
    SCENARIOS,
    SOURCE_COMMIT,
    SOURCE_DOI,
    SOURCE_REPOSITORY,
    derivative,
    fit_spatial,
    half_interval,
    load_measurements,
    radii_at,
)
from examples.tumor_biology.melanoma_benchmark import metrics as constant_metrics

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_OUTPUT = ROOT / "output/tumor-biology/melanoma-adaptation"
CELL_LINE = "WM793"
BASELINE_SCENARIOS = ("normoxia", "hypoxia")
TRAINING_SWITCH = "reoxygenation_day2"
HELD_OUT_SWITCH = "reoxygenation_day4"
TRANSFER_SWITCH_DAY = {"reoxygenation_day2": 2, "reoxygenation_day4": 4}
PARTIAL_NORMOXIA = MODEL_CONSTANTS["normoxia_o2_percent"]
PARTIAL_HYPOXIA = MODEL_CONSTANTS["hypoxia_o2_percent"]


def scenario_map(scenario: str) -> dict[int, int]:
    return {day: condition for day, condition in SCENARIOS[scenario].items()}


def select_rows(rows: list[dict], scenario: str, cell_line: str = CELL_LINE) -> list[dict]:
    mapping = scenario_map(scenario)
    return [row for row in rows if row["cell_line"] == cell_line and mapping.get(row["day"]) == row["condition"]]


def post_switch_rows(rows: list[dict], scenario: str, cell_line: str = CELL_LINE) -> list[dict]:
    switch_day = TRANSFER_SWITCH_DAY[scenario]
    return [row for row in select_rows(rows, scenario, cell_line) if row["day"] > switch_day]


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


def condition_day_tolerances(rows: list[dict]) -> dict[str, float]:
    result = {}
    for readout in READOUTS:
        groups = defaultdict(list)
        for row in rows:
            if row[readout] is not None:
                groups[(row["condition"], row["day"])].append(row[readout])
        sds = [statistics.stdev(values) for values in groups.values() if len(values) > 1]
        result[readout] = statistics.median(sds)
    return result


def day_two_mean(rows: list[dict], day: int) -> float:
    values = [row["outer"] for row in rows if row["day"] == day and row["outer"] is not None]
    return statistics.mean(values)


def build_manifest(rows: list[dict], measurements_path: Path, cell_line: str = CELL_LINE) -> dict:
    from examples.tumor_biology.melanoma_benchmark import data_sha256

    masked, total_excluded = mask_non_surrounding_hypoxia(rows)
    excluded_counts = {
        "all_rows": total_excluded,
        "normoxia": mask_non_surrounding_hypoxia(select_rows(rows, "normoxia", cell_line))[1],
        "hypoxia": mask_non_surrounding_hypoxia(select_rows(rows, "hypoxia", cell_line))[1],
        "training_day2_switch": mask_non_surrounding_hypoxia(post_switch_rows(rows, TRAINING_SWITCH, cell_line))[1],
        "held_out_day4_switch": mask_non_surrounding_hypoxia(post_switch_rows(rows, HELD_OUT_SWITCH, cell_line))[1],
    }
    constant_rows = []
    for scenario in BASELINE_SCENARIOS:
        constant_rows.extend(select_rows(masked, scenario, cell_line))
    training = post_switch_rows(masked, TRAINING_SWITCH, cell_line)
    held_out = post_switch_rows(masked, HELD_OUT_SWITCH, cell_line)
    return {
        "version": 2,
        "source": {
            "citation": "Murphy et al., PLoS Comput Biol 19(1): e1010833 (2023)",
            "doi": SOURCE_DOI,
            "repository": SOURCE_REPOSITORY,
            "commit": SOURCE_COMMIT,
        },
        "assay": {**ASSAY, "cell_line": cell_line},
        "data_sha256": data_sha256(measurements_path),
        "separation": f"new {cell_line} experiment; WM983b benchmark unchanged",
        "splits": {
            "constant_endpoint_calibration": {
                "cell_line": cell_line,
                "scenarios": list(BASELINE_SCENARIOS),
                "n_spheroids": len({row["fname"] for row in constant_rows}),
                "conditions": {name: SCENARIOS[name] for name in BASELINE_SCENARIOS},
            },
            "adaptation_training_switch": {
                "scenario": TRAINING_SWITCH,
                "switch_day": TRANSFER_SWITCH_DAY[TRAINING_SWITCH],
                "post_switch_days": sorted({row["day"] for row in training}),
                "n_spheroids": len({row["fname"] for row in training}),
            },
            "adaptation_held_out_switch": {
                "scenario": HELD_OUT_SWITCH,
                "switch_day": TRANSFER_SWITCH_DAY[HELD_OUT_SWITCH],
                "post_switch_days": sorted({row["day"] for row in held_out}),
                "n_spheroids": len({row["fname"] for row in held_out}),
            },
        },
        "readouts": {
            name: {
                "units": "um",
                "zero": "measured absence",
                "missing": "excluded pairwise",
                **({"rule": "exclude when hypoxic < necrotic; Murphy et al. Fig BB(c) "
                             "omits images where pimonidazole does not surround the core"}
                   if name == "hypoxic" else {}),
            }
            for name in READOUTS
        },
        "hypoxic_rows_excluded": excluded_counts,
        "weights": "equal per non-missing spheroid within a readout; equal readout weight in aggregate loss",
        "tolerances_um": {
            "definition": f"median within-(condition,day) biological SD across {cell_line} normoxia and hypoxia",
            "calibration_condition_day_sd": condition_day_tolerances(constant_rows),
        },
        "initial_conditions": {
            "normoxia_day2_mean_outer_um": day_two_mean(select_rows(rows, "normoxia", cell_line), 2),
            "hypoxia_day2_mean_outer_um": day_two_mean(select_rows(rows, "hypoxia", cell_line), 2),
            "training_switch_day2_mean_outer_um": day_two_mean(select_rows(rows, "reoxygenation_day2", cell_line), 2),
            "held_out_switch_day4_mean_outer_um": day_two_mean(select_rows(rows, "reoxygenation_day4", cell_line), 4),
        },
        "model": {
            "constant_parameters": ["s", "lambda", "Rc", "Rd"] + ["normoxia/hypoxia endpoint pair"],
            "adaptation_parameter": ["recovery_time_days"],
            "memory_law": "m(t) = exp(-(t - t_switch)/tau_recovery), m=1 in adapted hypoxia, 0 in normoxia",
            "oxygen_consumption_ratio": "alpha_h/alpha_n = (2/21)*(Rc_n/Rc_h)^2",
            "interpolated_parameters": "s, lambda, Rd linear in m; Rc from p_inf and alpha(m)",
            "transport_constraint": "one scalar memory with a single recovery time",
        },
        "transfer": {
            "oxygen_switch": "21% -> 2% for deoxygenation, 2% -> 21% for reoxygenation",
            "held_out_switch": "predict day-4 reoxygenation with recovery time fitted only on day-2 reoxygenation",
        },
    }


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


def unpack_parameters(parameters: dict) -> tuple:
    return (parameters["growth_rate_per_day"], parameters["necrotic_loss_per_day"],
            parameters["critical_radius_um"], parameters["waste_radius_um"])


def run_fit(rows: list[dict], manifest: dict, output: Path, cell_line: str = CELL_LINE) -> None:
    rows, _ = mask_non_surrounding_hypoxia(rows)
    normoxia_rows = select_rows(rows, "normoxia", cell_line)
    hypoxia_rows = select_rows(rows, "hypoxia", cell_line)
    normoxia, normoxia_predictions = fit_spatial(
        normoxia_rows, manifest["initial_conditions"]["normoxia_day2_mean_outer_um"], PARTIAL_NORMOXIA)
    hypoxia, hypoxia_predictions = fit_spatial(
        hypoxia_rows, manifest["initial_conditions"]["hypoxia_day2_mean_outer_um"], PARTIAL_HYPOXIA)
    training_rows = post_switch_rows(rows, TRAINING_SWITCH, cell_line)
    held_out_rows = post_switch_rows(rows, HELD_OUT_SWITCH, cell_line)
    norm_tuple = unpack_parameters(normoxia)
    hyp_tuple = unpack_parameters(hypoxia)
    alpha_ratio = (PARTIAL_HYPOXIA / PARTIAL_NORMOXIA) * (
        normoxia["critical_radius_um"] / hypoxia["critical_radius_um"]
    ) ** 2
    training_days = sorted({row["day"] for row in training_rows})
    held_out_days = sorted({row["day"] for row in held_out_rows})
    training_outer = manifest["initial_conditions"]["training_switch_day2_mean_outer_um"]
    held_outer = manifest["initial_conditions"]["held_out_switch_day4_mean_outer_um"]

    def training_loss(log_tau: float) -> float:
        tau = math.exp(log_tau)
        predictions = switched_radii(norm_tuple, hyp_tuple, alpha_ratio, tau, training_outer,
                                     TRANSFER_SWITCH_DAY[TRAINING_SWITCH], training_days)
        return prediction_loss(training_rows, predictions)

    best_log_tau = half_interval(training_loss, math.log(0.02), math.log(10.0))
    tau = math.exp(best_log_tau)
    training_predictions = switched_radii(norm_tuple, hyp_tuple, alpha_ratio, tau, training_outer,
                                          TRANSFER_SWITCH_DAY[TRAINING_SWITCH], training_days)
    held_predictions = switched_radii(norm_tuple, hyp_tuple, alpha_ratio, tau, held_outer,
                                      TRANSFER_SWITCH_DAY[HELD_OUT_SWITCH], held_out_days)

    results = {
        "freeze_data_sha256": manifest["data_sha256"],
        "baseline_parameters": {
            "normoxia": normoxia,
            "hypoxia": hypoxia,
            "alpha_h_over_alpha_n": alpha_ratio,
        },
        "recovery_time_days": tau,
        "training": prediction_metrics(training_rows, training_predictions),
        "held_out": prediction_metrics(held_out_rows, held_predictions),
        "tolerances_um": manifest["tolerances_um"],
    }
    results["acceptance"] = {
        name: {
            readout: results[name][readout]["rmse_um"]
            <= manifest["tolerances_um"]["calibration_condition_day_sd"][readout]
            for readout in READOUTS if readout in results[name]
        }
        for name in ("training", "held_out")
    }
    diagnostics = {
        "cell_line": cell_line,
        "constant_normoxia": {
            **constant_metrics(normoxia_rows, normoxia_predictions),
            "by_day": daily_diagnostics(normoxia_rows, normoxia_predictions, absolute_days=False),
        },
        "constant_hypoxia": {
            **constant_metrics(hypoxia_rows, hypoxia_predictions),
            "by_day": daily_diagnostics(hypoxia_rows, hypoxia_predictions, absolute_days=False),
        },
        "training_day2_switch_by_day": daily_diagnostics(
            training_rows, training_predictions, absolute_days=True),
        "held_out_day4_switch_by_day": daily_diagnostics(
            held_out_rows, held_predictions, absolute_days=True),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n",
                                         encoding="utf-8")
    (output / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2, sort_keys=True) + "\n",
                                             encoding="utf-8")
    rows_for_csv = []
    for label, rows_subset, predictions in (
        ("training_day2_switch", training_rows, training_predictions),
        ("held_out_day4_switch", held_out_rows, held_predictions),
    ):
        for row in rows_subset:
            for readout in READOUTS:
                rows_for_csv.append({
                    "split": label,
                    "fname": row["fname"],
                    "day": row["day"],
                    "readout": readout,
                    "observed_um": "" if row[readout] is None else row[readout],
                    "predicted_um": predictions[row["day"]][readout],
                })
    import csv
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows_for_csv[0]))
        writer.writeheader()
        writer.writerows(rows_for_csv)
    print(json.dumps(results, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cell-line", default=CELL_LINE)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--fit", action="store_true")
    args = parser.parse_args()
    if args.output is None:
        args.output = DEFAULT_OUTPUT if args.cell_line == CELL_LINE else (
            ROOT / f"output/tumor-biology/melanoma-adaptation-{args.cell_line.lower()}")
    from examples.tumor_biology.melanoma_benchmark import MEASUREMENTS, data_sha256

    rows = load_measurements()
    manifest_path = args.output / "freeze.json"
    if args.freeze or not args.fit:
        manifest = build_manifest(rows, MEASUREMENTS, args.cell_line)
        args.output.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Wrote frozen adaptation manifest to {manifest_path}")
        if not args.fit:
            return
    if args.fit:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["data_sha256"] != data_sha256(MEASUREMENTS):
            raise SystemExit("Measurement CSV does not match frozen adaptation manifest")
        run_fit(rows, manifest, args.output, args.cell_line)


if __name__ == "__main__":
    main()
