"""Preregistered screening analysis for paired spheroid trajectories."""

import argparse
import json
from pathlib import Path

import numpy as np


EXPECTED_SEEDS = tuple(range(201, 241))
BOOTSTRAP_SEED = 20261212
BOOTSTRAP_REPLICATES = 50_000
CONFIDENCE = 0.90
SCREENING_MARGINS = {
    "live_count": 5.0,
    "dead_count": 5.0,
    "live_count_within_32um": 5.0,
    "live_radius_median_um": 2.0,
    "time_average_nutrient": 0.02,
}


def final_rows(trajectory, engine):
    rows = [row for row in trajectory if row["engine"] == engine and row["time_min"] <= 360]
    if not rows:
        raise ValueError(f"No six-hour snapshots for {engine}")
    return sorted(rows, key=lambda row: row["time_min"])


def integrated_mean(rows):
    times = np.asarray([row["time_min"] for row in rows], dtype=np.float64)
    values = np.asarray([row["nutrient_mean"] for row in rows], dtype=np.float64)
    if times[0] != 0 or times[-1] < 360:
        raise ValueError("The trajectory must cover minute 0 through minute 360")
    return float(np.dot(np.diff(times), (values[:-1] + values[1:]) / 2) / (times[-1] - times[0]))


def seed_metrics(result):
    trajectory = result["trajectory"]
    cpu = final_rows(trajectory, "cpu")
    cuda = final_rows(trajectory, "cuda")
    if [row["time_min"] for row in cpu] != [row["time_min"] for row in cuda]:
        raise ValueError("CPU and CUDA snapshot schedules differ")
    cpu_final, cuda_final = cpu[-1], cuda[-1]
    return {
        "live_count": cuda_final["live_count"] - cpu_final["live_count"],
        "dead_count": cuda_final["dead_count"] - cpu_final["dead_count"],
        "live_count_within_32um": (
            cuda_final["live_count_within_32um"] - cpu_final["live_count_within_32um"]
        ),
        "live_radius_median_um": (
            cuda_final["live_radius_median_um"] - cpu_final["live_radius_median_um"]
        ),
        "time_average_nutrient": integrated_mean(cuda) - integrated_mean(cpu),
    }


def summarize(values, margin, rng):
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    samples = rng.integers(0, n, size=(BOOTSTRAP_REPLICATES, n))
    means = values[samples].mean(axis=1)
    alpha = 1.0 - CONFIDENCE
    return {
        "mean_difference_cuda_minus_cpu": float(values.mean()),
        "median_difference_cuda_minus_cpu": float(np.median(values)),
        "ci_level": CONFIDENCE,
        "ci_lower": float(np.quantile(means, alpha / 2)),
        "ci_upper": float(np.quantile(means, 1 - alpha / 2)),
        "screening_margin": margin,
    }


def analyze(report_path):
    report_path = Path(report_path)
    report = json.loads(report_path.read_text())
    expected = set(EXPECTED_SEEDS)
    observed = {int(seed) for seed in report["ensemble"]}
    if observed != expected:
        raise ValueError(
            f"Expected preregistered seeds {min(expected)}–{max(expected)} exactly, "
            f"observed {sorted(observed)}"
        )
    if report.get("scenario") != "nutrient-depletion-apoptosis":
        raise ValueError("The report does not identify the nutrient-depletion rule scenario")

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    metrics = {name: [] for name in SCREENING_MARGINS}
    for seed in EXPECTED_SEEDS:
        for name, difference in seed_metrics(report["ensemble"][str(seed)]).items():
            metrics[name].append(difference)

    summaries = {name: summarize(values, SCREENING_MARGINS[name], rng) for name, values in metrics.items()}
    screens = {
        name: summary["ci_lower"] > -SCREENING_MARGINS[name]
        and summary["ci_upper"] < SCREENING_MARGINS[name]
        for name, summary in summaries.items()
    }
    return {
        "scenario": report["scenario"],
        "cpu_reference_label": report.get("cpu_reference_label", report["cpu_reference_revision"]),
        "cpu_sha256": report["cpu_sha256"],
        "cuda_sha256": report["cuda_sha256"],
        "paired_seeds": list(EXPECTED_SEEDS),
        "n": len(EXPECTED_SEEDS),
        "confidence_interval": "90% paired-seed percentile bootstrap interval for mean difference",
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "metrics": summaries,
        "screens_within_preregistered_margins": screens,
        "screen_result": "PASS" if all(screens.values()) else "FAIL",
        "interpretation": "Engineering screening result for a synthetic spheroid. It does not establish biological validity or equivalence for other models.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = analyze(args.comparison)
    rendered = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered)
    print(rendered, end="")
