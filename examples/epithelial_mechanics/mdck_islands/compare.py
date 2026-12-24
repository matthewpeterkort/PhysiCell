"""Apply the frozen descriptive comparisons to complete island cohorts."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from archive import ARMS, read_yaml


def rmse(a, b):
    return np.sqrt(np.mean((a - b) ** 2))


def leave_out(values):
    return (values.sum(axis=0) - values) / (len(values) - 1)


def groups(values):
    low, high = values
    yield low
    yield high
    yield high[:, None] - low[None, :]


def score(observed, simulated):
    """Shapes are (arm, island, time, ...) and (arm, island, seed, time, ...)."""
    if observed.shape[:2] != (2, 4) or not np.isfinite(observed).all():
        raise ValueError("Incomplete reference")
    if simulated is not None:
        if simulated.shape[:2] + simulated.shape[3:] != observed.shape:
            raise ValueError("Incompatible simulation and reference shapes")
        mean = simulated.mean(axis=2)
    else:
        mean = np.full_like(observed, np.nan, dtype=float)
    loo = np.stack([leave_out(a) for a in observed])
    for label, actual, holdouts, prediction in zip((*ARMS, "contrast"), groups(observed), groups(loo),
                                                   groups(mean), strict=True):
        axes = (0, 1) if label == "contrast" else (0,)
        target, estimate = actual.mean(axis=axes), prediction.mean(axis=axes)
        errors = np.sqrt(np.mean((actual - holdouts)**2, axis=tuple(range(len(axes), actual.ndim))))
        limit = np.median(errors)
        difference = rmse(estimate, target)
        if not np.isfinite(difference):
            status = "missing"
        elif not limit > 0:
            status = "unresolved"
        elif difference > limit:
            status = "failed"
        elif label == "contrast" and rmse(target, 0) <= limit:
            status = "unresolved"
        else:
            status = "within scale"
        yield {"arm": label, "observed": target.mean(), "predicted": estimate.mean(), "rmse": difference,
               "limit": limit, "density_resolved": label == "contrast" and rmse(target, 0) > limit, "status": status}


def cohort(cache, batch, cfg, stress=None):
    metrics = cache / "metrics"
    cases = json.loads((cache / batch / "manifest.json").read_text())["cases"]
    measured, modeled = [], []
    for arm in ARMS:
        samples, runs = [], []
        for i in range(1, 5):
            island = f"island{i:02d}"
            with np.load(metrics / "reference" / f"{arm}-{island}.npz") as data:
                samples.append(dict(data))
            seeds = []
            for seed in cfg["seeds"]:
                names = [n for n, c in cases.items() if c["arm"] == arm and c["island"] == island
                         and c["seed"] == seed and c["control"] == "baseline"]
                if len(names) != 1:
                    raise ValueError(f"Need one result per condition for {arm} {island} {seed}")
                with np.load(metrics / batch / f"{names[0]}.npz") as data:
                    seeds.append(dict(data))
                if stress:
                    path = cache / stress / f"{names[0]}.json"
                    values = json.loads(path.read_text())
                    for key in cfg["metrics"]["stress"]:
                        seeds[-1][key] = np.asarray(values[key])
            runs.append(seeds)
        measured.append(samples)
        modeled.append(runs)
    return measured, modeled


def arrays(measured, modeled, key):
    obs = np.array([[x[key] for x in arm] for arm in measured])
    if not all(key in run for arm in modeled for island in arm for run in island):
        return obs, None
    return obs, np.array([[[run[key] for run in island] for island in arm] for arm in modeled])


def main(cache, batch, stress):
    cfg = read_yaml("comparison.yaml")
    measured, modeled = cohort(cache, batch, cfg, stress)
    rows = []
    for family in cfg["metrics"].values():
        for key in family:
            obs, pred = arrays(measured, modeled, key)
            for row in score(obs, pred):
                rows.append({"metric": key, **row})
                print(key, row["arm"], *(f"{row[k]:.4g}" for k in ["observed", "predicted", "rmse", "limit"]),
                      row["status"])
    with (cache / "metrics" / batch / "scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("batch")
    parser.add_argument("--stress", help="Directory of completed stress results under CACHE")
    args = parser.parse_args()
    main(args.cache, args.batch, args.stress)
