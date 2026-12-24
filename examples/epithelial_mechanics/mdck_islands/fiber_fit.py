"""Calibrate the common force unit using development islands only. Keep raw GPU predictions."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from archive import ARMS, read_yaml
from compare import groups, leave_out, rmse
from fiber_audit import verify
from report import table


def estimate_cycle(cache, cycle):
    """Fit the first-order change in detected counts, conditional on opening areas."""
    cfg = read_yaml("comparison.yaml")
    rows = []
    for arm, island in product(ARMS, read_yaml("fibers.yaml")["development"]):
        path = cache/"segments_phase"/arm/island/f"cells_{cfg['segmentation']['prominence_log']}.csv"
        a = np.loadtxt(path, delimiter=",", skiprows=1)[:, 2]
        fraction = np.mean(1/(1+(cycle["half_area_um2"]/a)**cycle["hill"]))
        with np.load(cache/"metrics/reference"/f"{arm}-{island}.npz") as data:
            count = data["count"]
        t = np.arange(len(count))*cfg["interval_min"]
        rows.append(np.stack([t*fraction, count/count[0]-1]))
    x, y = np.hstack(rows)
    return float(x@y/(x@x))


def records(cache, batch):
    dataset = json.loads((cache / batch / "manifest.json").read_text())
    design = read_yaml("fibers.yaml")
    if dataset["phase"] == "evaluate" or any(case["island"] not in design["development"]
            for case in dataset["cases"].values()):
        raise ValueError("Cannot calibrate on reserved islands or an evaluation batch")
    verify(cache/"inputs"/batch)
    by_condition = {}
    for name, case in dataset["cases"].items():
        key = (case["control"], case["arm"], case["island"], case["seed"])
        if key in by_condition:
            raise ValueError(f"Ambiguous condition {key}")
        with np.load(cache/"metrics"/batch/f"{name}.npz") as data:
            by_condition[key] = dict(data)
    ref = {}
    for arm, island in product(ARMS, design["development"]):
        with np.load(cache/"metrics/reference"/f"{arm}-{island}.npz") as data:
            ref[arm, island] = dict(data)
    return ref, by_condition


def components(ref, pred, control):
    cfg = read_yaml("comparison.yaml")
    training = read_yaml("fibers.yaml")["development"]
    islands = sorted({i for _, _, i, _ in pred})
    seeds = sorted({s for _, _, _, s in pred})
    for family, metrics in cfg["metrics"].items():
        for key in metrics:
            estimates = np.array([[[pred[control, a, i, s][key] for s in seeds] for i in islands] for a in ARMS])
            steps = estimates.shape[3]
            if not np.isfinite(estimates).all():
                raise ValueError(f"Nonfinite predictions {key}")
            sample = np.array([[ref[a, i][key][:steps] for i in islands] for a in ARMS])
            full = np.array([[ref[a, i][key][:steps] for i in training] for a in ARMS])
            loo = np.stack([leave_out(g) for g in full])
            for label, actual, holdout, target, forecast in zip(("low", "high", "contrast"), groups(full),
                    groups(loo), groups(sample), groups(estimates.mean(2)), strict=True):
                rank = 2 if label == "contrast" else 1
                differences = (actual-holdout).reshape(-1, int(np.prod(actual.shape[rank:])))
                limit = np.median(np.sqrt(np.mean(differences**2, axis=1)))
                if not np.isfinite(limit) or limit <= 0:
                    raise ValueError(f"No development scale for {key}")
                average = tuple(range(rank))
                yield family, key, label, target.mean(axis=average), forecast.mean(axis=average), limit


def analyze(cache, batch, destination):
    ref, predicted = records(cache, batch)
    details, summary = [], []
    for control in sorted({key[0] for key in predicted}):
        values = list(components(ref, predicted, control))
        # Stress inversion is linear. RMS magnitude and shear are homogeneous
        # for a positive common scale. These estimates only suggest new inputs.
        scalable = {"traction", "stress"}
        terms = [(x/limit, y/limit) for family, _, _, y, x, limit in values if family in scalable]
        s = sum(np.mean(x*y) for x, y in terms)/sum(np.mean(x*x) for x, _ in terms)
        if not np.isfinite(s) or s <= 0:
            raise ValueError("Nonpositive force scale")
        losses = {}
        for family, key, label, y, x, limit in values:
            adjusted = x*s if family in scalable else x
            losses.setdefault(family, []).append((rmse(adjusted, y)/limit)**2)
            details.append(dict(batch=batch, variant=control, arm=label, metric=key,
                                observed=y.mean(), gpu=x.mean(), rmse=rmse(x, y), train_scale=limit,
                                multiplier=s if family in scalable else 1, projected_rmse=rmse(adjusted, y)))
        row = dict(batch=batch, variant=control, multiplier=s,
                   score=np.sqrt(np.mean([v for a in losses.values() for v in a])))
        row.update({key: np.sqrt(np.mean(v)) for key, v in losses.items()})
        summary.append(row)
        print(control, *(f"{row[k]:.3f}" for k in ("multiplier", "score", "geometry", "motion", "traction", "stress")))
    table(destination/f"{batch}-fit.csv", summary)
    table(destination/f"{batch}-metrics.csv", details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("batch")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    analyze(args.cache, args.batch, args.output)
