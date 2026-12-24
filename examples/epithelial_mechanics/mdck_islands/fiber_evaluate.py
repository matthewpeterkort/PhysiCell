"""Score a locked whole cohort and export separate retrospective reserve errors."""

import argparse
import json
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
from archive import ARMS, ROOT, digest, read_yaml
from compare import arrays, cohort, rmse, score
from fiber_audit import verify
from plot import plot
from profiles import write
from report import table


def check_lock(cache, batch, cfg):
    folder = cache/"inputs"/batch
    source = folder/"manifest.json"
    data = json.loads(source.read_text())
    if data["phase"] != "evaluate" or source.read_bytes() != (cache/batch/"manifest.json").read_bytes():
        raise ValueError("Require a locked evaluation and its matching GPU manifest")
    plan, = [n for n in data["sources"] if n.startswith("calibration/") and n.endswith(".yaml")]
    design = read_yaml(plan)
    if not design.get("locked") or digest(ROOT/plan) != data["sources"][plan]:
        raise ValueError("Parameter lock changed")
    for key, expected in json.loads((ROOT/"results/manifest.json").read_text())["frozen"].items():
        if digest(ROOT/key) != expected:
            raise ValueError("Original S1 criteria changed")
    split = read_yaml("fibers.yaml")
    islands = split["development"]+split["reserved"]
    expected = list(product(ARMS, islands, cfg["seeds"]))
    jobs = list(data["cases"].values())
    observed = [(c["arm"], c["island"], c["seed"]) for c in jobs]
    duration = cfg["interval_min"]*(cfg["expected_images"]-1)
    if (sorted(observed) != sorted(expected) or any(c["time_min"] != duration or c["control"] != "baseline"
            or c["prominence"] != cfg["segmentation"]["prominence_log"] for c in jobs)):
        raise ValueError("Require all eight islands, all seeds and the full measurement window")
    verify(folder)
    return [islands.index(i) for i in split["reserved"]]


def compare(cache, batch, output):
    cfg = read_yaml("comparison.yaml")
    reserve = check_lock(cache, batch, cfg)
    obs, simulated = cohort(cache, batch, cfg)
    rows, separate, seeds = [], [], []
    for family in cfg["metrics"].values():
        for key in family:
            y, x = arrays(obs, simulated, key)
            size = cfg["expected_images"]-int(key in cfg["metrics"]["motion"])
            if x is None or x.shape[3] != size or not np.isfinite(x).all():
                raise ValueError(f"Missing predictions for {key}")
            rows.extend(dict(metric=key, **row) for row in score(y, x))
            # The reserved islands were seen before the calibration phase.
            # A single pair cannot supply its own repeatability estimates.
            a, b = y[:, reserve].mean(1), x[:, reserve].mean((1, 2))
            for label, target, predicted in zip((*ARMS, "contrast"), (*a, a[1]-a[0]), (*b, b[1]-b[0]), strict=True):
                separate.append(dict(metric=key, arm=label, observed=target.mean(), predicted=predicted.mean(),
                                     rmse=rmse(target, predicted)))
            for index, seed in enumerate(cfg["seeds"]):
                seeds.extend(dict(metric=key, seed=seed, **row) for row in score(y, x[:, :, index:index+1]))
    output.mkdir(parents=True, exist_ok=True)
    table(output/"scores.csv", rows)
    table(output/"reserved.csv", separate)
    table(output/"seeds.csv", seeds)
    write(cache, output, ["base01", "dragarea:draginfer/dragarea", batch])
    for residuals, filename in [(False, "curves.png"), (True, "residuals.png")]:
        plot(cache, batch, None, output/filename, overlays=[("dragarea", "draginfer/dragarea", "Earlier sheet")],
             label="Calibrated", residuals=residuals)
    print(dict(Counter(row["status"] for row in rows)))
    for row in rows:
        if row["status"] == "failed":
            print(row["metric"], row["arm"], "RMSE", row["rmse"], "limit", row["limit"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("batch")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    compare(args.cache, args.batch, args.output)
