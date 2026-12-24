"""Compare inferred stress to measured fields and report both pole controls."""

import argparse
import json
from pathlib import Path

import numpy as np
from archive import ARMS, read_yaml
from compare import score
from report import table


def evaluate(cache, batch, diagnostic, output, isolated=False):
    cfg = read_yaml("comparison.yaml")
    keys = cfg["metrics"]["traction"] + cfg["metrics"]["stress"]
    cases = json.loads((cache / batch / "manifest.json").read_text())["cases"]
    actual, check = [], []
    modes = ["ring", "polar"]
    if isolated:
        modes.extend(["isolated_ring", "isolated_polar"])
    controls = {mode: [] for mode in modes}
    for arm in ARMS:
        samples, predictions = [], []
        for i in range(1, 5):
            island = f"island{i:02d}"
            with np.load(cache / "metrics" / "reference" / f"{arm}-{island}.npz") as data:
                samples.append({k: data[k] for k in keys})
            runs = []
            for seed in cfg["seeds"]:
                name, = [n for n, c in cases.items() if (c["arm"], c["island"], c["seed"]) == (arm, island, seed)]
                values = json.loads((cache / diagnostic / f"{name}.json").read_text())
                if seed == cfg["seeds"][0]:
                    for k in keys:
                        delta = np.asarray(values["measured"][k]) - samples[-1][k]
                        check.append(dict(arm=arm, island=island, metric=k, n_frames=delta.shape[0],
                                          rmse_pa=float(np.sqrt(np.mean(delta**2))), max_abs_pa=float(abs(delta).max())))
                runs.append(values)
            predictions.append(runs)
        actual.append(samples)
        for mode in modes:
            controls[mode].append([[case[mode] for case in group] for group in predictions])
    output.mkdir(exist_ok=True, parents=True)
    table(output / "reconstruction.csv", check)
    results = []
    for key in keys:
        observed = np.array([[item[key] for item in group] for group in actual])
        for mode in modes:
            simulated = np.array([[[case[key] for case in group] for group in arm] for arm in controls[mode]])
            for result in score(observed, simulated):
                results.append(dict(mode=mode, metric=key, **result))
    table(output / "load-controls.csv", results)
    for k in keys:
        print(k, "max reconstruction error", max(row["max_abs_pa"] for row in check if row["metric"] == k))
        for row in results:
            if row["metric"] == k and row["arm"] != "contrast":
                print(row["mode"], row["arm"], round(row["observed"], 2), round(row["predicted"], 2), row["status"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("batch")
    parser.add_argument("diagnostic")
    parser.add_argument("output", type=Path)
    parser.add_argument("--isolated-control", action="store_true")
    args = parser.parse_args()
    evaluate(args.cache, args.batch, args.diagnostic, args.output, args.isolated_control)
