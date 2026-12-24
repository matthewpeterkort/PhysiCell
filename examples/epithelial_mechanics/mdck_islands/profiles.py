"""Keep the original predictions and all updated residuals on the measured sampling axes."""

import argparse
from pathlib import Path

import numpy as np
from archive import ARMS, read_yaml
from compare import arrays, cohort, rmse, score
from report import table


def views(data):
    low, high = data.mean(axis=1)
    return low, high, high-low


def coordinates(key, values, cfg):
    t = np.arange(len(values))*cfg["interval_min"]
    if len(t) == cfg["expected_images"]-1:
        t = t + cfg["interval_min"]/2
    for row, sample in enumerate(values):
        for index, value in enumerate(np.atleast_1d(sample)):
            bounds = {}
            if np.ndim(sample):
                bins = cfg["separation_um" if key == "velocity_correlation" else "r_over_equivalent_radius"]
                bounds = dict(bin_index=index, left=bins[index], right=bins[index+1])
            yield row, index, dict(time_min=t[row], metric=key, **bounds, observed=value)


def write(cache, output, specifications):
    cfg = read_yaml("comparison.yaml")
    groups = {}
    for spec in specifications:
        name, _, stress = spec.partition(":")
        measured, groups[name] = cohort(cache, name, cfg, stress or None)
    curves, sensitivity, island_rows = [], [], []
    for keys in cfg["metrics"].values():
        for key in keys:
            predictions = {}
            for batch, modeled in groups.items():
                observed, modeled = arrays(measured, modeled, key)
                if modeled is None:
                    continue
                mean = modeled.mean(axis=2)
                predictions[batch] = views(mean)
                for i, verdict in enumerate(score(observed, modeled)):
                    target = views(observed)[i]
                    single = views(modeled)[i]
                    per_seed = [rmse(values, target) for values in single]
                    pooled = predictions[batch][i]
                    # Delete one whole island in the same arm of data and
                    # prediction. For a contrast delete one from each arm.
                    delta = mean-observed
                    reduced = (delta.sum(axis=1, keepdims=True)-delta)/(delta.shape[1]-1)
                    if i < 2:
                        errors = [rmse(v, 0) for v in reduced[i]]
                    else:
                        errors = [rmse(high-low, 0) for high in reduced[1] for low in reduced[0]]
                    sensitivity.append(dict(batch=batch, metric=key, **verdict,
                                            single_seed_min_rmse=min(per_seed), single_seed_max_rmse=max(per_seed),
                                            seed_spread_rms=rmse(single, pooled),
                                            holdout_min_rmse=min(errors), holdout_max_rmse=max(errors),
                                            same_sign_fraction=np.mean(np.sign(target) == np.sign(pooled))))
                for arm, x, y in zip(ARMS, observed, mean, strict=True):
                    for island, (actual, prediction) in enumerate(zip(x, y, strict=True), start=1):
                        island_rows.append(dict(batch=batch, metric=key, arm=arm, island=f"island{island:02d}",
                                                observed_mean=actual.mean(), predicted_mean=prediction.mean(),
                                                rmse=rmse(prediction, actual)))
            for i, (arm, target) in enumerate(zip((*ARMS, "contrast"), views(observed), strict=True)):
                for t, b, coord in coordinates(key, target, cfg):
                    row = dict(arm=arm, **coord)
                    for batch, pred in predictions.items():
                        value = np.atleast_1d(pred[i][t])[b]
                        row[batch] = value
                        row[batch + "_residual"] = value - coord["observed"]
                    curves.append(row)
    output.mkdir(parents=True, exist_ok=True)
    table(output / "profiles.csv", curves)
    table(output / "sensitivity.csv", sensitivity)
    table(output / "islands.csv", island_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("cohorts", nargs="+")
    args = parser.parse_args()
    write(args.cache, args.output, args.cohorts)
