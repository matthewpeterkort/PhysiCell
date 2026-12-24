"""Audit which high-minus-low contrasts can be resolved from the eight measurements."""

import argparse
from pathlib import Path

import numpy as np
from archive import ARMS, read_yaml
from compare import leave_out, rmse, score
from report import table


def resolution(values):
    low, high = values
    target = high.mean(0) - low.mean(0)
    contrast = high[:, None] - low[None, :]
    retained = leave_out(high)[:, None] - leave_out(low)[None, :]
    error = np.sqrt(np.mean((contrast - retained)**2, axis=tuple(range(2, contrast.ndim))))
    limit = np.median(error)
    distance = rmse(target, 0)
    # Exercise the same scoring logic with a density-blind control.
    blind = np.broadcast_to(values.mean(axis=(0, 1)), values.shape)[:, :, None]
    contrast_row = list(score(values, blind))[-1]
    np.testing.assert_allclose([contrast_row["rmse"], contrast_row["limit"]], [distance, limit])
    if contrast_row["density_resolved"] != (distance > limit):
        raise ValueError("Contrast resolution is inconsistent")
    return dict(mean_high_minus_low=target.mean(), contrast_rms=distance,
                median_holdout_rmse=limit, minimum_holdout_rmse=error.min(),
                maximum_holdout_rmse=error.max(), pairs=len(error.ravel()),
                zero_contrast=contrast_row["status"], resolved=bool(distance > limit))


def main(cache, output):
    cfg = read_yaml("comparison.yaml")
    rows = []
    for keys in cfg["metrics"].values():
        for key in keys:
            values = []
            for arm in ARMS:
                samples = []
                for i in range(1, 5):
                    with np.load(cache / "metrics/reference" / f"{arm}-island{i:02d}.npz") as data:
                        samples.append(data[key])
                values.append(samples)
            result = resolution(np.asarray(values))
            rows.append(dict(metric=key, **result))
            print(key, round(result["contrast_rms"], 4), round(result["median_holdout_rmse"], 4),
                  "resolved" if result["resolved"] else "unresolved")
    table(output / "contrast-resolution.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.cache, args.output)
