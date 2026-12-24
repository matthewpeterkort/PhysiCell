"""Measure the synthetic initial gap covered by projected circular cells."""

import argparse
import csv
from pathlib import Path

import numpy as np
import yaml
from physicell.runner import _read_result
from physicell.snapshot import Snapshot


def measure(snapshot, config):
    x0, x1, y0, y1 = config["field_um"]
    left, right = config["initial_gap_um"]
    step = config["raster_spacing_um"]
    if not (x0 < left < right < x1 and y0 < y1 and step > 0):
        raise ValueError("Invalid field, gap, or raster spacing")
    xs = np.arange(left + step / 2, right, step)
    ys = np.arange(y0 + step / 2, y1, step)
    covered = np.zeros((len(ys), len(xs)), dtype=bool)
    positions = snapshot.cell_column("position")
    radii = np.cbrt(3 * snapshot.cell_column("total_volume") / (4 * np.pi))
    for position, radius in zip(positions, radii, strict=True):
        x, y = position[:2]
        ix = np.flatnonzero(np.abs(xs - x) <= radius)
        iy = np.flatnonzero(np.abs(ys - y) <= radius)
        if len(ix) and len(iy):
            covered[np.ix_(iy, ix)] |= ((xs[ix][None, :] - x)**2 + (ys[iy][:, None] - y)**2 <= radius**2)
    return {"time_min": snapshot.simulation_time, "cells": snapshot.cell_count,
            "centers_in_initial_gap": int(((positions[:, 0] >= left) & (positions[:, 0] < right)).sum()),
            "initial_gap_covered_fraction": float(covered.mean()),
            "initial_gap_uncovered_um2": float((~covered).sum() * step**2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("analysis.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    frames = {}
    for path in _read_result(args.run, None).snapshots:
        snapshot = Snapshot(path)
        frames[snapshot.simulation_time] = measure(snapshot, config)
    rows = [frames[t] for t in sorted(frames)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} frames to {args.output}")


if __name__ == "__main__":
    main()
