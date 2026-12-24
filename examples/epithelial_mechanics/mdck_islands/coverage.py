"""Measure spill beyond the first image mask without imposing it on later frames."""

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile as tf
import yaml
from archive import ARMS, read_yaml
from measure import read_frames
from scipy.spatial import cKDTree


def coverage(position, reach, mask, pixel_um, stride):
    # Raster points outside the first shape are retained. Project disjoint
    # Voronoi cells by their nearest-center distance, including exposed arcs.
    y, x = np.mgrid[:mask.shape[0]:stride, :mask.shape[1]:stride]
    coords = (np.c_[x.ravel(), y.ravel()]+1)*pixel_um
    dist, _ = cKDTree(position).query(coords, distance_upper_bound=reach)
    occupied = np.isfinite(dist).reshape(x.shape)
    target = mask[y, x]
    return np.sum(occupied & ~target)/np.sum(occupied), np.sum(occupied & target)/np.sum(target)


def main(cache, batch, stride):
    cfg = read_yaml("comparison.yaml")
    cases = json.loads((cache / batch / "manifest.json").read_text())["cases"]
    for arm in ARMS:
        for name, case in cases.items():
            if case["arm"] != arm or case["island"] != "island01" or case["seed"] != cfg["seeds"][0]:
                continue
            if case["control"] not in ("baseline", "edge"):
                continue
            source = cache / "inputs" / batch / f"{name}.yaml"
            setting = yaml.load(source.read_text(), Loader=yaml.CSafeLoader)
            reach = setting["finite_voronoi"]["radius_um"]
            mask = tf.imread(cache / "data" / arm / case["island"] / "domain.tif", key=0) > 0
            frames = list(read_frames(cache / batch / name, cfg))
            rows = []
            for frame in (frames[0], frames[-1]):
                points = frame.cell_column("position")[:, :2].astype(float)
                spill, retained = coverage(points, reach, mask, cfg["pixel_um"], stride)
                rows.append([frame.simulation_time, spill, retained])
            print(batch, name, "outside and covered fractions", np.round(rows, 4), flush=True)
            np.savetxt(cache / "metrics" / batch / f"{name}-coverage-{stride}.csv", rows, delimiter=",",
                       header="time_min,fraction_outside,fraction_initial_covered", comments="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("batches", nargs="+")
    parser.add_argument("--stride", type=int, required=True)
    args = parser.parse_args()
    for batch in args.batches:
        main(args.cache, batch, args.stride)
