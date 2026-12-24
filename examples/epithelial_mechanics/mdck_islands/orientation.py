"""Test the alignment of phase-image long axes with subsequent interval motion."""

import argparse
from pathlib import Path

import numpy as np
import tifffile as tf
from archive import ARMS, read_yaml
from fields import corrected_velocity, sample_mask
from measure import grid_support
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from segment import segment


def moments(labels):
    y, x = np.nonzero(labels)
    idx = labels[y, x]
    count = np.bincount(idx)[1:]
    z = (x + 1j*y).astype(complex)
    mean = (np.bincount(idx, weights=x)[1:] + 1j*np.bincount(idx, weights=y)[1:]) / count
    local = z - mean[idx-1]
    q = local**2
    moment = np.bincount(idx, weights=q.real)[1:] + 1j*np.bincount(idx, weights=q.imag)[1:]
    return moment / np.bincount(idx, weights=abs(q))[1:]


def orientation(path, cfg):
    x, y, dic, masks = grid_support(path, cfg)
    image = tf.imread(path / f"c2_{path.name}.tif", key=0)
    cells, labels, slices = segment(image, masks[0], cfg, cfg["segmentation"]["prominence_log"])
    q = moments(labels)
    unit = np.divide(q, abs(q), out=np.zeros_like(q), where=abs(q)>0)
    grid = (cells[:, :2] / cfg["pixel_um"] - [x[0, 0], y[0, 0]]) / cfg["motion_step_px"]
    mask = sample_mask(masks[0], x, y)
    velocity, _ = corrected_velocity(dic["u"][..., 0] + 1j * dic["v"][..., 0], mask, cfg)
    v = map_coordinates(velocity, grid[:, ::-1].T, order=1, mode="nearest")
    moving = abs(v) > 0
    alignment = (unit[moving].conj() * (v[moving]/abs(v[moving]))**2).real
    i, j = cKDTree(cells[:, :2]).query_pairs(cfg["separation_um"][2], output_type="ndarray").T
    neighbors = np.linalg.norm(cells[i, :2] - cells[j, :2], axis=1) >= cfg["separation_um"][1]
    correlation = (unit[i].conj() * unit[j]).real[neighbors]
    block = cfg["segmentation"]["block_px"]
    origin = np.array([s.start for s in slices])
    ypix, xpix = np.indices(labels.shape)
    sample = (np.c_[ypix.ravel(), xpix.ravel()] * block + origin + (block + 1) / 2) * cfg["pixel_um"]
    r, closest = cKDTree(cells[:, :2]).query(sample[:, ::-1])
    projected = np.where(r <= read_yaml("sheet.yaml")["finite_voronoi"]["radius_um"], closest + 1, 0)
    predicted = moments(projected.reshape(labels.shape))
    return [len(cells), abs(q).mean(), correlation.mean(), alignment.mean(), np.mean(alignment>0),
            abs(predicted).mean()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    cfg = read_yaml("comparison.yaml")
    for arm in ARMS:
        for path in sorted((args.cache / "data" / arm).glob("island*")):
            values = orientation(path, cfg)
            print(arm, path.name, np.round(values, 3), flush=True)
            np.savetxt(args.cache / "metrics" / "reference" / f"{arm}-{path.name}-orientation.csv", [values],
                       delimiter=",", header="count,anisotropy,neighbor_correlation,motion_alignment,within_45,projected",
                       comments="")
