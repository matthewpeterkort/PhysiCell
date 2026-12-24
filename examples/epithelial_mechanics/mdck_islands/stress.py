"""Infer stress from traction using the island geometry and authors' constitutive convention."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from archive import read_yaml
from fields import stresses
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial import Delaunay


def equilibrium(points, loads, iterations):
    # Equal contribution to the torque correction at every node, then
    # remove the mean load. Use row and column midpoint averages.
    def center(x, y):
        _, indices = np.unique(y, return_inverse=True)
        return np.mean(np.bincount(indices, weights=x) / np.bincount(indices))

    x, y = points.T
    lever = points - [center(x, y), center(y, x)]
    tangent = np.c_[-lever[:, 1], lever[:, 0]]
    squared = (tangent**2).sum(axis=1)
    if (squared == 0).any():
        raise ValueError("Torque correction undefined at the origin")
    forces = loads.copy()
    for _ in range(iterations):
        torque_per_node = (forces * tangent).sum() / len(points)
        forces -= torque_per_node * tangent / squared[:, None]
        forces -= forces.mean(axis=0)
    return forces


def pinned_dofs(points):
    # Remove rigid translation and rotation. Vertical at both extremes,
    # horizontal at the right extreme. Points on a vertical line share x.
    x, y = points.T
    def middle(xt):
        nodes = np.flatnonzero(x == xt)
        return nodes[np.argmin(abs(y[nodes] - y[nodes].mean()))]

    left, right = middle(x.min()), middle(x.max())
    return [2*left + 1, 2*right, 2*right + 1]


def elements(points, cfg):
    nodes = Delaunay(points).simplices
    tri = points[nodes]
    delta = np.roll(tri, -1, axis=1) - np.roll(tri, 1, axis=1)
    area2 = (tri[:, :, 0] * delta[:, :, 1]).sum(axis=1)
    keep = area2 >= 1e-6 * np.median(area2)
    nodes, tri, delta, area2 = nodes[keep], tri[keep], delta[keep], area2[keep]
    gradient = np.zeros((len(nodes), 3, 6))
    gradient[:, 0, ::2] = gradient[:, 2, 1::2] = delta[:, :, 1] / area2[:, None]
    gradient[:, 1, 1::2] = gradient[:, 2, ::2] = -delta[:, :, 0] / area2[:, None]
    nu = cfg["layer_poisson"]
    # The shear entry follows compute_stress.m, including its factor of two
    # relative to engineering-shear plane stress.
    elastic = np.array([[1, nu, 0], [nu, 1, 0], [0, 0, 1-nu]]) / (1-nu**2)
    response = elastic @ gradient
    local = (gradient.transpose(0, 2, 1) @ response) * (area2 * cfg["layer_height_um"] / 2)[:, None, None]
    dofs = (nodes[..., None] * 2 + [0, 1]).reshape(-1, 6)
    rows, cols = np.broadcast_arrays(dofs[:, :, None], dofs[:, None, :])
    matrix = coo_matrix((local.ravel(), (rows.ravel(), cols.ravel())), shape=(2*len(points),)*2).tocsc()
    return matrix, response, dofs, tri.mean(axis=1)


def infer(mask, traction, cfg):
    return infer_many(mask, [traction], cfg)[0]


def infer_many(mask, fields, cfg):
    # Follow the authors' island workflow in microns, pN and Pa.
    grid = distance_transform_edt(~mask) <= cfg["stress_dilation_grid"]
    yy, xx = np.nonzero(grid)
    step = cfg["pixel_um"] * cfg["traction_step_px"]
    points = np.c_[xx, yy] * step
    loads = [equilibrium(points, np.c_[f.real[grid], f.imag[grid]], cfg["stress_balance_iterations"])
             for f in fields]
    matrix, response, dofs, centroids = elements(points, cfg)
    # Remove three rigid modes. Constraining the corresponding rows is
    # equivalent to solving with three reaction-force multipliers.
    free = np.ones(2 * len(points), bool)
    free[pinned_dofs(points)] = False
    rhs = -np.stack([f.ravel() for f in loads], axis=1) * step**2
    displacement = np.zeros_like(rhs)
    displacement[free] = spsolve(matrix[free, :][:, free], rhs[free]).reshape(-1, len(fields))
    residual = matrix @ displacement - rhs
    if not np.isfinite(displacement).all() or np.any(
            np.linalg.norm(residual[free], axis=0) > 1e-6 * np.linalg.norm(rhs, axis=0)):
        raise ValueError("Stress force balance failed")
    stress = response @ displacement[dofs]
    y, x = np.indices(mask.shape, dtype=float)
    field = LinearNDInterpolator(centroids, stress, fill_value=0.)(x * step, y * step)
    return field.transpose(3, 2, 0, 1)


def process(path, cfg):
    with np.load(path) as data:
        mask, traction = data["mask"], data["traction"]
    xx, yy, xy = infer(mask, traction, cfg)
    y, x = np.indices(mask.shape, dtype=float)
    values = stresses(xx, yy, xy, x, y, mask, cfg)
    return path.stem, {key: v.tolist() for key, v in values.items()}



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = read_yaml("comparison.yaml")
    paths = sorted(args.folder.glob("*.npz"))
    if not paths:
        raise ValueError("No stress inputs found")
    with ProcessPoolExecutor(args.workers) as pool:
        output = dict(pool.map(partial(process, cfg=cfg), paths))
    args.result.write_text(json.dumps(output, allow_nan=False) + "\n")
    print("Reconstructed stress for", len(output), "frames")


if __name__ == "__main__":
    main()
