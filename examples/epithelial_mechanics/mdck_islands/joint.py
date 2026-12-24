"""Check force and motion on common locations, masks and interval midpoints."""

import argparse
from pathlib import Path

import numpy as np
import yaml
from archive import ARMS, read_yaml
from fields import corrected_velocity, sample_mask, window_velocity
from measure import grid_support, read_frames, read_grid
from scipy.ndimage import map_coordinates
from traction import substrate_resultant, traction_field


def alignment(a, b, valid):
    x, y = a[valid], b[valid]
    return (x.conj() * y).real.sum() / np.sqrt((abs(x)**2).sum() * (abs(y)**2).sum())


def compare(traction, velocity, cfg, grid, force_grid):
    x, y, _, masks = grid
    xt, yt = force_grid
    coords = np.array([y-yt[0, 0], x-xt[0, 0]]) / cfg["traction_step_px"]
    mapped = [map_coordinates(f, coords, order=1, mode="constant", cval=np.nan) for f in traction]
    rows = []
    for k in range(len(velocity) - 1):
        v, w = velocity[k:k+2]
        t, u = mapped[k:k+2]
        valid = (sample_mask(masks[k], x, y) & sample_mask(masks[k+1], x, y)
                 & np.isfinite(t) & np.isfinite(u) & np.isfinite(v) & np.isfinite(w))
        rows.append([alignment(v, (t+u)/2, valid), alignment(v, w, valid), alignment(t, u, valid),
                     valid.sum()])
    return np.array(rows)


def measured(cfg, grid, force_grid, force):
    x, y, data, masks = grid
    velocity = [corrected_velocity(data["u"][..., k] + 1j*data["v"][..., k],
                                    sample_mask(masks[k], x, y), cfg)[0] for k in range(len(masks)-1)]
    traction = np.moveaxis(force["tx"] + 1j*force["ty"], -1, 0)
    return compare(traction, velocity, cfg, grid, force_grid)


def modeled(cache, batch, name, cfg, grid, force_grid):
    path = cache / "inputs" / batch / f"{name}.yaml"
    settings = yaml.load(path.read_text(), Loader=yaml.CSafeLoader)
    x, y, _, _ = grid
    traction = []
    velocity = []
    before = None
    for frame in read_frames(cache / batch / name, cfg):
        order = np.argsort(frame.cell_column("ID"))
        pos = frame.cell_column("position")[order, :2].astype(float)
        radius = np.sqrt(frame.cell_column("plate_area_um2")[order].astype(float) / np.pi)
        elastic = frame.cell_column("sheet_elastic_force_pN")[order].astype(float)
        force = substrate_resultant(pos, radius, elastic, settings, frame, order)
        traction.append(traction_field(pos, force, *force_grid, cfg))
        if before is not None:
            velocity.append(window_velocity(before, pos-before, x, y, cfg))
        before = pos
    return compare(traction, velocity, cfg, grid, force_grid)


def main(cache, batches):
    cfg = {**read_yaml("comparison.yaml"), **read_yaml("measurement.yaml")}
    for arm in ARMS:
        for path in sorted((cache / "data" / arm).glob("island*")):
            grid = grid_support(path, cfg)
            x, y, data = read_grid(path, "traction", cfg)
            for batch in ["reference", *batches]:
                stem = f"{arm}-{path.name}"
                if batch == "reference":
                    values = measured(cfg, grid, (x, y), data)
                else:
                    key = f"{stem}-baseline-{cfg['seeds'][0]}-{cfg['segmentation']['prominence_log']}"
                    values = modeled(cache, batch, key, cfg, grid, (x, y))
                dest = cache / "metrics" / batch / f"{stem}-joint.csv"
                np.savetxt(dest, values, delimiter=",", header="motion_traction,motion_lag,traction_lag,n", comments="")
                print(batch, stem, values[:, :3].mean(axis=0).round(3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("batches", nargs="+")
    args = parser.parse_args()
    main(args.cache, args.batches)
