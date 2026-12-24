"""Necessary force budgets for matching the measured map at fixed cell resultants."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import tifffile as tf
import yaml
from archive import ARMS, read_yaml
from fields import center_axes, sample_mask
from measure import read_frames, read_grid
from report import table
from scipy.ndimage import maximum_filter, minimum_filter
from traction import remaining_load, smooth_field, substrate_resultant, traction_field


def projection_limit(weight, grid_positions, reach_steps, budget, cfg):
    """Upper bound on the work against weight for any locally balanced load.

    All grid vertices touched by a site in a cell's support disk lie within
    ceil(reach + 1/2) nodes per axis of its nearest grid node. Bilinear weights
    form a convex combination. Subtracting a constant vector per cell changes
    no work for a balanced load. Use either zero or the center of the enclosing
    rectangle of smoothed probe vectors, taking the smaller certified radius.
    """
    width = int(np.ceil(reach_steps + .5))
    pad = width + cfg["traction_window_px"] // cfg["traction_step_px"] + cfg["bead_smoothing_grid"]
    if cfg["bead_smoothing_grid"] % 2 != 1:
        raise ValueError("Symmetric bead smoother required")
    probe = smooth_field(np.pad(weight, pad), cfg)
    nearest = np.rint(grid_positions).astype(int) + pad
    cols, rows = np.clip(nearest, 0, np.asarray(probe.shape[::-1])-1).T

    def maxima(v):
        return maximum_filter(v, 2*width+1, mode="constant")[rows, cols]

    def span(v):
        return maxima(v) - minimum_filter(v, 2*width+1, mode="constant")[rows, cols]

    radius = np.minimum(maxima(abs(probe)), np.hypot(span(probe.real), span(probe.imag))/2)
    return np.dot(budget, radius)


def check(frame, settings, measured, x, y, mask, cfg):
    p = frame.cell_column("position")[:, :2].astype(float)
    radius = np.sqrt(frame.cell_column("plate_area_um2").astype(float)/np.pi)
    force = substrate_resultant(p, radius, frame.cell_column("sheet_elastic_force_pN").astype(float), settings, frame)
    current = traction_field(p, force, x, y, cfg)
    pitch = cfg["pixel_um"] * cfg["traction_step_px"]
    grid = (p - np.array([x[0, 0], y[0, 0]])*cfg["pixel_um"])/pitch
    budget = remaining_load(frame, settings).ravel()
    reach = settings["finite_voronoi"]["radius_um"]/pitch
    if (budget < 0).any() or not np.isfinite(budget).all():
        raise ValueError("Invalid available load")

    # Measured directions enter the audit only. Every simulated force is fixed.
    residual = np.where(mask, measured - current, 0)
    weight = np.divide(residual, abs(residual), out=np.zeros_like(residual), where=abs(residual)>0)
    maximum = projection_limit(weight, grid, reach, budget, cfg)
    area = mask.sum()*pitch**2
    required = abs(residual).sum()*pitch**2
    # This second probe uses only geometry and bounds the scored outer bin.
    dx, dy = center_axes(x, y, mask)
    r = np.hypot(dx, dy)
    reference = cfg["traction_step_px"] * np.sqrt(mask.sum()/np.pi)
    outer = mask & (r >= cfg["r_over_equivalent_radius"][-2]*reference)
    radial = np.divide(dx+1j*dy, r, out=np.zeros_like(residual), where=outer)
    inward = projection_limit(-radial, grid, reach, budget, cfg)/(outer.sum()*pitch**2)
    measured_edge = (radial[outer].conj()*measured[outer]).real.mean()
    edge = (radial[outer].conj()*current[outer]).real.mean()
    return dict(time_min=frame.simulation_time, available_pa=budget.sum()/area, necessary_pa=required/area,
                maximum_projection_pa=maximum/area, minimum_map_error_pa=max(0., required-maximum)/area,
                measured_edge_pa=measured_edge, predicted_edge_pa=edge, minimum_edge_pa=edge-inward,
                maximum_edge_pa=edge+inward, minimum_edge_error_pa=max(0., abs(edge-measured_edge)-inward))


def audit(cache, batch, output, seed):
    cfg = {**read_yaml("comparison.yaml"), **read_yaml("measurement.yaml")}
    cases = json.loads((cache / batch / "manifest.json").read_text())["cases"]
    records = []
    summary = []
    for arm in ARMS:
        for path in sorted((cache / "data" / arm).glob("island*")):
            name, = [n for n, c in cases.items() if (c["arm"], c["island"], c["seed"], c["control"])
                     == (arm, path.name, seed, "baseline")]
            settings = yaml.load((cache / "inputs" / batch / f"{name}.yaml").read_text(), Loader=yaml.CSafeLoader)
            x, y, tr = read_grid(path, "traction", cfg)
            measured = np.moveaxis(tr["tx"] + 1j*tr["ty"], -1, 0)
            masks = tf.imread(path / "domain.tif") > 0
            rows = []
            for frame, field, mask in zip(read_frames(cache/batch/name, cfg), measured, masks, strict=True):
                result = check(frame, settings, field, x, y, sample_mask(mask, x, y), cfg)
                rows.append(dict(arm=arm, island=path.name, seed=seed, **result))
            with np.load(cache/"metrics"/batch/f"{name}.npz") as old:
                np.testing.assert_allclose([r["predicted_edge_pa"] for r in rows],
                                           old["radial_traction_pa"][:, -1], atol=1e-8)
            records.extend(rows)
            stats = {k: np.mean([r[k] for r in rows]) for k in result if k != "time_min"}
            summary.append(dict(arm=arm, island=path.name, seed=seed, frames=len(rows),
                                raw_shortfall=sum(r["necessary_pa"] > r["available_pa"] for r in rows),
                                map_shortfall=sum(r["minimum_map_error_pa"] > 1e-8 for r in rows),
                                edge_shortfall=sum(r["minimum_edge_error_pa"] > 1e-8 for r in rows), **stats))
            print(arm, path.name, summary[-1]["map_shortfall"], summary[-1]["edge_shortfall"],
                  round(stats["minimum_map_error_pa"], 2), flush=True)
    table(cache / "metrics" / batch / f"budget-{seed}.csv", records)
    table(output / f"{batch}-budget-{seed}.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("batch")
    parser.add_argument("output", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    start = time.monotonic()
    audit(args.cache, args.batch, args.output, args.seed)
    print(f"Elapsed: {time.monotonic()-start:.1f}s")
