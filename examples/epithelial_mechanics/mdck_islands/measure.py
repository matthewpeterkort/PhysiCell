"""Measure all measured or simulated islands on the authors' grids."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import tifffile as tf
import yaml
from archive import ARMS, read_yaml
from fields import (
    corrected_velocity,
    disk_union,
    forces,
    geometry,
    motion,
    sample_mask,
    stresses,
    window_velocity,
)
from physicell.runner import _read_result
from physicell.snapshot import Snapshot
from scipy.io import loadmat
from traction import substrate_resultant, traction_field


def read_grid(path, prefix, cfg):
    name = "cell_displacements.mat" if prefix == "motion" else "tract_results.mat"
    data = loadmat(path / name)
    x, y = data["x"].astype(float), data["y"].astype(float)
    if data["w0"].item() != cfg[f"{prefix}_window_px"] or data["d0"].item() != cfg[f"{prefix}_step_px"]:
        raise ValueError(f"Unexpected grid in {path / name}")
    if not (np.all(np.diff(x, axis=1) == data["d0"]) and np.all(np.diff(y, axis=0) == data["d0"])
            and np.all(x == x[0]) and np.all(y == y[:, :1])):
        raise ValueError("Expected regular image grids")
    return x, y, data


def grid_support(path, cfg):
    x, y, data = read_grid(path, "motion", cfg)
    masks = tf.imread(path / "domain.tif") > 0
    return x, y, data, masks


def collect(output, values):
    for key, val in values.items():
        output[key].append(val)


def reference(path, segments, cfg, grid):
    x, y, displacement, masks = grid
    xt, yt, traction = read_grid(path, "traction", cfg)
    stress = loadmat(path / "stress_results.mat")
    if not (np.array_equal(xt, stress["x"]) and np.array_equal(yt, stress["y"])):
        raise ValueError("Mismatched force and stress grids")
    n = len(masks)
    if n != cfg["expected_images"] or displacement["u"].shape[2] != n-1 or traction["tx"].shape[2] != n:
        raise ValueError("Mismatched acquisition times")
    result = defaultdict(list)
    for k, frame in enumerate(masks):
        if k < n - 1:
            mask = sample_mask(frame, x, y)
            delta = displacement["u"][..., k] + 1j * displacement["v"][..., k]
            velocity, drift = corrected_velocity(delta, mask, cfg)
            collect(result, motion(velocity, x, y, mask, cfg))
            result["drift_um_min"].append([drift.real, drift.imag])
        tm = sample_mask(frame, xt, yt)
        t = traction["tx"][..., k] + 1j * traction["ty"][..., k]
        collect(result, forces(t, xt, yt, tm, cfg))
        collect(result, stresses(stress["Sxx"][..., k], stress["Syy"][..., k], stress["Sxy"][..., k],
                                  xt, yt, tm, cfg))
    ts, count, area, _ = np.loadtxt(segments / "counts.csv", skiprows=1, delimiter=",").T
    if not np.array_equal(ts, np.arange(n) * cfg["interval_min"]):
        raise ValueError("Segmentation does not match the time grid")
    result.update(geometry(count, area))
    return result


def read_frames(run, cfg):
    files = _read_result(run, None).snapshots
    frames = [Snapshot(p) for p in files]
    for t in np.arange(cfg["expected_images"]) * cfg["interval_min"]:
        candidates = [s for s in frames if abs(s.simulation_time - t) < 1e-5]
        if not candidates:
            raise ValueError(f"Missing {t} min in {run}")
        yield candidates[0]


def prediction(run, cfg, grid, raster_scale=1.0, traction_grid=None, stress_input=None, settings=None):
    x, y, _, masks = grid
    result = defaultdict(list)
    counts, areas = [], []
    before = before_ids = None
    for k, snapshot in enumerate(read_frames(run, cfg)):
        ids = snapshot.cell_column("ID")
        position = snapshot.cell_column("position")[:, :2].astype(float)
        a = snapshot.cell_column("plate_area_um2").astype(float)
        load = snapshot.cell_column("plate_traction_pN")
        if not np.isfinite(position).all() or not np.all(a > 0) or len(np.unique(ids)) != len(ids):
            raise ValueError(f"Invalid cell records at {snapshot.path}")
        counts.append(len(ids))
        if traction_grid is None:
            areas.append(disk_union(position, a, cfg["pixel_um"] * raster_scale))
        else:
            sheet = snapshot.cell_column("sheet_area_um2").astype(float)
            perim = snapshot.cell_column("sheet_perimeter_um").astype(float)
            force = snapshot.cell_column("sheet_elastic_force_pN").astype(float)
            if (sheet <= 0).any():
                raise ValueError(f"Sheet lost cells at {snapshot.path}")
            areas.append(sheet.sum())
            result["mean_shape_index"].append(np.mean(perim / np.sqrt(sheet)))
            result["free_length_um"].append(snapshot.cell_column("sheet_free_edge_um").sum(dtype=float))
            result["mean_degree"].append(snapshot.cell_column("sheet_neighbors").mean())
            magnitude = np.linalg.norm(force, axis=1)
            result["force_percentiles_pN"].append(np.percentile(magnitude, [50, 95, 99, 100]))
            result["force_imbalance"].append(np.linalg.norm(force.sum(0)) / max(1., magnitude.sum()))
            if "well_fluid" not in settings:
                force = substrate_resultant(position, np.sqrt(a / np.pi), force, settings, snapshot)
                xt, yt = traction_grid
                audit = {}
                traction = traction_field(position, force, xt, yt, cfg, audit=audit)
                collect(result, audit)
                tm = sample_mask(masks[k], xt, yt)
                collect(result, forces(traction, xt, yt, tm, cfg))
                if stress_input is not None:
                    np.savez_compressed(stress_input / f"{run.name}_{k:02d}.npz", mask=tm, traction=traction)
        result["footprint_sum_um2"].append(a.sum())
        result["mean_scalar_load_pN"].append(load.mean())
        if settings and "coating_disk" in settings.get("plate_surface", {}):
            disk = settings["plate_surface"]["coating_disk"]
            center = [disk["center_x_um"], disk["center_y_um"]]
            distance = np.linalg.norm(position - center, axis=1)
            covered = snapshot.cell_column("plate_coated_fraction").ravel()
            if not ((covered >= 0) & (covered <= 1)).all():
                raise ValueError("Invalid plate coverage")
            result["outside_pattern_fraction"].append(np.mean(distance > disk["radius_um"]))
            result["uncoated_area_fraction"].append(np.average(1-covered, weights=a))
            result["attached_fraction"].append(snapshot.cell_column("plate_attached").mean())
            result["unsupported_load_pN"].append(load[covered == 0].sum())
        result["volume_sum_um3"].append(snapshot.cell_column("total_volume").sum(dtype=float))
        if k:
            _, i, j = np.intersect1d(before_ids, ids, return_indices=True)
            delta = position[j] - before[i]
            mask = sample_mask(masks[k-1], x, y)
            vel = window_velocity(before[i], delta, x, y, cfg)
            collect(result, motion(vel, x, y, mask, cfg))
            result["paired_ids"].append(len(i))
            result["cell_speed_rms_um_min"].append(np.mean((delta**2).sum(axis=1))**.5 / cfg["interval_min"])
        before_ids, before = ids, position
    result.update(geometry(np.array(counts), np.array(areas)))
    return result


def measure(cache, batch, scale, export=False):
    cfg = {**read_yaml("comparison.yaml"), **read_yaml("measurement.yaml")}
    stress_input = cache / "stress-input" / batch if export else None
    if stress_input:
        stress_input.mkdir(exist_ok=True, parents=True)
    dest = cache / "metrics" / (batch if scale == 1 else f"{batch}-raster{scale}")
    dest.mkdir(parents=True, exist_ok=True)
    cases = {} if batch == "reference" else json.loads((cache / batch / "manifest.json").read_text())["cases"]
    for arm in ARMS:
        for path in sorted((cache / "data" / arm).glob("island*")):
            names = [n for n, c in cases.items() if (c["arm"], c["island"]) == (arm, path.name)]
            if batch == "reference":
                grid = grid_support(path, cfg)
                result = reference(path, cache / "segments" / arm / path.name, cfg, grid)
                np.savez(dest / f"{arm}-{path.name}.npz", **result)
            elif names:
                grid = grid_support(path, cfg)
                traction_grid = None
                for name in names:
                    source = cache / "inputs" / batch / f"{name}.yaml"
                    settings = yaml.load(source.read_text(), Loader=yaml.CSafeLoader)
                    if "finite_voronoi" in settings and traction_grid is None:
                        traction_grid = read_grid(path, "traction", cfg)[:2]
                    try:
                        result = prediction(cache / batch / name, cfg, grid, scale, traction_grid, stress_input, settings)
                    except ValueError as error:
                        (dest / f"{name}.failed").write_text(str(error) + "\n")
                        (dest / f"{name}.npz").unlink(missing_ok=True)
                        print(f"FAILED {name}: {error}", flush=True)
                        continue
                    np.savez(dest / f"{name}.npz", **result)
                    (dest / f"{name}.failed").unlink(missing_ok=True)
                    print(name, "mean speed", round(np.mean(result["speed_rms_um_min"]), 4),
                          "valid", round(min(result["valid_motion_fraction"]), 4), flush=True)
                continue
            else:
                continue
            print(arm, path.name, "mean speed", round(np.mean(result["speed_rms_um_min"]), 4),
                  "valid", round(min(result["valid_motion_fraction"]), 4), flush=True)
    if list(dest.glob("*.failed")):
        raise ValueError(f"Failed cases in {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("batch")
    parser.add_argument("--raster-scale", type=float, default=1.0)
    parser.add_argument("--export-stress", action="store_true")
    args = parser.parse_args()
    start = time.monotonic()
    measure(args.cache, args.batch, args.raster_scale, args.export_stress)
    print(f"Elapsed: {time.monotonic()-start:.1f}s")
