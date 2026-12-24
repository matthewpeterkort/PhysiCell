"""Project native S1 force partitions and score saved ARC trajectories on the archived grids."""

import argparse
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from archive import ARMS, digest, read_yaml
from fiber_forces import traction_map
from fields import forces, geometry, motion, sample_mask, stresses, window_velocity
from measure import collect, grid_support, read_frames
from stress import infer_many


def export_masks(cache, dest):
    dest.mkdir(exist_ok=False)
    cfg = read_yaml("comparison.yaml")
    for arm in ARMS:
        for path in sorted((cache / "data" / arm).glob("island*")):
            x, y, _, masks = grid_support(path, cfg)
            with np.load(cache/"grids"/f"{arm}-{path.name}.npz") as grid:
                np.savez_compressed(dest/f"{arm}-{path.name}.npz", mx=x, my=y,
                                    motion=np.stack([sample_mask(m, x, y) for m in masks]),
                                    x=grid["x"], y=grid["y"], masks=grid["masks"])


def observations(path, model, cfg, grid, stats):
    before = before_ids = previous_velocity = previous_force = None
    counts, areas = [], []
    for k, frame in enumerate(read_frames(path, cfg)):
        position = frame.cell_column("position")[:, :2].astype(float)
        ids = frame.cell_column("ID")
        sheet = frame.cell_column("sheet_area_um2").astype(float)
        if (sheet <= 0).any() or np.unique(ids).size != len(ids) or not np.isfinite(position).all():
            raise ValueError(f"Invalid sheet in {path} at {k}")
        counts.append(len(ids))
        areas.append(sheet.sum())
        field, audit = traction_map(frame, position, model, grid["x"], grid["y"], cfg)
        mask = grid["masks"][k]
        collect(stats, forces(field, grid["x"], grid["y"], mask, cfg))
        collect(stats, audit)
        stats["volume_sum_um3"].append(frame.cell_column("total_volume").sum(dtype=float))
        stats["mean_shape_index"].append(np.mean(frame.cell_column("sheet_perimeter_um") / np.sqrt(sheet)))
        stats["traction_p99_pa"].append(np.quantile(abs(field[mask]), .99))
        if k:
            _, i, j = np.intersect1d(before_ids, ids, return_indices=True)
            velocity = window_velocity(before[i], position[j]-before[i], grid["mx"], grid["my"], cfg)
            opening = grid["motion"][k-1]
            collect(stats, motion(velocity, grid["mx"], grid["my"], opening, cfg))
            stats["paired_ids"].append(len(i))
            if previous_velocity is not None:
                use = opening & grid["motion"][k-2] & np.isfinite(velocity) & np.isfinite(previous_velocity)
                stats["motion_lag"].append(alignment(previous_velocity[use], velocity[use]))
            common = mask & grid["masks"][k-1]
            stats["traction_lag"].append(alignment(previous_force[common], field[common]))
            previous_velocity = velocity
        before, before_ids, previous_force = position, ids, field
        yield field
    stats.update(geometry(np.array(counts), np.array(areas)))


def alignment(a, b):
    scale = np.linalg.norm(a)*np.linalg.norm(b)
    return np.vdot(a, b).real/scale if scale else np.nan


def group(task):
    cache, batch, key, cases, include_stress = task
    cfg = {**read_yaml("comparison.yaml"), **read_yaml("measurement.yaml")}
    with np.load(cache/"fiber-grids"/f"{key}.npz") as source:
        grid = dict(source)
    records = {name: defaultdict(list) for name in cases}
    streams = []
    n, = {case["time_min"] for case in cases.values()}
    cfg["expected_images"] = int(n/cfg["interval_min"]) + 1
    for name, case in cases.items():
        source = cache/"inputs"/batch/f"{name}.yaml"
        if digest(source) != case["sha256"]:
            raise ValueError("Input does not match its manifest")
        model = yaml.load(source.read_text(), Loader=yaml.CSafeLoader)
        streams.append(observations(cache/batch/name, model, cfg, grid, records[name]))
    for k, fields in enumerate(zip(*streams, strict=True)):
        if include_stress:
            mask = grid["masks"][k]
            tensors = infer_many(mask, fields, cfg)
            for row, tensor in zip(records.values(), tensors, strict=True):
                collect(row, stresses(*tensor, grid["x"], grid["y"], mask, cfg))
    for name, row in records.items():
        np.savez(cache/"metrics"/batch/f"{name}.npz", **row)
        fmt = " ".join(f"{np.mean(row[m]):.3f}" for m in ("speed_rms_um_min", "traction_rms_pa",
                       "mean_normal_pa", "max_shear_pa", "recruitment", "mean_crawl_nN") if m in row)
        print(name, fmt, flush=True)


def measure(cache, batch, include_stress=True):
    manifest = cache/"inputs"/batch/"manifest.json"
    if manifest.read_bytes() != (cache/batch/"manifest.json").read_bytes():
        raise ValueError("Mismatch between staged inputs and results")
    (cache/"metrics"/batch).mkdir(exist_ok=True, parents=True)
    groups = defaultdict(dict)
    for name, case in json.loads(manifest.read_text())["cases"].items():
        groups[f"{case['arm']}-{case['island']}"][name] = case
    tasks = [(cache, batch, key, cases, include_stress) for key, cases in groups.items()]
    workers = min(int(os.environ.get("SLURM_CPUS_PER_TASK", 1)), len(tasks))
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(group, tasks))
    else:
        for task in tasks:
            group(task)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("batch", nargs="?")
    parser.add_argument("--without-stress", action="store_true")
    args = parser.parse_args()
    if args.batch:
        measure(args.cache, args.batch, not args.without_stress)
    else:
        export_masks(args.cache, args.cache/"fiber-grids")
