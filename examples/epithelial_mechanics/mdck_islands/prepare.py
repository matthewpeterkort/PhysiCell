"""Build identical laws at each measured initial geometry for an ARC batch."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import tifffile as tf
import yaml
from archive import ARMS, ROOT, digest, read_yaml
from physicell import Model
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


def make_model(cells, cfg, changes, seed, template, sheet=None):
    settings = read_yaml(template)
    if sheet:
        geometry = read_yaml(sheet)
        settings["finite_voronoi"] = geometry["finite_voronoi"]
        changes = {**geometry["overrides"], **changes}
    for path, value in changes.items():
        row = settings
        *keys, name = path.split(".")
        for key in keys:
            row = row[int(key)] if isinstance(row, list) else row[key]
        if name not in row and path not in {"options.gpu_mechanics_bin_width", "finite_voronoi.normal_drag_pN_min_per_um"}:
            raise KeyError(path)
        row[name] = value
    settings["options"]["random_seed"] = seed
    height = cfg["layer_height_um"]
    if settings["plate_surface"]["stiffness_kPa"] != cfg["substrate_kPa"]:
        raise ValueError("Baseline substrate does not match settings")
    spread = settings["cell_definitions"][0]["phenotype"]["spreading"]
    if not spread["minimum_height_um"] == spread["maximum_height_um"] == height:
        raise ValueError("Area to volume conversion assumes constant height")
    settings["initial_conditions"] = {"cell_positions": {
        "enabled": True,
        "defaults": {"cell_type": settings["cell_definitions"][0]["name"]},
        "cells": [{"position_um": [x, y, 0], "volume_um3": area * height} for x, y, area in cells.tolist()],
    }}
    model = Model(settings=settings)
    model.validate()
    return model


def constrain_centers(model, cells, initial_mask, resolution):
    cfg = read_yaml("boundary.yaml")
    step = cfg[resolution]
    bounds = model.settings["domain"]
    bounds.update(dx=step, dy=step)
    model.settings["microenvironment_setup"]["substrates"][0]["units"] = cfg["inert_units"]
    nx, ny = [(bounds[f"{axis}_max"] - bounds[f"{axis}_min"]) // step for axis in "xy"]
    x, y = np.nonzero(initial_mask.T)
    pixels = np.column_stack((x+1, y+1)) * cfg["pixel_um"]
    # Include each seeded center even when it lies just outside a concavity.
    indices = np.floor((np.vstack([pixels, cells[:, :2]]) - [bounds["x_min"], bounds["y_min"]]) / step)
    wet = np.zeros((ny, nx))
    wet[indices[:, 1].astype(int), indices[:, 0].astype(int)] = cfg["liquid_depth_um"]
    model.settings["well_fluid"] = {"initial_ml": float(wet.sum()*step**2/1e12),
                                    "geometry": {"shape": "measured", "depths_um": wet.ravel().tolist()},
                                    "events": []}
    model.validate()


def constant_propulsive_stress(model, cells, reference_area):
    if not 0 < reference_area < np.inf:
        raise ValueError("Invalid propulsive reference area")
    speed = model.settings["cell_definitions"][0]["phenotype"]["motility"]["speed"]
    rows = model.settings["initial_conditions"]["cell_positions"]["cells"]
    for row, area in zip(rows, cells[:, 2], strict=True):
        row["behaviors"] = {"migration speed": float(speed * area / reference_area)}
    model.validate()


def image_radius(cells, path, cfg):
    params = read_yaml("phase.yaml")
    with np.load(path / "phase.npz") as data:
        support = data["mask"]
    # Segmentation uses the largest connected region only.
    block = cfg["segmentation"]["block_px"]
    regions, _ = ndi.label(support[::block, ::block])
    region = 1 + np.argmax(np.bincount(regions.ravel())[1:])
    stride = params["sample_stride_px"]
    if stride <= 0 or stride % block:
        raise ValueError("Sample stride must be a positive multiple of the segmentation block")
    step = stride // block
    y, x = np.nonzero(regions[::step, ::step] == region)
    points = (np.c_[x, y] * stride + 1) * cfg["pixel_um"]
    distances, _ = cKDTree(cells[:, :2]).query(points)
    return float(np.quantile(distances, params["support_quantile"]))


def coating_fraction(cells, disk):
    """Fraction of each circular basal contact presenting ligand."""
    center = np.array([disk["center_x_um"], disk["center_y_um"]])
    distance = np.linalg.norm(cells[:, :2]-center, axis=1)
    radius = np.sqrt(cells[:, 2]/np.pi)
    pattern = disk["radius_um"]
    inside = np.where(distance <= abs(pattern-radius), np.minimum(1., (pattern/radius)**2), 0.)
    crossing = (distance > abs(pattern-radius)) & (distance < pattern+radius)
    r, d = radius[crossing], distance[crossing]
    a = np.arccos(np.clip((d**2 + r**2 - pattern**2)/(2*d*r), -1, 1))
    b = np.arccos(np.clip((d**2 + pattern**2 - r**2)/(2*d*pattern), -1, 1))
    overlap = r**2*(a-np.sin(2*a)/2) + pattern**2*(b-np.sin(2*b)/2)
    inside[crossing] = overlap/(np.pi*r**2)
    return disk["exterior_fraction"] + (1-disk["exterior_fraction"])*inside


def set_surface(model, cells, pattern, equilibrated):
    surface = model.settings["plate_surface"]
    if pattern:
        disk = read_yaml("boundary.yaml")["pattern"][pattern]
        x, y = np.average(cells[:, :2], axis=0, weights=cells[:, 2])
        if disk["radius_um"] == "equivalent":
            disk["radius_um"] = float(np.sqrt(cells[:, 2].sum()/np.pi))
        disk.update(center_x_um=float(x), center_y_um=float(y))
        surface["coating_disk"] = disk
    if equilibrated:
        traction = model.settings["cell_definitions"][0]["phenotype"]["spreading"]["traction"]
        support = surface["stiffness_kPa"]
        effective = support / (1+support/traction["cell_modulus_kPa"])
        sites = surface["ligand_sites_per_um2"]
        occupancy = sites / (sites + traction["ligand_half_per_um2"])
        stress_pa = 1000 * effective * traction["contractile_strain"] * occupancy
        load = stress_pa * cells[:, 2]
        if "coating_disk" in surface:
            load *= coating_fraction(cells, surface["coating_disk"])
        rows = model.settings["initial_conditions"]["cell_positions"]["cells"]
        for row, force in zip(rows, load, strict=True):
            if "plate_traction_pN" in row:
                raise ValueError("Equilibrium assumption cannot replace a supplied load")
            row["plate_traction_pN"] = float(force)
    model.validate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("batch")
    parser.add_argument("--islands", nargs="+", default=["island01"])
    parser.add_argument("--controls", nargs="+", default=["baseline"])
    parser.add_argument("--all-seeds", action="store_true")
    parser.add_argument("--template", default="baseline.yaml")
    parser.add_argument("--sheet", help="Geometry law and overrides applied before controls")
    parser.add_argument("--base-control", default="baseline", help="Apply to all arms before individual controls")
    parser.add_argument("--sensitivity", action="store_true")
    parser.add_argument("--confinement", choices=["coarse_um", "fine_um"])
    parser.add_argument("--coating", choices=tuple(read_yaml("boundary.yaml")["pattern"]))
    parser.add_argument("--equilibrated-load", action="store_true")
    parser.add_argument("--constant-propulsive-stress", action="store_true")
    parser.add_argument("--phase", action="store_true")
    parser.add_argument("--image-support", action="store_true", help="Infer finite reach separately per island")
    args = parser.parse_args()
    if args.image_support and not (args.sheet and args.phase):
        parser.error("--image-support requires --sheet and --phase")
    cfg = read_yaml("comparison.yaml")
    cases = read_yaml("controls.yaml")
    output = args.cache / "inputs" / args.batch
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(ROOT / "batch.sbatch", output / "batch.sbatch")
    sources = ["comparison.yaml", "controls.yaml", "sources.yaml", args.template, "segment.py",
               "prepare.py", "batch.sbatch"]
    if args.sheet:
        sources.append(args.sheet)
    if args.confinement or args.coating or any("study.coating" in cases[name] for name in [args.base_control, *args.controls]):
        sources.append("boundary.yaml")
    if args.constant_propulsive_stress:
        sources.append("measurement.yaml")
    if args.phase:
        sources.append("phase.yaml")
    folder = "segments_phase" if args.phase else "segments"
    spec = {"sources": {name: digest(ROOT / name) for name in sources}, "cases": {}, "base": args.base_control}
    spec["options"] = {k: v for k, v in vars(args).items() if k not in ("batch", "cache")}
    seg = cfg["segmentation"]
    thresholds = seg["sensitivity_log"] if args.sensitivity else [seg["prominence_log"]]
    for arm in ARMS:
        for island in args.islands:
            for threshold in thresholds:
                path = args.cache / folder / arm / island / f"cells_{threshold}.csv"
                cells = np.loadtxt(path, delimiter=",", skiprows=1)
                reach = image_radius(cells, path.parent, cfg) if args.image_support else None
                for seed in cfg["seeds"] if args.all_seeds else cfg["seeds"][:1]:
                    for control in args.controls:
                        name = f"{arm}-{island}-{control}-{seed}-{threshold}"
                        changes = {**cases[args.base_control], **cases[control]}
                        if reach is not None:
                            if "finite_voronoi.radius_um" in changes:
                                raise ValueError("Conflicting overrides for finite support")
                            changes["finite_voronoi.radius_um"] = reach
                        pattern = changes.pop("study.coating", args.coating)
                        equilibrated = changes.pop("study.equilibrated_load", args.equilibrated_load)
                        if args.coating and pattern != args.coating or args.equilibrated_load and not equilibrated:
                            raise ValueError("Conflicting command line and surface controls")
                        model = make_model(cells, cfg, changes, seed, args.template, args.sheet)
                        if args.confinement:
                            mask = tf.imread(args.cache / "data" / arm / island / "domain.tif", key=0) > 0
                            constrain_centers(model, cells, mask, args.confinement)
                        if args.constant_propulsive_stress:
                            constant_propulsive_stress(model, cells, read_yaml("measurement.yaml")["propulsion_reference_area_um2"])
                        if pattern or equilibrated:
                            set_surface(model, cells, pattern, equilibrated)
                        target = output / f"{name}.yaml"
                        target.write_text(yaml.dump(model.settings, Dumper=yaml.CSafeDumper, sort_keys=False))
                        spec["cases"][name] = dict(arm=arm, island=island, seed=seed, control=control,
                                                   prominence=threshold, count=len(cells), cell_hash=digest(path),
                                                   sha256=digest(target))
    (output / "manifest.json").write_text(json.dumps(spec, indent=2) + "\n")
    print(f"{len(spec['cases'])} cases in {output}")


if __name__ == "__main__":
    main()
