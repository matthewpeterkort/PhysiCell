"""Test which force distributions can change stress relative to traction at fixed positions."""

import argparse
import csv
from pathlib import Path

import numpy as np
import yaml
from archive import ARMS, read_yaml
from fields import forces, stresses
from measure import read_frames
from stress import infer_many
from traction import contractile_sites, remaining_load, substrate_resultant, traction_field


def summaries(cache, arm, island, cfg, design):
    screen = design["screen"]
    k = screen["time_min"] // cfg["interval_min"]
    batch, seed = screen["batch"], screen["seed"]
    name = f"{arm}-{island}-baseline-{seed}-{cfg['segmentation']['prominence_log']}"
    model = yaml.load((cache / "inputs" / batch / f"{name}.yaml").read_text(), Loader=yaml.CSafeLoader)
    saved = read_frames(cache / batch / name, cfg)
    frame = next(f for f in saved if abs(f.simulation_time - screen["time_min"]) < 1e-5)
    with np.load(cache / "grids" / f"{arm}-{island}.npz") as data:
        x, y, mask = data["x"], data["y"], data["masks"][k]
    with np.load(cache / "metrics/reference" / f"{arm}-{island}.npz") as data:
        measured = {key: data[key][k] for key in cfg["metrics"]["stress"] + cfg["metrics"]["traction"]}
    yield "measured", measured
    p = frame.cell_column("position")[:, :2].astype(float)
    v = frame.cell_column("motility_vector")[:, :2].astype(float)
    radius = np.sqrt(frame.cell_column("plate_area_um2").astype(float) / np.pi)
    elastic = frame.cell_column("sheet_elastic_force_pN").astype(float)
    reaction = substrate_resultant(p, radius, elastic, model, frame)
    net = traction_field(p, reaction, x, y, cfg)
    fields = {"net": net}
    capacity = remaining_load(frame, model)
    area = frame.cell_column("sheet_area_um2")
    law = design["basal_fibers"]
    response = 1 / (1 + (law["half_area_um2"]/area)**law["area_hill"])
    recruited = capacity * (law["basal_fraction"] + (1-law["basal_fraction"])*response)
    active = np.random.default_rng(seed).uniform(size=len(area)) < screen["active_fraction"]
    concentrated = recruited * active * (recruited.sum()/recruited[active].sum())
    # No measured force or per-group adjustment enters any distribution.
    for label, load, mode in (("uniform", capacity, "polar"), ("area", recruited, "polar"),
                              ("isotropic", recruited, "ring"), ("concentrated", concentrated, "polar")):
        sites, pulls = contractile_sites(p, v, load, model["finite_voronoi"]["radius_um"], cfg, mode,
                                          model["plate_surface"]["coating_disk"])
        field = traction_field(sites, pulls, x, y, cfg)
        fields[label] = net + field
    for (name, field), tensor in zip(fields.items(), infer_many(mask, list(fields.values()), cfg), strict=True):
        yield name, {**forces(field, x, y, mask, cfg), **stresses(*tensor, x, y, mask, cfg)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    design = read_yaml("fibers.yaml")
    cfg = {**read_yaml("comparison.yaml"), **read_yaml("measurement.yaml")}
    with args.output.open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["arm", "island", "mode", "traction_pa", "edge_pa", "normal_pa", "shear_pa"])
        for arm in ARMS:
            for island in design["development"]:
                for mode, row in summaries(args.cache, arm, island, cfg, design):
                    writer.writerow([arm, island, mode, row["traction_rms_pa"], row["radial_traction_pa"][-1],
                                     row["mean_normal_pa"].mean(), row["max_shear_pa"].mean()])


if __name__ == "__main__":
    main()
