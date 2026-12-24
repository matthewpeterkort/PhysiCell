"""Independent force balance on saved frames. Do not advance positions or extrapolate tracks."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from archive import digest, read_yaml
from fiber_forces import balance, passive_model
from fields import motion, radial_profile, window_velocity
from measure import read_frames
from report import table
from scipy.spatial import cKDTree
from traction import normal_operator, substrate_resultant


def run(cache, output):
    cfg = read_yaml("comparison.yaml")
    screen = read_yaml("fibers.yaml")["resistance_screen"]
    batch = screen["batch"]
    cases = json.loads((cache/batch/"manifest.json").read_text())["cases"]
    rows = []
    for name, case in cases.items():
        if case["control"] not in screen["controls"]:
            continue
        path = cache/"inputs"/batch/f"{name}.yaml"
        if digest(path) != case["sha256"]:
            raise ValueError("Model changed")
        model = yaml.load(path.read_text(), Loader=yaml.CSafeLoader)
        law = model["finite_voronoi"]
        cfg["expected_images"] = int(case["time_min"]/cfg["interval_min"]) + 1
        with np.load(cache/"fiber-grids"/f"{case['arm']}-{case['island']}.npz") as grid:
            x, y, masks = grid["mx"], grid["my"], grid["motion"]
        for k, frame in enumerate(read_frames(cache/batch/name, cfg)):
            def col(name):
                return frame.cell_column(name).astype(float)

            p = col("position")[:, :2]
            radius = np.sqrt(col("plate_area_um2")/np.pi)
            force = substrate_resultant(p, radius, col("sheet_elastic_force_pN"), passive_model(model), frame)
            active = col("sheet_edge_drive_pN") + col("sheet_crawl_force_pN")
            graph = normal_operator(p, law["radius_um"], law["normal_drag_pN_min_per_um"])
            free = col("sheet_free_edge_um")/col("sheet_perimeter_um")
            params = screen["basal"]
            compact = 1/(1+(col("sheet_area_um2")/params["half_area_um2"])**params["area_hill"])
            tree = cKDTree(p)
            pairs = tree.sparse_distance_matrix(tree, 2*law["radius_um"], output_type="coo_matrix")
            areas = np.bincount(pairs.row, col("sheet_area_um2")[pairs.col])/np.bincount(pairs.row)
            local = 1/(1+(areas/params["half_area_um2"])**params["area_hill"])
            for mode, c in screen["variants"].items():
                resistance = law["drag_pN_min_per_um"]*(1+c["edge"]*free+c["crowd"]*compact)
                if c.get("neighborhood"):
                    resistance = law["drag_pN_min_per_um"]*(1+c["edge"]*free)*(1+c["crowd"]*local)
                v, reaction = balance(graph, force, active, resistance)
                mean = window_velocity(p, v*cfg["interval_min"], x, y, cfg)
                stats = motion(mean, x, y, masks[k], cfg)
                rms = radial_profile(abs(mean)**2, x, y, masks[k], cfg)**.5
                rows.append(dict(name=name, arm=case["arm"], mode=mode, time_min=frame.simulation_time,
                                 speed=stats["speed_rms_um_min"], correlation=stats["velocity_correlation"][1],
                                 center_speed=rms[0], edge_speed=rms[-1],
                                 radial_edge=stats["radial_velocity_um_min"][-1],
                                 reaction_nN=np.linalg.norm(reaction, axis=1).mean()/1000))
    table(output, rows)
    for name in sorted({r["name"] for r in rows}):
        for mode in screen["variants"]:
            keep = [r for r in rows if r["name"]==name and r["mode"]==mode and r["time_min"]>0]
            print(name, mode, np.round([np.mean([r[key] for r in keep]) for key in list(keep[0])[4:]], 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.cache, args.output)
