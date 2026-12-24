"""Bound the effect of self-balanced cell traction using saved scalar loads."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from archive import read_yaml
from fields import forces
from measure import read_frames
from traction import remaining_poles, substrate_resultant, traction_field


def evaluate(cache, batch, name, mode, cfg, export=False):
    source = cache / "inputs" / batch / f"{name}.yaml"
    settings = yaml.load(source.read_text(), Loader=yaml.CSafeLoader)
    case = json.loads((source.parent / "manifest.json").read_text())["cases"][name]
    with np.load(cache / "grids" / f"{case['arm']}-{case['island']}.npz") as grid:
        masks, x, y = grid["masks"], grid["x"], grid["y"]
    step = cfg["traction_step_px"] * cfg["pixel_um"]
    result = []
    for k, frame in enumerate(read_frames(cache / batch / name, cfg)):
        position = frame.cell_column("position")[:, :2].astype(float)
        radius = np.sqrt(frame.cell_column("plate_area_um2").astype(float) / np.pi)
        force = substrate_resultant(position, radius, frame.cell_column("sheet_elastic_force_pN").astype(float),
                                    settings, frame)
        sites, pull = remaining_poles(frame, position, settings, cfg, mode)
        field = traction_field(np.vstack([position, sites]), np.vstack([force, pull]), x, y, cfg)
        data = forces(field, x, y, masks[k], cfg)
        # First moment of balanced force, giving bulk isotropic stress by
        # the divergence theorem, separate from spatial stress inference.
        moment = np.sum(position*force) + np.sum(sites*pull)
        area = masks[k].sum() * step**2
        mean_stress = -moment / (2 * area * cfg["layer_height_um"])
        result.append([frame.simulation_time, data["traction_rms_pa"], data["radial_traction_pa"][-1],
                       mean_stress, data["exterior_rms_pa"]])
        if export:
            dest = cache / "stress-input" / f"{batch}-{mode}"
            dest.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dest / f"{name}_{k:02d}.npz", mask=masks[k], traction=field)
    return np.array(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("batch")
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    cfg = {**read_yaml("comparison.yaml"), **read_yaml("measurement.yaml")}
    out = args.cache / "load-controls" / args.batch
    out.mkdir(parents=True, exist_ok=True)
    cases = json.loads((args.cache / args.batch / "manifest.json").read_text())["cases"]
    for name, spec in cases.items():
        if not args.all and (spec["island"] != "island01" or spec["seed"] != cfg["seeds"][0]):
            continue
        for mode in ["ring", "polar"]:
            data = evaluate(args.cache, args.batch, name, mode, cfg, args.export)
            print(name, mode, data.mean(axis=0)[1:].round(3), flush=True)
            np.savetxt(out / f"{name}-{mode}.csv", data, delimiter=",",
                       header="min,rms_pa,edge_pa,virial_pa,exterior_pa", comments="")
