"""Check time step, seed and segmentation uncertainty without changing the primary scores."""

import argparse
import json
from pathlib import Path

import numpy as np
from archive import ARMS, read_yaml
from compare import arrays, cohort, rmse, score
from profiles import views
from report import table


def segmentation(cache, batch, threshold, cfg, stress):
    spec = json.loads((cache/batch/"manifest.json").read_text())["cases"]
    results = []
    for arm in ARMS:
        arch = []
        for i in range(1, 5):
            key = (arm, f"island{i:02d}", cfg["seeds"][0], threshold)
            name, = [n for n, c in spec.items() if (c["arm"], c["island"], c["seed"], c["prominence"]) == key]
            with np.load(cache / "metrics" / batch / f"{name}.npz") as data:
                values = dict(data)
            values.update(json.loads((cache / stress / f"{name}.json").read_text()))
            arch.append([values])
        results.append(arch)
    return results


def convergence(cache, output, cfg):
    reference, regular = cohort(cache, "dragarea", cfg, "draginfer/dragarea")
    _, fine = cohort(cache, "draghalf", cfg, "refine/draghalf")
    segments = [(v, segmentation(cache, "dragseg", v, cfg, "refine/dragseg"))
                for v in cfg["segmentation"]["sensitivity_log"]]
    refined = []
    sensitivity = []
    for keys in cfg["metrics"].values():
        for key in keys:
            obs, a = arrays(reference, regular, key)
            _, b = arrays(reference, fine, key)
            for i, (base, half) in enumerate(zip(score(obs, a), score(obs, b), strict=True)):
                refined.append(dict(metric=key, arm=base["arm"], limit=base["limit"],
                                    original_rmse=base["rmse"], half_step_rmse=half["rmse"],
                                    step_difference_rmse=rmse(views(a)[i].mean(0), views(b)[i].mean(0)),
                                    original_status=base["status"], half_step_status=half["status"]))
            for threshold, values in segments + [(cfg["segmentation"]["prominence_log"], regular)]:
                _, pred = arrays(reference, values, key)
                for result in score(obs, pred[:, :, :1]):
                    sensitivity.append(dict(metric=key, prominence=threshold, seed=cfg["seeds"][0], **result))
    table(output / "time-step.csv", refined)
    table(output / "segmentation.csv", sensitivity)


def controls(cache, output, cfg):
    rows = []
    for batch in ("probes01", "base01", "reach01", "drag01", "dragbound", "dragctrl", "dragarea"):
        spec = json.loads((cache/batch/"manifest.json").read_text())["cases"]
        for name, case in spec.items():
            if case["seed"] != cfg["seeds"][0] or case["island"] != "island01":
                continue
            with np.load(cache / "metrics" / batch / f"{name}.npz") as data:
                row = dict(batch=batch, arm=case["arm"], control=case["control"], seed=case["seed"],
                           count_start=data["count"][0], count_end=data["count"][-1],
                           first_speed_um_min=data["speed_rms_um_min"][0],
                           mean_speed_um_min=data["speed_rms_um_min"].mean(),
                           first_edge_speed_um_min=data["radial_velocity_um_min"][0, -1],
                           first_velocity_correlation=data["velocity_correlation"][0, 1],
                           first_radius_change_um=data["boundary_shift_um"][1],
                           total_radius_change_um=data["boundary_shift_um"][-1])
                for key in ("mean_degree", "mean_shape_index", "mean_scalar_load_pN", "traction_rms_pa"):
                    if key in data:
                        row[f"opening_{key}"] = data[key][0]
                        row[f"ending_{key}"] = data[key][-1]
                rows.append(row)
    table(output / "controls.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cfg = read_yaml("comparison.yaml")
    convergence(args.cache, args.output, cfg)
    controls(args.cache, args.output, cfg)
