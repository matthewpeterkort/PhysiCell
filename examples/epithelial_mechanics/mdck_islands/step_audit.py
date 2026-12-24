"""Compare the first A40 update at island scale to an independent snapshot force calculation."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from archive import digest
from physicell.snapshot import Snapshot
from report import table
from traction import instantaneous_reaction, normal_operator, substrate_resultant


def column(frame, key):
    return frame.cell_column(key)[np.argsort(frame.cell_column("ID"))].astype(float)


def audit(cache, batch, name, case):
    path = cache / "inputs" / batch / f"{name}.yaml"
    if digest(path) != case["sha256"]:
        raise ValueError("Changed inputs")
    settings = yaml.load(path.read_text(), Loader=yaml.CSafeLoader)
    dt = settings["overall"]["dt_mechanics"]
    start, end = [Snapshot(cache / batch / name / f"{stage}.json") for stage in ("initial", "final")]
    if abs(end.simulation_time-dt) > 1e-8:
        raise ValueError("Expected exactly one mechanical update")
    np.testing.assert_array_equal(column(start, "ID"), column(end, "ID"))
    p = column(start, "position")[:, :2]
    radius = np.sqrt(column(start, "plate_area_um2")/np.pi)
    elastic = column(start, "sheet_elastic_force_pN")
    law = settings["finite_voronoi"]
    static = {**settings, "finite_voronoi": {**law, "normal_drag_pN_min_per_um": 0}}
    applied = substrate_resultant(p, radius, elastic, static, start)
    initial = column(start, "plate_traction_pN").ravel()
    load = column(end, "plate_traction_pN").ravel()
    updated = np.divide(load, initial, out=np.zeros_like(load), where=initial>0)
    np.testing.assert_allclose(load, initial, atol=.01, rtol=1e-5)
    edge = column(start, "sheet_edge_drive_pN") * updated[:, None]
    drag = law["drag_pN_min_per_um"]
    active = edge + drag * column(end, "motility_vector")[:, :2]
    expected = (instantaneous_reaction(p, applied, active, law) + active)/drag
    actual = column(end, "sheet_step_velocity_um_min")
    difference = np.linalg.norm(expected-actual, axis=1)
    residual = applied + active - drag*actual
    operator = normal_operator(p, law["radius_um"], law["normal_drag_pN_min_per_um"])
    damping = operator @ actual.ravel()
    scale = np.linalg.norm(applied+active)
    balance = np.linalg.norm(residual.ravel()-damping)/scale
    lever = p-p.mean(axis=0)
    torque = (lever[:, 0]*residual[:, 1]-lever[:, 1]*residual[:, 0]).sum()
    scale_torque = np.sum(np.linalg.norm(lever, axis=1)*np.linalg.norm(residual, axis=1))
    advance = column(end, "position")[:, :2] - p
    # AB2 starts with zero previous velocity. The location export has FP32
    # precision in world coordinates even with the fixed-point grid.
    location_error = np.linalg.norm(advance-1.5*dt*actual, axis=1)
    return dict(arm=case["arm"], island=case["island"], seed=case["seed"], count=len(p), dt_min=dt,
                velocity_rms_error_um_min=np.sqrt(np.mean(difference**2)),
                velocity_max_error_um_min=difference.max(), speed_rms_um_min=np.sqrt(np.mean((actual**2).sum(1))),
                relative_force_residual=balance, relative_torque_error=abs(torque)/scale_torque,
                max_position_error_um=location_error.max(), dissipated_pn_um_min=actual.ravel() @ damping)


def main(cache, batch, output):
    manifest = json.loads((cache / batch / "manifest.json").read_text())
    results = [audit(cache, batch, key, spec) for key, spec in manifest["cases"].items()]
    table(output / "one-step.csv", results)
    for row in results:
        print(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("batch")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.cache, args.batch, args.output)
