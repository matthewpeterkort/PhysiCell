"""Check how much measured traction survives the resultant-only observation model."""

import argparse
from pathlib import Path

import numpy as np
from archive import ARMS, read_yaml
from fields import forces, sample_mask
from measure import grid_support, read_grid
from scipy.spatial import cKDTree
from traction import traction_field


def projection_audit(cache, path, cfg):
    # This uses experimental data only, as a diagnostic of the readout.
    # No measured force is used to create a simulation input.
    x, y, data = read_grid(path, "traction", cfg)
    _, _, _, masks = grid_support(path, cfg)
    step = cfg["traction_step_px"] * cfg["pixel_um"]
    points = np.stack([x, y], axis=-1) * cfg["pixel_um"]
    folder = cache / "segments" / path.parent.name / path.name
    records = []
    for k, mask in enumerate(masks):
        support = sample_mask(mask, x, y)
        centers = np.load(folder / f"frame_{k:02d}.npy")[:, :2]
        field = data["tx"][..., k] + 1j * data["ty"][..., k]
        owner = cKDTree(centers).query(points[support])[1]
        weights = np.bincount(owner, minlength=len(centers))
        summed = np.zeros(len(centers), dtype=complex)
        np.add.at(summed, owner, field[support])
        mean = summed[owner] / weights[owner]
        observed = forces(field, x, y, support, cfg)
        reaction = np.c_[summed.real, summed.imag] * step**2
        projected = traction_field(centers, reaction, x, y, cfg)
        filtered = forces(projected, x, y, support, cfg)
        records.append([observed["traction_rms_pa"], np.sqrt(np.mean(abs(mean)**2)),
                        filtered["traction_rms_pa"], observed["radial_traction_pa"][-1],
                        filtered["radial_traction_pa"][-1], np.mean(weights > 0)])
    return np.array(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    cache = parser.parse_args().cache
    cfg = {**read_yaml("comparison.yaml"), **read_yaml("measurement.yaml")}
    for arm in ARMS:
        for path in sorted((cache / "data" / arm).glob("island*")):
            values = projection_audit(cache, path, cfg)
            print(arm, path.name, np.round(values.mean(0), 3), flush=True)
            np.savetxt(cache / "metrics" / "reference" / f"{arm}-{path.name}-force.csv", values,
                       delimiter=",", header="raw_pa,cell_mean_pa,projected_pa,edge_pa,projected_edge_pa,coverage",
                       comments="")
