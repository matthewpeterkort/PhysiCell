"""Independent centroid tracking and static-geometry control for the motion estimator."""

import argparse
from pathlib import Path

import numpy as np
from archive import ARMS, read_yaml
from fields import corrected_velocity, motion, sample_mask, window_velocity
from measure import grid_support
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree


def matched(frame, following):
    _, forward = cKDTree(following).query(frame)
    _, reverse = cKDTree(frame).query(following)
    keep = reverse[forward] == np.arange(len(frame))
    return frame[keep], following[forward[keep]] - frame[keep]


def audit(cache, arm, path, cfg):
    x, y, dic, masks = grid_support(path, cfg)
    result = []
    centers = [np.load(p)[:, :2] for p in sorted((cache / "segments" / arm / path.name).glob("frame_*.npy"))]
    for k, following in enumerate(centers[1:]):
        mask = sample_mask(masks[k], x, y)
        start, delta = matched(centers[k], following)
        v = window_velocity(start, delta, x, y, cfg)
        u, drift = corrected_velocity(dic["u"][..., k] + 1j * dic["v"][..., k], mask, cfg)
        track = motion(v - drift, x, y, mask, cfg)
        # Observation-only control: sample the authors' field at image centers,
        # then repeat the observation window. Never passed to the simulator.
        grid_pos = (centers[k] / cfg["pixel_um"] - [x[0, 0], y[0, 0]]) / cfg["motion_step_px"]
        sampled = map_coordinates(u, grid_pos[:, ::-1].T, order=1, mode="nearest")
        projected = window_velocity(centers[k], np.c_[sampled.real, sampled.imag]*cfg["interval_min"], x, y, cfg)
        filtered = motion(projected, x, y, mask, cfg)
        common = mask & np.isfinite(v) & np.isfinite(u)
        agreement = np.corrcoef(np.r_[v[common].real, v[common].imag], np.r_[u[common].real, u[common].imag])[0, 1]
        result.append([len(start) / len(centers[k]), track["valid_motion_fraction"], track["speed_rms_um_min"],
                       track["velocity_correlation"][1], agreement, filtered["speed_rms_um_min"],
                       filtered["velocity_correlation"][1]])
    return np.array(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    cache = parser.parse_args().cache
    cfg = read_yaml("comparison.yaml")
    for arm in ARMS:
        for path in sorted((cache / "data" / arm).glob("island*")):
            values = audit(cache, arm, path, cfg)
            print(arm, path.name, np.round(values.mean(0), 4), flush=True)
            np.savetxt(cache / "metrics" / "reference" / f"{arm}-{path.name}-tracking.csv", values,
                       delimiter=",", header="paired,coverage,speed_rms_um_min,correlation_25_50,agreement,"
                                             "sampled_speed,sampled_correlation_25_50", comments="")
