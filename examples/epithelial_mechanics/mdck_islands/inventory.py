"""Report uncertainty in initial cell measurements and the unmasked motion and force fields."""

import argparse
from pathlib import Path

import numpy as np
from archive import ARMS, read_yaml
from fields import corrected_velocity, sample_mask
from measure import grid_support
from prepare import image_radius
from report import table


def counts(folder, thresholds):
    start = [np.loadtxt(folder/f"cells_{v}.csv", delimiter=",", skiprows=1) for v in thresholds]
    history = np.loadtxt(folder / "counts.csv", skiprows=1, delimiter=",")
    if len(start[0]) != history[0, 1]:
        raise ValueError("Inconsistent first frame")
    return start, history


def survey(cache, path, cfg):
    arm, island = path.parent.name, path.name
    seg = cfg["segmentation"]
    thresholds = [seg["prominence_log"], *seg["sensitivity_log"]]
    archive, measured = counts(cache / "segments" / arm / island, thresholds)
    folder = cache / "segments_phase" / arm / island
    phase, estimate = counts(folder, thresholds)
    x, y, raw, masks = grid_support(path, cfg)
    summary = []
    with np.load(cache/"metrics"/"reference"/f"{arm}-{island}.npz") as fields:
        exterior = fields["exterior_rms_pa"]/fields["traction_rms_pa"]
        far = fields["far_exterior_rms_pa"]/fields["traction_rms_pa"]
    for k in range(len(masks)-1):
        mask = sample_mask(masks[k], x, y)
        movement = raw["u"][..., k]+1j*raw["v"][..., k]
        speed, drift = corrected_velocity(movement, mask, cfg)
        values = abs(speed[mask])
        high = values >= cfg["motion_window_px"]*cfg["pixel_um"]/(2*cfg["interval_min"])
        summary.append([len(values), np.isfinite(values).sum(), np.median(values), abs(drift), high.mean(),
                        (values[high]**2).sum()/(values**2).sum()])
    n, valid, median, drift, large, energy = np.asarray(summary).T
    result = dict(arm=arm, island=island, images=len(masks), intervals=len(summary),
                  start_um2=measured[0, 2], end_um2=measured[-1, 2],
                  start_phase_um2=estimate[0, 2], end_phase_um2=estimate[-1, 2],
                  start_density_mm2=measured[0, 3], end_density_mm2=measured[-1, 3],
                  start_phase_density_mm2=estimate[0, 3], end_phase_density_mm2=estimate[-1, 3],
                  end_count=int(measured[-1, 1]), end_phase_count=int(estimate[-1, 1]),
                  support_um=image_radius(phase[0], folder, cfg), valid_windows=int(valid.sum()),
                  missing_windows=int(n.sum()-valid.sum()), mean_median_speed_um_min=median.mean(),
                  mean_drift_um_min=drift.mean(), fraction_past_half_window=large.mean(),
                  energy_past_half_window=energy.mean(), exterior_ratio=exterior.mean(),
                  far_exterior_ratio=far.mean())
    for v, a, b in zip(thresholds, archive, phase, strict=True):
        result[f"start_count_{v}"] = len(a)
        result[f"start_phase_count_{v}"] = len(b)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cfg = read_yaml("comparison.yaml")
    rows = [survey(args.cache, path, cfg)
            for arm in ARMS for path in sorted((args.cache / "data" / arm).glob("island*"))]
    table(args.output/"inventory.csv", rows)
