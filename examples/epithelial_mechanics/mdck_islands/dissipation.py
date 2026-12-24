"""Check whether a passive local shear viscosity alone can account for the archived shear."""

import argparse
from pathlib import Path

import numpy as np
from archive import ARMS, read_yaml
from fields import corrected_velocity, rms, sample_mask
from measure import grid_support
from report import table
from scipy.io import loadmat
from scipy.ndimage import center_of_mass, map_coordinates


def strain_rate(velocity, mask, step, k):
    """Return twice the traceless symmetric strain rate as Dxx-Dyy + 2i Dxy."""
    v = np.where(mask, velocity, np.nan)
    dx = (v[k:-k, 2*k:]-v[k:-k, :-2*k]) / (2*k*step)
    dy = (v[2*k:, k:-k]-v[:-2*k, k:-k]) / (2*k*step)
    return np.where(mask[k:-k, k:-k], dx+1j*dy, np.nan)


def relative_offset(path, cfg, masks):
    # Diagnostic only. Test the hypothesis that stress coordinates follow
    # domain.tif while cell motion follows phase imagery. No signal matching.
    offsets = []
    for k, mask in enumerate(masks):
        cells = np.load(path / f"frame_{k:02d}.npy")
        phase = np.average(cells[:, :2], axis=0, weights=cells[:, 2])
        domain = (np.array(center_of_mass(mask))[::-1]+1)*cfg["pixel_um"]
        offsets.append((domain-phase)[::-1]/(cfg["traction_step_px"]*cfg["pixel_um"]))
    return np.array(offsets)


def analyze(path, segments, cfg):
    x, y, data, masks = grid_support(path, cfg)
    stress = loadmat(path / "stress_results.mat")
    coord = np.array([y-stress["y"][0, 0], x-stress["x"][0, 0]])/cfg["traction_step_px"]
    s = (stress["Sxx"]-stress["Syy"])/2+1j*stress["Sxy"]
    eta = cfg["shear_viscosity_pa_h"]*60
    step = cfg["pixel_um"]*cfg["motion_step_px"]
    support = [sample_mask(m, x, y) for m in masks]
    offset = relative_offset(segments, cfg, masks)
    for t in range(len(support)-1):
        u, _ = corrected_velocity(data["u"][..., t]+1j*data["v"][..., t], support[t], cfg)
        def sample(k, shift):
            return map_coordinates(s[..., k], coord + shift, order=1, mode="constant", cval=np.nan)

        native = (sample(t, 0) + sample(t+1, 0))/2
        shifted = (sample(t, offset[t, :, None, None]) + sample(t+1, offset[t+1, :, None, None]))/2
        for k in cfg["strain_stencil_steps"]:
            dev = strain_rate(u, support[t] & support[t+1], step, k)
            common = np.isfinite(dev) & (np.isfinite(native) & np.isfinite(shifted))[k:-k, k:-k]
            for label, field in (("native", native), ("centroids", shifted)):
                d, tau = dev[common], field[k:-k, k:-k][common]
                # A positive local viscosity requires nonnegative deviatoric power.
                power = (d.conj() * tau).real
                yield dict(arm=path.parent.name, island=path.name, time_min=t*cfg["interval_min"],
                           registration=label, steps=k, sample_count=len(d), strain_rms_per_min=rms(d),
                           stress_rms_pa=rms(tau), viscous_rms_pa=rms(eta*d), residual_rms_pa=rms(tau-eta*d),
                           alignment=power.mean()/(rms(d)*rms(tau)), negative_fraction=np.mean(power < 0))


def main(cache, output):
    cfg = {**read_yaml("comparison.yaml"), **read_yaml("measurement.yaml")}
    all_rows, summary = [], []
    tests = [(k, r) for k in cfg["strain_stencil_steps"] for r in ("native", "centroids")]
    for arm in ARMS:
        for path in sorted((cache / "data" / arm).glob("island*")):
            rows = list(analyze(path, cache / "segments_phase" / arm / path.name, cfg))
            all_rows.extend(rows)
            for k, label in tests:
                times = [item for item in rows if item["steps"] == k and item["registration"] == label]
                exclude = {"arm", "island", "steps", "sample_count", "time_min", "registration"}
                stats = {key: np.mean([r[key] for r in times]) for key in times[0] if key not in exclude}
                summary.append(dict(arm=arm, island=path.name, registration=label, steps=k, intervals=len(times), **stats))
        for k, label in tests:
            group = [r for r in summary if r["arm"] == arm and r["steps"] == k and r["registration"] == label]
            print(arm, k, label, {name: round(float(np.mean([r[name] for r in group])), 4) for name in stats})
    table(cache / "metrics" / "reference" / "dissipation.csv", all_rows)
    table(output / "dissipation.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.cache, args.output)
