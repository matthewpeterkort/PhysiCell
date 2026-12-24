"""Shared field statistics for measured and simulated island motion and load."""

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve


def sample_mask(mask, x, y):
    # MATLAB indices are one-based. Avoid unsigned arithmetic when taking differences.
    return mask[y.astype(int) - 1, x.astype(int) - 1]


def center_axes(x, y, mask):
    return x - x[mask].mean(), y - y[mask].mean()


def bins(values, indices, n):
    valid = (indices >= 0) & (indices < n) & np.isfinite(values)
    counts = np.bincount(indices[valid], minlength=n)
    sums = np.bincount(indices[valid], weights=values[valid], minlength=n)
    return np.divide(sums, counts, out=np.full(n, np.nan), where=counts > 0)


def radial_profile(field, x, y, mask, cfg, vector=False):
    dx, dy = center_axes(x, y, mask)
    distance = np.hypot(dx, dy)
    spacing = float(x[0, 1]) - float(x[0, 0])
    radius = spacing * np.sqrt(mask.sum() / np.pi)
    if vector:
        field = np.divide(field.real * dx + field.imag * dy, distance,
                          out=np.full_like(distance, np.nan), where=distance > 0)
    edges = cfg["r_over_equivalent_radius"]
    return bins(field[mask], np.digitize(distance[mask] / radius, edges) - 1, len(edges) - 1)


def velocity_correlation(velocity, mask, step, edges):
    """Mean dot product of distinct in-mask pairs normalized by mean squared speed."""
    support = mask & np.isfinite(velocity)

    def correlate(a):
        return fftconvolve(a, a[::-1, ::-1], mode="full")

    field = np.where(support, velocity, 0)
    energy = (abs(field[support]) ** 2).mean()
    pair_count = np.rint(correlate(support.astype(float)))
    dot = correlate(field.real) + correlate(field.imag)
    height, width = velocity.shape
    y, x = np.ogrid[1-height:height, 1-width:width]
    distances = np.hypot(y, x) * step
    idx = np.digitize(distances, edges) - 1
    n = len(edges) - 1
    ok = (distances > 0) & (pair_count > 0) & (idx >= 0) & (idx < n)
    total = np.bincount(idx[ok], weights=dot[ok], minlength=n)
    count = np.bincount(idx[ok], weights=pair_count[ok], minlength=n)
    return np.divide(total, count * energy, out=np.full(n, np.nan), where=(count * energy) > 0)


def corrected_velocity(delta_pixels, mask, cfg):
    exterior = ndi.distance_transform_edt(~mask) > cfg["drift_exclusion_grid"]
    if not exterior.any():
        raise ValueError("No exterior available for drift correction")
    raw = delta_pixels * (cfg["pixel_um"] / cfg["interval_min"])
    drift = np.nanmean(raw[exterior])
    return raw - drift, drift


def rms(vectors):
    return np.sqrt(np.nanmean(abs(vectors) ** 2))


def motion(velocity, x, y, mask, cfg):
    return dict(speed_rms_um_min=rms(velocity[mask]),
                radial_velocity_um_min=radial_profile(velocity, x, y, mask, cfg, vector=True),
                velocity_correlation=velocity_correlation(
                    velocity, mask, cfg["pixel_um"] * cfg["motion_step_px"], cfg["separation_um"]),
                valid_motion_fraction=np.isfinite(velocity[mask]).mean())


def forces(traction, x, y, mask, cfg):
    exterior = ndi.distance_transform_edt(~mask) > cfg["stress_dilation_grid"]
    inside = rms(traction[mask])
    return dict(traction_rms_pa=inside,
                radial_traction_pa=radial_profile(traction, x, y, mask, cfg, vector=True),
                exterior_rms_pa=rms(traction[~mask]), far_exterior_rms_pa=rms(traction[exterior]))


def stresses(xx, yy, xy, x, y, mask, cfg):
    return dict(mean_normal_pa=radial_profile((xx + yy) * .5, x, y, mask, cfg),
                max_shear_pa=radial_profile(np.hypot((xx - yy) * .5, xy), x, y, mask, cfg))


def geometry(count, area):
    radius = np.sqrt(area / np.pi)
    return dict(count=count, area_um2=area, density_mm2=count * 1e6 / area, boundary_shift_um=radius - radius[0])


def window_velocity(position, delta, x, y, cfg):
    """Average surviving centers over full square windows on a regular grid."""
    width = cfg["motion_window_px"]
    half = width / 2
    xp, yp = x[0], y[:, 0]
    # Each cell contributes to a contiguous rectangle of grid points.
    px, py = position.T / cfg["pixel_um"]
    xmin, xmax = np.searchsorted(xp, [px - half, px + half], side="right")
    ymin, ymax = np.searchsorted(yp, [py - half, py + half], side="right")
    result = np.zeros((len(yp) + 1, len(xp) + 1), dtype=complex)
    counts = np.zeros_like(result, dtype=int)
    vectors = (delta[:, 0] + 1j * delta[:, 1]) / cfg["interval_min"]
    for row, col, sign in ((ymin, xmin, 1), (ymax, xmin, -1), (ymin, xmax, -1), (ymax, xmax, 1)):
        np.add.at(result, (row, col), sign * vectors)
        np.add.at(counts, (row, col), sign)
    summed = result.cumsum(axis=0).cumsum(axis=1)[:-1, :-1]
    n = counts.cumsum(axis=0).cumsum(axis=1)[:-1, :-1]
    return np.divide(summed, n, out=np.full_like(summed, np.nan), where=n > 0)


def disk_union(position, area, pixel):
    """Rasterize circles with horizontal spans. No crop to the observation mask."""
    x, y = position.T / pixel
    r = np.sqrt(area / np.pi) / pixel
    start = np.ceil(y - r).astype(int)
    count = np.floor(y + r).astype(int) + 1 - start
    owner = np.repeat(np.arange(len(x)), count)
    rows = np.arange(len(owner)) + (start - np.cumsum(count) + count)[owner]
    half = np.sqrt(np.maximum(0, r[owner] ** 2 - (y[owner] - rows) ** 2))
    left = np.ceil(x[owner] - half).astype(int)
    right = np.floor(x[owner] + half).astype(int) + 1
    # Sort spans row-wise to count each covered pixel exactly once.
    stride = right.max() - left.min() + 1
    offset = rows * stride
    order = np.argsort(left + offset)
    end = np.maximum.accumulate((right + offset)[order])
    begins = (left + offset)[order]
    begins[1:] = np.maximum(begins[1:], end[:-1])
    return np.maximum(0, end - begins).sum() * pixel**2
