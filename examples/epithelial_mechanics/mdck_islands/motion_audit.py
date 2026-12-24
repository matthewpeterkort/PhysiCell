"""Cross-check the first measured interval and saved simulation frames using image correlation."""

import argparse
from pathlib import Path

import numpy as np
import tifffile as tf
from archive import ARMS, read_yaml
from fields import corrected_velocity, rms, sample_mask, window_velocity
from measure import grid_support, read_frames
from report import table
from scipy import fft
from scipy.ndimage import gaussian_filter


def dots(position, shape, cfg):
    x, y = (position / cfg["pixel_um"] - 1).T
    i, j = np.floor(y).astype(int), np.floor(x).astype(int)
    a, b = y-i, x-j
    image = np.zeros(shape, np.float32)
    for dy, wy in enumerate((1-a, a)):
        for dx, wx in enumerate((1-b, b)):
            valid = (i+dy >= 0) & (j+dx >= 0) & (i+dy < shape[0]) & (j+dx < shape[1])
            np.add.at(image, (i[valid]+dy, j[valid]+dx), (wy*wx)[valid])
    return gaussian_filter(image, cfg["motion_marker_sigma_px"])


def correlate(first, last, rows, columns, width):
    """Hann-windowed image cross-correlation with a quadratic subpixel peak."""
    weight = np.hanning(width).astype(np.float32)
    window = weight[:, None] * weight[None, :]

    def spectrum(image):
        patches = image[rows, columns].astype(np.float32)
        dark = patches - (patches*window).sum((1, 2), keepdims=True)/window.sum()
        return fft.rfft2(dark * window)

    a, b = spectrum(first), spectrum(last)
    corr = fft.irfft2(a.conj()*b)
    peak = corr.reshape(len(a), -1).argmax(1)
    y, x = np.unravel_index(peak, (width, width))
    sample = np.arange(len(a))
    center = corr[sample, y, x]

    def offset(dy, dx):
        left = corr[sample, (y-dy) % width, (x-dx) % width]
        right = corr[sample, (y+dy) % width, (x+dx) % width]
        curvature = 2*center-left-right
        return np.divide(.5*(right-left), curvature, out=np.zeros_like(center), where=curvature>0)

    z = (np.where(x>width//2, x-width, x) + offset(0, 1) +
         1j*(np.where(y>width//2, y-width, y) + offset(1, 0)))
    return np.where(center>0, z, np.nan)


def audit(cache, path, batches, cfg):
    x, y, raw, masks = grid_support(path, cfg)
    width, stride = cfg["motion_window_px"], cfg["motion_audit_stride"]
    inside = sample_mask(masks[0], x, y)
    sampled = np.zeros_like(inside)
    sampled[::stride, ::stride] = inside[::stride, ::stride]
    offsets = np.arange(width)-width//2
    rows = y[sampled].astype(int)[:, None, None]-1+offsets[None, :, None]
    cols = x[sampled].astype(int)[:, None, None]-1+offsets[None, None, :]
    if (rows.min() < 0 or cols.min() < 0 or rows.max() >= masks.shape[1] or cols.max() >= masks.shape[2]):
        raise ValueError("Audit window outside image")
    arm, island = path.parent.name, path.name
    seed = cfg["seeds"][0]
    # Large archived displacements can dominate a squared statistic. This
    # sensitivity statistic never changes the primary data or scores.
    cutoff = width/2 * cfg["pixel_um"]/cfg["interval_min"]
    for batch in ("reference", *batches):
        drift = 0
        if batch == "reference":
            first, last = tf.imread(path / f"c2_{island}.tif", key=[0, 1])
            field, drift = corrected_velocity(raw["u"][..., 0]+1j*raw["v"][..., 0], inside, cfg)
        else:
            name = f"{arm}-{island}-baseline-{seed}-{cfg['segmentation']['prominence_log']}"
            frames = read_frames(cache/batch/name, cfg)
            a, b = next(frames), next(frames)
            _, i, j = np.intersect1d(a.cell_column("ID"), b.cell_column("ID"), return_indices=True)
            p = a.cell_column("position")[i, :2].astype(float)
            q = b.cell_column("position")[j, :2].astype(float)
            field = window_velocity(p, q-p, x, y, cfg)
            first, last = dots(p, masks.shape[1:], cfg), dots(q, masks.shape[1:], cfg)
        delta = correlate(first, last, rows, cols, width)
        images = delta*cfg["pixel_um"]/cfg["interval_min"]-drift
        original = field[sampled]
        valid = np.isfinite(images) & np.isfinite(original)
        u, v = original[valid], images[valid]
        extreme = abs(u) >= cutoff
        yield dict(arm=arm, island=island, batch=batch, seed="" if batch == "reference" else seed,
                   windows=len(u), sampled=len(valid), original_rms_um_min=rms(u), image_rms_um_min=rms(v),
                   original_median_um_min=np.median(abs(u)), image_median_um_min=np.median(abs(v)),
                   fraction_beyond_half_window=extreme.mean(),
                   energy_beyond_half_window=(abs(u[extreme])**2).sum()/(abs(u)**2).sum(),
                   vector_rmse_um_min=rms(u-v), alignment=(u.conj()*v).real.mean()/(rms(u)*rms(v)))


def main(cache, output, batches):
    cfg = {**read_yaml("comparison.yaml"), **read_yaml("measurement.yaml")}
    records = []
    for arm in ARMS:
        for path in sorted((cache / "data" / arm).glob("island*")):
            records.extend(audit(cache, path, batches, cfg))
        for batch in ("reference", *batches):
            rows = [r for r in records if r["arm"] == arm and r["batch"] == batch]
            print(arm, batch, *(round(np.mean([r[k] for r in rows]), 3)
                               for k in ["original_rms_um_min", "image_rms_um_min", "alignment"]), flush=True)
    table(output / "motion-audit.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("batches", nargs="+")
    args = parser.parse_args()
    main(args.cache, args.output, args.batches)
