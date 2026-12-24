"""Estimate cell centroids and areas from phase contrast, retaining uncertainty."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile as tf
from archive import read_yaml
from PIL import Image
from scipy import ndimage as ndi
from skimage.morphology import h_minima
from skimage.segmentation import find_boundaries, watershed


def phase_support(image, mask, cfg, params):
    """Locate the phase rim. The archive mask only identifies background for the noise estimate."""
    block = cfg["segmentation"]["block_px"]
    h, w = image.shape
    signal = np.log(image.astype(np.float32)).reshape(h//block, block, w//block, block).mean((1, 3))
    exterior = ~ndi.binary_dilation(mask[::block, ::block], iterations=params["exterior_margin_blocks"])
    bg = signal[exterior]
    median = np.median(bg)
    sigma = np.median(abs(bg - median)) * 1.4826
    contrast = abs(ndi.gaussian_filter(signal, params["smooth_sigma_blocks"]) - median)
    features = ndi.binary_closing(contrast > params["threshold_mad_sigma"] * sigma,
                                  iterations=params["closing_blocks"])
    regions, n = ndi.label(features)
    if not n:
        raise ValueError("Phase image has no connected tissue")
    tissue = ndi.binary_fill_holes(regions == np.argmax(np.bincount(regions.ravel())[1:]) + 1)
    rim = ndi.binary_erosion(tissue, iterations=params["rim_erosion_blocks"])
    return rim.repeat(block, 0).repeat(block, 1)


def segment(image, mask, cfg, prominence):
    params = cfg["segmentation"]
    block = params["block_px"]
    sy, sx = ndi.find_objects(mask.astype(np.uint8), max_label=1)[0]
    margin = int(np.ceil(3 * params["background_px"]))
    slices = tuple(slice(max(0, s.start - margin) // block * block,
                         min(n, s.stop + margin + block - 1) // block * block)
                   for s, n in zip((sy, sx), image.shape, strict=True))
    cropped = image[slices]
    if np.any(cropped <= 0):
        raise ValueError("Expected positive phase intensity for log contrast")
    size = cropped.shape[0] // block, cropped.shape[1] // block
    intensity = np.log(cropped.astype(np.float32)).reshape(size[0], block, size[1], block).mean((1, 3))
    surface = ndi.gaussian_filter(intensity, params["blur_px"] / block)
    surface -= ndi.gaussian_filter(surface, params["background_px"] / block)
    components, _ = ndi.label(mask[slices][::block, ::block])
    active = components == 1 + np.argmax(np.bincount(components.ravel())[1:])
    surface[~active] = surface.max() + prominence
    markers, n = ndi.label(h_minima(surface, prominence) & active, np.ones((3, 3)))
    if n == 0:
        raise ValueError("No cells segmented")
    labels = watershed(surface, markers, mask=active)
    keep = np.bincount(labels.ravel()) * block**2 >= params["minimum_marker_area_px2"]
    if not np.all(keep[1:]):
        markers[~keep[markers]] = 0
        markers, _ = ndi.label(markers > 0, np.ones((3, 3)))
        labels = watershed(surface, markers, mask=active)
    rows, cols = np.nonzero(labels)
    ids = labels[rows, cols]
    area_px = np.bincount(ids)[1:]
    um = cfg["pixel_um"]
    # Pixel centers in one-based image coordinates, like the authors' MATLAB grids.
    def coordinate(values, start):
        return ((np.bincount(ids, weights=values)[1:] / area_px) * block + start + (block + 1) / 2) * um

    cells = np.column_stack((coordinate(cols, slices[1].start), coordinate(rows, slices[0].start),
                             area_px * (block * um) ** 2))
    return cells, labels, slices


def overlay(image, labels, slices, block, output):
    a = image[slices]
    lo, hi = np.percentile(a, [1, 95])
    rgb = np.repeat(np.clip((a.astype(float) - lo) * 255 / (hi - lo), 0, 255).astype(np.uint8)[..., None], 3, -1)
    edges = find_boundaries(labels, mode="inner")
    rgb[::block, ::block][edges] = [255, 80, 0]
    Image.fromarray(rgb).save(output)


def process(path, dest, cfg, all_frames, support=None):
    dest.mkdir(exist_ok=True, parents=True)
    pars = cfg["segmentation"]
    with tf.TiffFile(path / f"c2_{path.name}.tif") as phase, tf.TiffFile(path / "domain.tif") as domain:
        n = len(phase.pages)
        if len(domain.pages) != n or n != cfg["expected_images"]:
            raise ValueError(f"Unexpected frame inventory {path}: {n}, {len(domain.pages)}")
        frames = range(n) if all_frames else [0, n - 1]
        rows = []
        for k in frames:
            mask = domain.pages[k].asarray() > 0
            image = phase.pages[k].asarray()
            if support:
                mask = phase_support(image, mask, cfg, support)
                if k == 0:
                    np.savez_compressed(dest / "phase.npz", mask=mask)
            cells, labels, slices = segment(image, mask, cfg, pars["prominence_log"])
            if all_frames:
                np.save(dest / f"frame_{k:02d}.npy", cells)
            area = mask.sum() * cfg["pixel_um"] ** 2
            rows.append((k * cfg["interval_min"], len(cells), area, len(cells) * 1e6 / area))
            if k == 0:
                overlay(image, labels, slices, pars["block_px"], dest / "overlay.png")
                for threshold in [pars["prominence_log"], *pars["sensitivity_log"]]:
                    points = cells if threshold == pars["prominence_log"] else segment(image, mask, cfg, threshold)[0]
                    np.savetxt(dest / f"cells_{threshold}.csv", points, fmt="%.9f", delimiter=",",
                               header="x_um,y_um,area_um2", comments="")
        np.savetxt(dest / ("counts.csv" if all_frames else "endpoints.csv"), rows, delimiter=",",
                   fmt="%.8g", header="time_min,count,area_um2,density_mm2", comments="")
        print(path, "initial / final", rows[0][1], rows[-1][1], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--all-frames", action="store_true")
    parser.add_argument("--phase", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = read_yaml("comparison.yaml")
    start = time.monotonic()
    paths = sorted((args.cache / "data").glob("*/island*"))
    if len(paths) != 8:
        raise ValueError("Run archive.py first")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        folder = "segments_phase" if args.phase else "segments"
        support = read_yaml("phase.yaml") if args.phase else None
        jobs = [pool.submit(process, path, args.cache / folder / path.parent.name / path.name,
                            cfg, args.all_frames, support) for path in paths]
        for job in jobs:
            job.result()
    print(f"Elapsed: {time.monotonic()-start:.1f}s")


if __name__ == "__main__":
    main()
