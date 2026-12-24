"""Build a native model from one opening image in the MDCK density experiment."""

import argparse
import hashlib
from copy import deepcopy
from math import tau
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import tifffile
from physicell import Model
from physicell.composition.sources import read_input
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import h_minima
from skimage.segmentation import watershed

EXPERIMENT = Path(__file__).with_name("experiment.yaml")


def opening_images(archive, island, spec):
    digest = hashlib.md5(usedforsecurity=False)
    with archive.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    if archive.stat().st_size != spec["bytes"] or digest.hexdigest() != spec["md5"]:
        raise ValueError(f"Unexpected Figshare archive {archive}")
    with ZipFile(archive) as data:
        root, = [Path(name).parent for name in data.namelist() if name.endswith(f"/{island}/domain.tif")]
        with data.open(f"{root}/domain.tif") as source:
            mask = tifffile.imread(source, key=0) > 0
        with data.open(f"{root}/c2_{island}.tif") as source:
            return tifffile.imread(source, key=0), mask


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


def segment(image, mask, cfg):
    params = cfg["segmentation"]
    prominence = params["prominence_log"]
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
    # Match the precision of the original coordinate exports.
    return np.round(cells, 9)


def support_radius(cells, support, cfg, params):
    block = cfg["segmentation"]["block_px"]
    regions, _ = ndi.label(support[::block, ::block])
    region = 1 + np.argmax(np.bincount(regions.ravel())[1:])
    stride = params["sample_stride_px"]
    if stride <= 0 or stride % block:
        raise ValueError("Sample stride must be a positive multiple of the segmentation block")
    step = stride // block
    y, x = np.nonzero(regions[::step, ::step] == region)
    points = (np.c_[x, y] * stride + 1) * cfg["pixel_um"]
    distances, _ = cKDTree(cells[:, :2]).query(points)
    return float(np.quantile(distances, params["support_quantile"]))


def free_arcs(points, radius):
    """Return the owner, start and end angles of every exposed circular arc."""
    arcs = [[] for _ in points]
    pairs = cKDTree(points).query_pairs(2*radius, output_type="ndarray")
    i, j = pairs.T
    offsets = points[j]-points[i]
    distances = np.linalg.norm(offsets, axis=1)
    if np.any(distances == 0):
        raise ValueError("Coincident sheet centers")
    angles = np.arctan2(offsets[:, 1], offsets[:, 0])
    width = np.arccos(np.minimum(distances/(2*radius), 1.))
    turn = 2*np.pi
    for a, b, angle, delta in zip(i, j, angles, width, strict=True):
        for owner, direction in ((a, angle), (b, angle+np.pi)):
            start, end = (direction-delta) % turn, (direction+delta) % turn
            if start > end:
                arcs[owner].extend(((0., end), (start, turn)))
            else:
                arcs[owner].append((start, end))
    for i, blocked in enumerate(arcs):
        cursor = 0.
        for a, b in sorted(blocked):
            if a > cursor:
                yield i, cursor, a
            cursor = max(cursor, b)
        if cursor < turn:
            yield i, cursor, turn


def sheet_area(points, radius):
    """Integrate (x dy − y dx)/2 over the free boundary, including holes."""
    local = points-points.mean(axis=0)
    i, lo, hi = (np.asarray(a) for a in zip(*free_arcs(local, radius), strict=True))
    x, y = local[i].T
    return radius/2 * (radius*(hi-lo) + x*(np.sin(hi)-np.sin(lo)) + y*(np.cos(lo)-np.cos(hi))).sum()


def opening_geometry(image, mask, cfg, params):
    """Register the phase estimate using only the initial mask area and centroid."""
    support = phase_support(image, mask, cfg, params)
    cells = segment(image, support, cfg)
    reach = support_radius(cells, support, cfg, params) * params["reach_factor"]
    pixel = cfg["pixel_um"]
    area = mask.sum() * pixel**2
    target = (1 + np.array(np.nonzero(mask)[::-1]).mean(axis=1)) * pixel
    center = np.average(cells[:, :2], axis=0, weights=cells[:, 2])
    scale = float(np.sqrt(area / sheet_area(cells[:, :2], reach)))
    cells[:, :2] = (cells[:, :2] - center) * scale + target
    cells[:, 2] *= area / cells[:, 2].sum()
    return cells, reach * scale


def apply_control(model, changes):
    for key, value in changes.items():
        if key not in model:
            raise KeyError(f"Unknown model control {key}")
        if isinstance(value, dict):
            apply_control(model[key], value)
        else:
            model[key] = value


def experiment(path=EXPERIMENT):
    data = dict(model={}, protocol={}, observation={}, sources={})
    overrides = read_input(path, shared=data)
    apply_control(data["model"], overrides)
    return data


def model_from_image(image, mask, seed, data):
    protocol, cfg = data["protocol"], data["observation"]
    model = deepcopy(data["model"])
    fraction = protocol["bundled_fraction"]
    if not 0 <= fraction <= 1 or protocol["migration_reference_area_um2"] <= 0:
        raise ValueError("Expected a fraction in [0, 1] and a positive reference area")
    cells, radius = opening_geometry(image, mask, cfg, protocol["registration"])
    model["finite_voronoi"]["radius_um"] = radius
    x, y = np.average(cells[:, :2], axis=0, weights=cells[:, 2])
    model["plate_surface"]["coating_disk"].update(center_x_um=float(x), center_y_um=float(y),
                                                   radius_um=float(np.sqrt(cells[:, 2].sum() / np.pi)))
    model["options"]["random_seed"] = seed
    ordinary, bundled = model["cell_definitions"]
    state, angle = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    assignments = state.random(len(cells)) < fraction
    headings = angle.uniform(0, tau, len(cells))
    rows = []
    for (x, y, area), strong, heading in zip(cells.tolist(), assignments, headings, strict=True):
        definition = bundled if strong else ordinary
        phenotype = definition["phenotype"]
        spread = phenotype["spreading"]
        height = cfg["layer_height_um"]
        if not spread["minimum_height_um"] == spread["maximum_height_um"] == height:
            raise ValueError("This initialization assumes a sheet of fixed height")
        speed = phenotype["motility"]["speed"] * area / protocol["migration_reference_area_um2"]
        rows.append(dict(position_um=[x, y, 0], cell_type=definition["name"], volume_um3=area * height,
                         behaviors={"migration speed": speed}, motility_angle_rad=float(heading)))
    model["initial_conditions"] = {"cell_positions": {"enabled": True, "cells": rows}}
    result = Model(settings=model)
    result.validate()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, help="Directory containing the Figshare ZIP downloads")
    parser.add_argument("density", choices=("low", "high"))
    parser.add_argument("island")
    parser.add_argument("seed", type=int)
    parser.add_argument("output", type=Path, help="Resolved native input for project_gpu")
    parser.add_argument("--experiment", default=EXPERIMENT, help="experiment.yaml or experiment.yaml#control")
    args = parser.parse_args()
    data = experiment(args.experiment)
    protocol = data["protocol"]
    if args.island not in protocol["development"] + protocol["reserved"] or args.seed not in protocol["seeds"]:
        parser.error("Choose an island and seed listed in the experiment protocol")
    archive = data["sources"]["files"][args.density]
    image, mask = opening_images(args.archives / archive["name"], args.island, archive)
    model = model_from_image(image, mask, args.seed, data)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(model.to_yaml())


if __name__ == "__main__":
    main()
