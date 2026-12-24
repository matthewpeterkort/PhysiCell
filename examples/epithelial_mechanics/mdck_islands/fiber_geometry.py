"""Separate interior gaps from rim retreat and quantify the opening mask mismatch."""

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile
import yaml
from archive import read_yaml
from fiber_forces import traction_map
from fields import disk_union, radial_profile
from measure import read_frames
from report import table
from scipy.ndimage import binary_fill_holes, map_coordinates
from scipy.spatial import cKDTree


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


def register(cells, reach, mask, pixel, *, raster=False):
    # Use the opening image only. No dynamics, force fields or outcomes enter this transform.
    target = (1+np.array(np.nonzero(mask)[::-1]).mean(axis=1))*pixel
    center = np.average(cells[:, :2], axis=0, weights=cells[:, 2])
    union = (disk_union(cells[:, :2], np.full(len(cells), np.pi*reach**2), pixel)
             if raster else sheet_area(cells[:, :2], reach))
    scale = float(np.sqrt(mask.sum()*pixel**2/union))
    return center, target, scale


def estimate(cache, batch, control, out):
    cfg = {**read_yaml("comparison.yaml"), **read_yaml("measurement.yaml")}
    cases = json.loads((cache/batch/"manifest.json").read_text())["cases"]
    rows = []
    for name, case in cases.items():
        if case["control"] != control or case["seed"] != cfg["seeds"][0]:
            continue
        arm, island = case["arm"], case["island"]
        if island not in read_yaml("fibers.yaml")["development"]:
            raise ValueError("Development diagnosis cannot include reserve islands")
        cells = np.loadtxt(cache/"segments_phase"/arm/island/f"cells_{case['prominence']}.csv",
                           delimiter=",", skiprows=1)
        opening = tifffile.imread(cache/"data"/arm/island/"domain.tif", key=0) > 0
        with np.load(cache/"fiber-grids"/f"{arm}-{island}.npz") as g:
            x, y, masks = g["x"], g["y"], g["masks"]
        pixel = cfg["pixel_um"]
        model = yaml.load((cache/"inputs"/batch/f"{name}.yaml").read_text(), Loader=yaml.CSafeLoader)
        reach = model["finite_voronoi"]["radius_um"]
        origin, target, scale = register(cells, reach, opening, pixel, raster=True)
        indices = [((grid*pixel-t)/scale+o-grid[0, 0]*pixel)/(pixel*cfg["traction_step_px"])
                   for grid, o, t in zip((y, x), origin[::-1], target[::-1], strict=True)]
        for k, frame in enumerate(read_frames(cache/batch/name, cfg)):
            if k not in (0, 1, len(masks)//2, len(masks)-1):
                continue
            p = frame.cell_column("position")[:, :2].astype(float)
            step = cfg["segmentation"]["block_px"]*pixel
            lo, hi = p.min(0)-2*reach, p.max(0)+2*reach
            xx, yy = np.meshgrid(np.arange(lo[0], hi[0], step), np.arange(lo[1], hi[1], step))
            d = cKDTree(p).query(np.stack([xx, yy], -1), distance_upper_bound=reach)[0]
            occupied = np.isfinite(d)
            gaps = (binary_fill_holes(occupied).sum()-occupied.sum())*step**2
            area = frame.cell_column("sheet_area_um2").sum(dtype=float)
            radius = np.sqrt(area/np.pi)
            filled = np.sqrt((area+gaps)/np.pi)
            if k == 0:
                before, exterior = radius, filled
            field, _ = traction_map(frame, p, model, x, y, cfg)
            # Rebin only to diagnose geometric sensitivity. Never send this field to the scorer.
            shifted = map_coordinates(field, indices, order=1)
            actual = radial_profile(field, x, y, masks[k], cfg, True)[-1]
            alternative = radial_profile(shifted, x, y, masks[k], cfg, True)[-1]
            rows.append(dict(arm=arm, island=island, time_min=round(frame.simulation_time),
                             radius_change_um=radius-before, exterior_change_um=filled-exterior,
                             new_void_um=filled-exterior-radius+before, shift_x_um=target[0]-origin[0],
                             shift_y_um=target[1]-origin[1], scale=scale, edge_pa=actual,
                             registration_diagnostic_pa=alternative,
                             mean_drag=frame.cell_column("sheet_drag_pN_min_per_um").mean()))
    table(out, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("batch")
    parser.add_argument("control")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    estimate(args.cache, args.batch, args.control, args.output)
