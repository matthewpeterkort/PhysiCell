"""PyVista datasets for saved simulations. Install with pip install -e '.[viz]'."""

import numpy as np
import pyvista as pv

from .snapshot import Snapshot


def _set_units(dataset: pv.DataSet, snapshot: Snapshot) -> None:
    dataset.field_data["simulation_time"] = [snapshot.simulation_time]
    dataset.field_data["time_units"] = [snapshot.time_units]
    dataset.field_data["space_units"] = [snapshot.space_units]


def cell_cloud(snapshot: Snapshot, *columns: str) -> pv.PolyData:
    """Return one point per cell with stable IDs, radii, type, death flag and requested columns."""
    cloud = pv.PolyData(snapshot.cell_column("position").copy())
    for name in dict.fromkeys(("ID", "radius", "cell_type", "dead", *columns)):
        cloud.point_data[name] = snapshot.cell_column(name).copy()
    _set_units(cloud, snapshot)
    return cloud


def field_grid(snapshot: Snapshot, *substrates: str) -> pv.ImageData:
    """Return the voxel grid with cell-centered concentrations. Select all substrates by default."""
    mesh = snapshot.mesh
    origin = mesh.bounding_box[:3]
    centers = mesh.coordinates
    # A partial last voxel can extend past the configured upper bound.
    spacing = [2 * (axis[0] - start) for axis, start in zip(centers, origin, strict=True)]
    grid = pv.ImageData(dimensions=[len(axis) + 1 for axis in centers], spacing=spacing, origin=origin)
    for name in substrates or (item.name for item in snapshot.substrates):
        grid.cell_data[name] = snapshot.substrate(name).copy()
    _set_units(grid, snapshot)
    return grid


def _footprint(offsets, radius, arc):
    """Intersect a disk with the neighbors' bisector half-planes in local coordinates."""
    if not offsets.size:
        return arc
    d2 = np.einsum("ij,ij->i", offsets, offsets)
    if (d2 == 0).any():
        raise ValueError("Sheet cells need distinct centers")
    # A contact is a finite line on a bisector. Clip its endpoints against
    # every other bisector, then add samples of the surviving free arcs.
    t = offsets[:, ::-1] * [-1, 1] / np.sqrt(d2[:, None])
    dot = t @ offsets.T
    limit = (d2 - offsets @ offsets.T) * .5
    eps = 1e-11 * radius
    parallel = abs(dot) <= eps
    bound = np.divide(limit, dot, out=np.zeros_like(limit), where=~parallel)
    extent = np.sqrt(np.maximum(0., radius**2 - d2/4))
    lower = np.maximum(-extent, np.max(np.where(dot < -eps, bound, -np.inf), axis=1))
    upper = np.minimum(extent, np.min(np.where(dot > eps, bound, np.inf), axis=1))
    keep = (lower < upper) & ~np.any(parallel & (limit < -eps * radius), axis=1)
    rim = arc[np.all(arc @ offsets.T <= d2/2 + eps*radius, axis=1)]
    endpoints = [(offsets/2 + t*s[:, None])[keep] for s in (lower, upper)]
    outline = np.vstack([rim, *endpoints])
    outline = outline[np.argsort(np.arctan2(outline[:, 1], outline[:, 0]))]
    return outline[np.linalg.norm(outline-np.roll(outline, 1, axis=0), axis=1) > eps]


def sheet_mesh(snapshot: Snapshot, radius_um: float, *columns: str,
               height_um: float | None = None, arc_samples: int = 72) -> pv.PolyData:
    """Extrude finite Voronoi footprints on the xy plane, with cell data on each face.

    Use the model's finite_voronoi.radius_um. By default each prism preserves
    the saved volume. Set height_um for a flat layer. Cells outside the sheet
    have zero sheet area and are omitted. No simulated coordinates change.
    """
    if not np.isfinite(radius_um) or radius_um <= 0 or not isinstance(arc_samples, int) or arc_samples < 12:
        raise ValueError("Need a positive support radius and at least 12 arc samples")
    if height_um is not None and not (np.isfinite(height_um) and height_um > 0):
        raise ValueError("height_um must be positive and finite")
    area = snapshot.cell_column("sheet_area_um2").astype(float)
    volume = snapshot.cell_column("total_volume").astype(float)
    position = snapshot.cell_column("position").astype(float)
    active = np.flatnonzero(area > 0)
    if not active.size:
        raise ValueError("No cells with positive sheet area")
    phi = np.arange(arc_samples) * (2*np.pi/arc_samples)
    arc = radius_um * np.column_stack([np.cos(phi), np.sin(phi)])
    bins = {}
    keys = np.floor(position[:, :2]/(2*radius_um)).astype(int)
    for i in active:
        bins.setdefault(tuple(keys[i]), []).append(i)
    vertices, faces, owners = [], [], []
    start = 0
    for i in active:
        bx, by = keys[i]
        near = [j for x in range(bx-1, bx+2) for y in range(by-1, by+2)
                for j in bins.get((x, y), ()) if j != i]
        offsets = position[near, :2] - position[i, :2]
        offsets = offsets[(offsets**2).sum(axis=1) < (2*radius_um)**2]
        xy = _footprint(offsets, radius_um, arc)
        n = len(xy)
        x, y = xy.T
        drawn = (x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2
        if n < 3 or drawn <= 0 or abs(drawn-area[i]) > area[i]*(1e-3 + (2*np.pi/arc_samples)**2/4):
            raise ValueError(f"Cell row {i} does not match saved sheet area. Check radius_um and snapshot.")
        height = height_um if height_um is not None else volume[i]/drawn
        bottom = np.column_stack([xy, np.zeros(n)]) + position[i]
        vertices.extend((bottom, bottom+[0., 0., height]))
        faces.extend((n, *range(start+n-1, start-1, -1), n, *range(start+n, start+2*n)))
        for j in range(n):
            a, b = start+j, start+(j+1)%n
            faces.extend((4, a, b, b+n, a+n))
        owners.extend([i]*(n+2))
        start += 2*n
    mesh = pv.PolyData(np.vstack(vertices), np.asarray(faces, dtype=np.int64))
    for name in dict.fromkeys(("ID", "cell_type", "dead", "sheet_area_um2", "total_volume", *columns)):
        mesh.cell_data[name] = snapshot.cell_column(name)[owners]
    _set_units(mesh, snapshot)
    return mesh
