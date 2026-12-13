"""PyVista datasets for saved simulations. Install with pip install -e '.[viz]'."""

import pyvista as pv

from .snapshot import Snapshot


def _set_units(dataset: pv.DataSet, snapshot: Snapshot) -> None:
    dataset.field_data["simulation_time"] = [snapshot.simulation_time]
    dataset.field_data["time_units"] = [snapshot.time_units]
    dataset.field_data["space_units"] = [snapshot.metadata["mesh"]["units"]]


def cell_cloud(snapshot: Snapshot, *columns: str) -> pv.PolyData:
    """Return one point per cell with stable IDs, radii, type, death flag and requested columns."""
    cloud = pv.PolyData(snapshot.cell_column("position").copy())
    for name in dict.fromkeys(("ID", "radius", "cell_type", "dead", *columns)):
        if name == "attack_target":
            values = snapshot.cell_id_column(name)
        else:
            values = snapshot.cell_column(name)
        cloud.point_data[name] = values.copy()
    _set_units(cloud, snapshot)
    return cloud


def field_grid(snapshot: Snapshot, *substrates: str) -> pv.ImageData:
    """Return the voxel grid with cell-centered concentrations. Select all substrates by default."""
    mesh = snapshot.metadata["mesh"]
    origin = mesh["bounding_box"][:3]
    centers = [mesh[f"{axis}_coordinates"] for axis in "xyz"]
    # A partial last voxel can extend past the configured upper bound.
    spacing = [2 * (axis[0] - start) for axis, start in zip(centers, origin, strict=True)]
    grid = pv.ImageData(dimensions=[len(axis) + 1 for axis in centers], spacing=spacing, origin=origin)
    for name in substrates or (item["name"] for item in snapshot.metadata["fields"]["substrates"]):
        grid.cell_data[name] = snapshot.substrate(name).copy()
    _set_units(grid, snapshot)
    return grid
