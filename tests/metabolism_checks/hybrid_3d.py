"""Classify cell transitions across a snapshot mesh."""

from physicell import Snapshot


def in_mesh(snapshot: Snapshot, position) -> bool:
    bounds = snapshot.mesh.bounding_box
    return all(bounds[axis] <= float(position[axis]) <= bounds[axis + 3]
               for axis in range(3))


def voxel_coordinates(snapshot: Snapshot, position) -> tuple[int, int, int]:
    if not in_mesh(snapshot, position):
        raise ValueError("Position is outside the snapshot mesh")
    axes = snapshot.mesh.coordinates
    bounds = snapshot.mesh.bounding_box
    coordinates = []
    for axis, value, centers in zip(range(3), position, axes):
        if len(centers) == 1:
            index = 0
        else:
            spacing = (bounds[axis + 3] - bounds[axis]) / len(centers)
            index = int((float(value) - bounds[axis]) / spacing)
            index = min(max(index, 0), len(centers) - 1)
        coordinates.append(index)
    return tuple(coordinates)


def mesh_transition_events(frames: list[Snapshot]) -> dict:
    """Classify stable-ID transitions using mesh bounds, not clamping."""
    crossings = []
    exits = []
    reentries = []
    for before, after in zip(frames, frames[1:]):
        rows_before = {int(cell_id): row for row, cell_id in enumerate(before.cell_column("ID"))}
        for row_after, cell_id in enumerate(after.cell_column("ID")):
            cell_id = int(cell_id)
            if cell_id not in rows_before:
                continue
            row_before = rows_before[cell_id]
            source_position = before.cell_column("position")[row_before]
            target_position = after.cell_column("position")[row_after]
            source_inside = in_mesh(before, source_position)
            target_inside = in_mesh(after, target_position)
            event = {
                "ID": cell_id,
                "time_before_min": float(before.simulation_time),
                "time_after_min": float(after.simulation_time),
            }
            if source_inside and target_inside:
                source = voxel_coordinates(before, source_position)
                target = voxel_coordinates(after, target_position)
                if source != target:
                    crossings.append({**event, "from_voxel": list(source), "to_voxel": list(target)})
            elif source_inside and not target_inside:
                exits.append({**event, "from_voxel": list(voxel_coordinates(before, source_position))})
            elif not source_inside and target_inside:
                reentries.append({**event, "to_voxel": list(voxel_coordinates(after, target_position))})
    return {"crossings_by_id": crossings, "exits_by_id": exits, "reentries_by_id": reentries}
