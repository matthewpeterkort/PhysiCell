"""Explicit section-thickness-aware spheroid observation from snapshots.

This utility makes the observation geometry explicit: section center, physical
half-thickness, whether cells are selected by center or by sphere-slab
intersection, and whether field voxels are selected by center or section-voxel
overlap. Readouts reuse the conventions in
``examples/tumor_biology/spheroid_readout.py``: outer area-equivalent convex
hull radius, inhibited 20% live-cycling crossing, necrotic radius from model 101
dead cells, and hypoxic radius at an explicit oxygen threshold.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from examples.tumor_biology.spheroid_readout import (
    cycling_mask,
    hypoxic_radius_from_fields,
    inhibited_radius,
    necrotic_radius,
    region_radius,
)


@dataclass(frozen=True)
class SectionGeometry:
    """Explicit section observation assumptions.

    ``center_xyz`` is in microns. ``half_thickness_um`` is half the physical
    section thickness. ``cell_inclusion`` selects cell centers within the slab,
    spheres intersecting the slab, or a full projection. ``field_inclusion``
    selects field voxel centers within the slab or any voxel whose z-extent
    intersects the slab.
    """

    center_xyz: tuple[float, float, float]
    half_thickness_um: float
    cell_inclusion: Literal["center", "intersect", "projection"] = "center"
    field_inclusion: Literal["center", "intersect"] = "center"

    def __post_init__(self) -> None:
        if len(self.center_xyz) != 3 or not all(
                isinstance(value, (int, float)) and math.isfinite(value) for value in self.center_xyz):
            raise ValueError("center_xyz must contain three finite coordinates")
        if (isinstance(self.half_thickness_um, bool)
                or not isinstance(self.half_thickness_um, (int, float))
                or not math.isfinite(self.half_thickness_um) or self.half_thickness_um <= 0):
            raise ValueError("half_thickness_um must be finite and positive")
        if self.cell_inclusion not in ("center", "intersect", "projection"):
            raise ValueError("Unknown cell_inclusion")
        if self.field_inclusion not in ("center", "intersect"):
            raise ValueError("Unknown field_inclusion")

    @classmethod
    def equatorial(cls, snapshot, half_thickness_um: float, *,
                   center_xyz: tuple[float, float, float] | None = None,
                   cell_inclusion: Literal["center", "intersect", "projection"] = "center",
                   field_inclusion: Literal["center", "intersect"] = "center") -> SectionGeometry:
        """Build a section at the supplied center or the snapshot cell median/mean."""
        if center_xyz is None:
            positions = np.asarray(snapshot.cell_column("position"), dtype=float)
            if len(positions) == 0:
                center_xyz = (0.0, 0.0, 0.0)
            else:
                center_xyz = (float(positions[:, 0].mean()),
                              float(positions[:, 1].mean()),
                              float(np.median(positions[:, 2])))
        return cls(tuple(float(value) for value in center_xyz), float(half_thickness_um),
                   cell_inclusion, field_inclusion)

    def as_dict(self) -> dict[str, Any]:
        return {
            "center_xyz_um": list(self.center_xyz),
            "half_thickness_um": float(self.half_thickness_um),
            "thickness_um": 2.0 * float(self.half_thickness_um),
            "cell_inclusion": self.cell_inclusion,
            "field_inclusion": self.field_inclusion,
        }


def _has_column(snapshot, name: str) -> bool:
    return any(item.get("name") == name for item in snapshot.metadata["cells"]["columns"])


def _field_z_spacing(snapshot) -> float:
    coordinates = np.asarray(snapshot.mesh.coordinates[2], dtype=float)
    unique = np.unique(coordinates)
    if len(unique) <= 1:
        return 0.0
    return float(np.median(np.diff(unique)))


def _hypoxic_readout(snapshot, geometry: SectionGeometry, center_xy: tuple[float, float], *,
                     threshold_percent: float, normoxia_o2_mM: float,
                     normoxia_o2_percent: float, bins: int) -> tuple[float | None, int]:
    match = next((item for item in snapshot.substrates if item.name.lower() == "oxygen"), None)
    if match is None:
        return None, 0
    metadata = next(item for item in snapshot.metadata["fields"]["substrates"]
                    if item["name"] == match.name)
    column = int(metadata.get("index", 4))
    fields = snapshot.fields()
    if len(fields) == 0:
        return None, 0
    z = fields[:, 2]
    if geometry.field_inclusion == "center":
        tolerance = geometry.half_thickness_um
    else:
        tolerance = geometry.half_thickness_um + 0.5 * _field_z_spacing(snapshot)
    selected = np.abs(z - geometry.center_xyz[2]) <= tolerance
    selected_fields = fields[selected]
    if len(selected_fields) == 0:
        return None, 0
    radius = hypoxic_radius_from_fields(
        selected_fields, column, center_xy,
        threshold_percent=threshold_percent,
        normoxia_o2_mM=normoxia_o2_mM,
        normoxia_o2_percent=normoxia_o2_percent,
        units=match.units or "mM", bins=bins)
    return float(radius), int(len(selected_fields))


def read_section(snapshot, geometry: SectionGeometry, *,
                 oxygen_threshold_percent: float = 1.32,
                 normoxia_o2_mM: float = 0.2,
                 normoxia_o2_percent: float = 21.0,
                 cycling_threshold: float = 0.20,
                 radial_bins: int = 60) -> dict[str, Any]:
    """Read spheroid observables under explicit section and threshold assumptions."""
    if not isinstance(geometry, SectionGeometry):
        raise TypeError("geometry must be a SectionGeometry")
    if radial_bins < 2:
        raise ValueError("radial_bins must be at least two")
    positions_all = np.asarray(snapshot.cell_column("position"), dtype=float)
    count = len(positions_all)
    result = {
        "time_min": snapshot.simulation_time,
        "cell_count": int(count),
        "section": geometry.as_dict(),
    }
    if count == 0:
        result.update({
            "selected_cell_count": 0, "live_count": 0, "necrotic_cell_count": 0,
            "field_voxel_count": 0,
            "center_x_um": float(geometry.center_xyz[0]),
            "center_y_um": float(geometry.center_xyz[1]),
            "center_z_um": float(geometry.center_xyz[2]),
            "outer_radius_um": 0.0, "inhibited_radius_um": 0.0,
            "necrotic_radius_um": 0.0, "hypoxic_radius_um": None,
        })
        return result
    radii_all = (np.asarray(snapshot.cell_column("radius"), dtype=float)
                 if _has_column(snapshot, "radius") else np.zeros(count))
    dead_all = (np.asarray(snapshot.cell_column("dead"), dtype=float)
                if _has_column(snapshot, "dead") else np.zeros(count))
    cycle_model_all = (np.asarray(snapshot.cell_column("cycle_model"), dtype=float)
                       if _has_column(snapshot, "cycle_model") else None)
    phase_all = (np.asarray(snapshot.cell_column("current_phase"), dtype=float)
                 if _has_column(snapshot, "current_phase") else None)
    distance_z = np.abs(positions_all[:, 2] - geometry.center_xyz[2])
    if geometry.cell_inclusion == "center":
        selected = distance_z <= geometry.half_thickness_um
    elif geometry.cell_inclusion == "intersect":
        selected = distance_z <= geometry.half_thickness_um + radii_all
    else:
        selected = np.ones(count, dtype=bool)
    selected_count = int(np.sum(selected))
    if selected_count == 0:
        raise ValueError("section contains no cells")
    positions = positions_all[selected]
    radii = radii_all[selected]
    dead = dead_all[selected]
    cycle_model = cycle_model_all[selected] if cycle_model_all is not None else None
    phase = phase_all[selected] if phase_all is not None else None
    center_xy = (float(geometry.center_xyz[0]), float(geometry.center_xyz[1]))
    xy = positions[:, :2]
    outer = region_radius(xy, radii, center=center_xy)
    radial = np.hypot(xy[:, 0] - center_xy[0], xy[:, 1] - center_xy[1])
    live = dead <= 0.0
    cycling = cycling_mask(dead, cycle_model, phase)
    inhibited = inhibited_radius(radial, live, cycling, outer,
                                 threshold=cycling_threshold, bins=radial_bins)
    necrotic_mask = ((dead > 0.0) & (cycle_model == 101.0)
                     if cycle_model is not None else np.zeros(len(dead), dtype=bool))
    necrotic = (necrotic_radius(xy, radii, dead, cycle_model, center_xy)
                if necrotic_mask.any() else 0.0)
    hypoxic, field_count = _hypoxic_readout(
        snapshot, geometry, center_xy,
        threshold_percent=oxygen_threshold_percent,
        normoxia_o2_mM=normoxia_o2_mM,
        normoxia_o2_percent=normoxia_o2_percent,
        bins=radial_bins)
    result.update({
        "selected_cell_count": selected_count,
        "live_count": int(np.sum(live)),
        "necrotic_cell_count": int(np.sum(necrotic_mask)),
        "field_voxel_count": field_count,
        "center_x_um": center_xy[0], "center_y_um": center_xy[1],
        "center_z_um": float(geometry.center_xyz[2]),
        "outer_radius_um": float(outer),
        "inhibited_radius_um": float(inhibited),
        "necrotic_radius_um": float(necrotic),
        "hypoxic_radius_um": hypoxic,
    })
    return result
