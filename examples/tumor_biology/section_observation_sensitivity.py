"""Observation sensitivity on a controlled synthetic 3-D spheroid geometry.

Builds a synthetic snapshot from explicit radii and quantifies how slab selection,
center offset, projection, oxygen-conversion and area-equivalent definitions
change observable radii. No empirical data, downloaded files or fitted parameters
are embedded.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np
from physicell import Snapshot

from examples.tumor_biology.spheroid_readout import read_snapshot, region_radius


def _write_mat(path: Path, data: np.ndarray) -> None:
    rows, width = data.shape
    dtype = np.dtype(data.dtype).newbyteorder("<")
    header = struct.pack("<5i", 10 if dtype.itemsize == 4 else 0, width, rows, 0, 2)
    path.write_bytes(header + b"m\0" + np.asarray(data, dtype=dtype).tobytes())


def build_snapshot(path: Path, radii: dict, *, day: int = 8, cell_radius: float = 8.0,
                   n_cells: int = 15000, seed: int = 20260113) -> dict:
    outer_R = radii["outer"]
    inner_R = outer_R - cell_radius
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(n_cells, 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    radial = inner_R * rng.random(n_cells) ** (1.0 / 3.0)
    points = directions * radial[:, None]
    rows = []
    for cell_id, (x, y, z) in enumerate(points, start=1):
        r = math.sqrt(x * x + y * y + z * z)
        dead = 1.0 if r + cell_radius <= radii["necrotic"] else 0.0
        if dead:
            model, phase, death_model = 101.0, 101.0, 101.0
        else:
            model = 7.0
            model_phase = 17.0 if r >= radii["inhibited"] else 18.0
            phase, death_model = model_phase, 0.0
        rows.append([cell_id, 0.0, x, y, z, cell_radius, dead, death_model, model, phase])
    cells = np.asarray(rows, dtype="<f8")
    path.mkdir(parents=True, exist_ok=True)
    _write_mat(path / "cells.mat", cells)
    field_coords = np.arange(-outer_R, outer_R + 0.1, max(10.0, outer_R / 31.0))
    xyz = np.asarray([[x, y, 0.0] for y in field_coords for x in field_coords], dtype="<f8")
    r = np.hypot(xyz[:, 0], xyz[:, 1])
    hyp = radii["hypoxic"]
    if hyp > 0:
        percent = np.where(
            r <= hyp,
            1.32 * (r / hyp) ** 2,
            1.32 + (21.0 - 1.32) * np.clip((r - hyp) / max(outer_R - hyp, 1e-9), 0.0, 1.0),
        )
    else:
        percent = np.full(len(r), 21.0)
    oxygen_mM = percent * 0.2 / 21.0
    (path / "field").write_bytes(np.asarray(oxygen_mM[:, None], dtype="<f8").tobytes())
    meta = {
        "schema_version": 3,
        "simulation_time": day * 24.0 * 60.0,
        "time_units": "min",
        "cells": {
            "count": len(cells), "width": 10, "file": "cells.mat",
            "types": [{"id": 0, "name": "spheroid tumor"}],
            "columns": [
                {"name": "ID", "index": 0, "size": 1},
                {"name": "cell_type", "index": 1, "size": 1},
                {"name": "position", "index": 2, "size": 3},
                {"name": "radius", "index": 5, "size": 1},
                {"name": "dead", "index": 6, "size": 1},
                {"name": "current_death_model", "index": 7, "size": 1},
                {"name": "cycle_model", "index": 8, "size": 1},
                {"name": "current_phase", "index": 9, "size": 1},
            ],
        },
        "mesh": {
            "x_coordinates": field_coords.tolist(), "y_coordinates": field_coords.tolist(),
            "z_coordinates": [0.0], "voxel_volume": 8000.0,
            "units": "micron", "bounding_box": [-outer_R, -outer_R, 0.0, outer_R, outer_R, 0.0],
            "uniform": True,
        },
        "fields": {"file": "field", "layout": "voxel-major-f64-le",
                   "substrates": [{"name": "oxygen", "index": 4, "units": "mM"}]},
    }
    (path / "initial.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return {"cell_count": len(cells), "mean_nearest_spacing_um": None,
            "seeded_cells": n_cells, "time_min": meta["simulation_time"]}


def necrotic_area_equivalent(snapshot: Snapshot, *, slice_half_width_um: float | None = None,
                            center: tuple[float, float, float] | None = None) -> float:
    positions = np.asarray(snapshot.cell_column("position"), dtype=float)
    radii = np.asarray(snapshot.cell_column("radius"), dtype=float)
    dead = np.asarray(snapshot.cell_column("dead"), dtype=float)
    cycle_model = np.asarray(snapshot.cell_column("cycle_model"), dtype=float)
    selected = np.ones(len(positions), dtype=bool)
    if slice_half_width_um is not None:
        z_center = float(center[2]) if center is not None else float(np.median(positions[:, 2]))
        selected = np.abs(positions[:, 2] - z_center) <= slice_half_width_um
    mask = selected & (dead > 0.0) & (cycle_model == 101.0)
    if not mask.any():
        return 0.0
    center_xy = (float(center[0]), float(center[1])) if center is not None else None
    return region_radius(positions[mask, :2], radii[mask], center=center_xy,
                         circle_segments=24)


def summarize_sensitivity(snapshot: Snapshot, predicted: dict, observed: dict, *,
                          condition: str = "synthetic geometry", day: int = 8) -> dict:
    projection = read_snapshot(snapshot, radial_bins=60)
    widths = [1.0, 5.0, 10.0, 20.0, 40.0, 80.0]
    offsets = [0.0, 10.0, 20.0, 40.0, 80.0]
    by_width = {}
    for width in widths:
        result = read_snapshot(snapshot, slice_half_width_um=width, radial_bins=60)
        by_width[str(width)] = {
            "selected_cell_count": result["selected_cell_count"],
            "outer_radius_um": result["outer_radius_um"],
            "inhibited_radius_um": result["inhibited_radius_um"],
            "necrotic_radius_um": result["necrotic_radius_um"],
            "hypoxic_radius_um": result["hypoxic_radius_um"],
            "delta_from_projection_um": {
                key: result[f"{key}_radius_um"] - projection[f"{key}_radius_um"]
                for key in ("outer", "inhibited", "necrotic", "hypoxic")
                if result[f"{key}_radius_um"] is not None and projection[f"{key}_radius_um"] is not None
            },
        }
    by_offset = {}
    for offset in offsets:
        result = read_snapshot(snapshot, slice_half_width_um=10.0,
                               center=(0.0, 0.0, offset), radial_bins=60)
        by_offset[str(offset)] = {
            "selected_cell_count": result["selected_cell_count"],
            "outer_radius_um": result["outer_radius_um"],
            "inhibited_radius_um": result["inhibited_radius_um"],
            "necrotic_radius_um": result["necrotic_radius_um"],
            "delta_from_equatorial_um": {
                key: result[f"{key}_radius_um"] - by_width["10.0"][f"{key}_radius_um"]
                for key in ("outer", "inhibited", "necrotic")
            },
        }
    all_values = {}
    for readout in ("outer", "inhibited", "necrotic"):
        vals = [item[f"{readout}_radius_um"] for item in by_width.values()]
        vals += [item[f"{readout}_radius_um"] for item in by_offset.values()]
        all_values[readout] = {"min_um": min(vals), "max_um": max(vals), "range_um": max(vals) - min(vals)}
    residuals = {
        readout: predicted[readout] - observed[readout]
        for readout in ("outer", "inhibited", "necrotic", "hypoxic")
    }
    can_explain = {
        readout: abs(residuals[readout]) <= all_values.get(readout, {}).get("range_um", 0.0)
        for readout in ("outer", "inhibited", "necrotic")
    }
    plausible = {}
    for readout in ("outer", "inhibited", "necrotic"):
        vals = [by_width[str(width)][f"{readout}_radius_um"] for width in (5.0, 10.0, 20.0, 40.0)]
        plausible[readout] = {
            "min_um": min(vals), "max_um": max(vals), "range_um": max(vals) - min(vals),
            "can_explain_residual": abs(residuals[readout]) <= max(vals) - min(vals),
        }
    nominal = by_width["10.0"]
    nominal_delta = {
        key: nominal[f"{key}_radius_um"] - projection[f"{key}_radius_um"]
        for key in ("outer", "inhibited", "necrotic")
    }
    oxygen_sensitivity = {}
    for o2_mM in (0.18, 0.19, 0.20, 0.21, 0.22):
        result = read_snapshot(
            snapshot, slice_half_width_um=10.0,
            normoxia_o2_mM=o2_mM, radial_bins=60)
        oxygen_sensitivity[f"{o2_mM:.2f}"] = result["hypoxic_radius_um"]
    outer_definition = {}
    positions = np.asarray(snapshot.cell_column("position"), dtype=float)
    radii = np.asarray(snapshot.cell_column("radius"), dtype=float)
    center_xy = positions[:, :2].mean(axis=0)
    z_mid = float(np.median(positions[:, 2]))
    for width in (5.0, 10.0, 20.0, 40.0):
        selected = np.abs(positions[:, 2] - z_mid) <= width
        max_extent = float(np.max(np.hypot(
            positions[selected, 0] - center_xy[0],
            positions[selected, 1] - center_xy[1],
        ) + radii[selected]))
        area_radius = by_width[str(width)]["outer_radius_um"]
        outer_definition[str(width)] = {
            "area_equivalent_um": area_radius,
            "max_extent_baseline_um": max_extent,
            "max_extent_minus_area_um": max_extent - area_radius,
            "observed_outer_um": observed["outer"],
            "residual_area_equivalent_um": area_radius - observed["outer"],
            "residual_max_extent_um": max_extent - observed["outer"],
        }
    necrotic_definition = {}
    for width in (5.0, 10.0, 20.0, 40.0):
        area_radius = necrotic_area_equivalent(snapshot, slice_half_width_um=width)
        max_extent = by_width[str(width)]["necrotic_radius_um"]
        necrotic_definition[str(width)] = {
            "max_dead_cell_extent_um": max_extent,
            "area_equivalent_um": area_radius,
            "area_minus_max_extent_um": area_radius - max_extent,
            "observed_necrotic_um": observed["necrotic"],
            "residual_max_extent_um": max_extent - observed["necrotic"],
            "residual_area_equivalent_um": area_radius - observed["necrotic"],
        }
    return {
        "outer_definition_sensitivity": outer_definition,
        "necrotic_definition_sensitivity": necrotic_definition,
        "oxygen_normoxia_conversion_sensitivity_um": oxygen_sensitivity,
        "geometry": {
            "condition": condition,
            "day": day,
            "time_min": snapshot.simulation_time,
            "predicted_radii_um": predicted,
            "observed_radii_um": observed,
            "residuals_model_minus_observed_um": residuals,
        },
        "projection_baseline_um": {key: projection[f"{key}_radius_um"] for key in ("outer", "inhibited", "necrotic", "hypoxic")},
        "nominal_10um_slab_minus_projection_um": nominal_delta,
        "plausible_centered_slice_5_to_40um": plausible,
        "by_slice_half_width_um": by_width,
        "by_section_center_offset_um_at_half_width_10": by_offset,
        "range_across_section_selection_um": all_values,
        "section_selection_can_explain_residual_across_extreme_tests": can_explain,
        "section_selection_can_explain_residual_with_5_to_40um_centered_slice": {
            key: value["can_explain_residual"] for key, value in plausible.items()
        },
    }
