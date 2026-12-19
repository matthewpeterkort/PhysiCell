"""Tests for snapshot-based spheroid readouts."""

import json
import math
import struct

import numpy as np
import pytest
from physicell import Snapshot

from examples.tumor_biology.spheroid_readout import (
    hypoxic_radius_from_fields,
    cycling_mask,
    hypoxic_radius,
    inhibited_radius,
    necrotic_radius,
    oxygen_percent,
    read_snapshot,
    region_radius,
)


def write_mat(path, data):
    rows, width = data.shape
    dtype = np.dtype(data.dtype).newbyteorder("<")
    header = struct.pack("<5i", 10 if dtype.itemsize == 4 else 0, width, rows, 0, 2)
    path.write_bytes(header + b"m\0" + np.asarray(data, dtype=dtype).tobytes())


def make_snapshot(tmp_path):
    angles = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
    outer = [(30.0 * math.cos(a), 30.0 * math.sin(a)) for a in angles]
    inner = [(10.0, 0.0), (-10.0, 0.0), (0.0, 10.0), (0.0, -10.0)]
    dead = [(3.0, 0.0), (-3.0, 0.0), (0.0, 3.0), (0.0, -3.0)]
    rows = []
    cell_id = 1
    for x, y in outer:
        rows.append([cell_id, 0, x, y, 0.0, 5.0, 0.0, 0.0, 7.0, 17.0])
        cell_id += 1
    for x, y in inner:
        rows.append([cell_id, 0, x, y, 0.0, 5.0, 0.0, 0.0, 7.0, 18.0])
        cell_id += 1
    for x, y in dead:
        rows.append([cell_id, 0, x, y, 0.0, 5.0, 1.0, 1.0, 101.0, 101.0])
        cell_id += 1
    cells = np.asarray(rows, dtype="<f8")
    write_mat(tmp_path / "cells.mat", cells)
    coords = np.arange(-60.0, 61.0, 20.0)
    n = len(coords) ** 3
    # z has only zero here; coordinates product uses x,y,z lists.
    xyz = []
    for z in [0.0]:
        for y in coords:
            for x in coords:
                xyz.append([x, y, z])
    xyz = np.asarray(xyz, dtype="<f8")
    r = np.hypot(xyz[:, 0], xyz[:, 1])
    oxygen_mM = 0.2 * np.clip((r - 20.0) / 40.0, 0.0, 1.0)
    (tmp_path / "field").write_bytes(np.asarray(oxygen_mM[:, None], dtype="<f8").tobytes())
    meta = {
        "schema_version": 3,
        "simulation_time": 120.0,
        "time_units": "min",
        "cells": {
            "count": len(cells),
            "width": 10,
            "file": "cells.mat",
            "types": [{"id": 0, "name": "tumor"}],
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
            "x_coordinates": coords.tolist(),
            "y_coordinates": coords.tolist(),
            "z_coordinates": [0.0],
            "voxel_volume": 8000.0,
            "units": "micron",
            "bounding_box": [-70, -70, -10, 70, 70, 10],
            "uniform": True,
        },
        "fields": {
            "file": "field",
            "layout": "voxel-major-f64-le",
            "substrates": [{"name": "oxygen", "index": 4, "units": "mM"}],
        },
    }
    (tmp_path / "initial.json").write_text(json.dumps(meta), encoding="utf-8")
    return Snapshot(tmp_path / "initial.json")


def test_geometry_and_phase_helpers():
    radii = np.array([10.0])
    xy = np.zeros((1, 2))
    assert region_radius(xy, radii) == pytest.approx(10.0)
    angles = np.linspace(0, 2 * math.pi, 16, endpoint=False)
    ring = np.column_stack([20.0 * np.cos(angles), 20.0 * np.sin(angles)])
    assert region_radius(ring, np.full(len(ring), 5.0)) == pytest.approx(25.0, abs=2.0)
    model = np.array([7, 7, 7, 0, 0, 1, 1, 2, 5, 6, 101])
    phase = np.array([17, 18, 17, 0, 3, 2, 3, 10, 14, 12, 101])
    dead = np.array([0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1])
    assert cycling_mask(dead, model, phase).tolist() == [True, False, False, True,
                                                          False, True, False, True,
                                                          True, True, False]
    assert oxygen_percent(np.array([0.2]), "mM") == pytest.approx([21.0])
    assert oxygen_percent(np.array([1.32]), "%") == pytest.approx([1.32])


def test_synthetic_snapshot_readout(tmp_path):
    snapshot = make_snapshot(tmp_path)
    result = read_snapshot(snapshot)
    assert result["cell_count"] == 16
    assert result["selected_cell_count"] == 16
    assert result["outer_radius_um"] > 28.0
    assert result["outer_radius_um"] < 40.0
    assert result["inhibited_radius_um"] > 5.0
    assert result["inhibited_radius_um"] < 30.0
    assert result["necrotic_radius_um"] == pytest.approx(8.0)
    assert result["hypoxic_radius_um"] is not None
    assert 15.0 < result["hypoxic_radius_um"] < 35.0


def test_hypoxic_and_inhibited_edge_cases():
    fields = np.array([[0.0, 0.0, 0.0, 1000.0, 20.0],
                       [10.0, 0.0, 0.0, 1000.0, 20.0],
                       [20.0, 0.0, 0.0, 1000.0, 20.0]])
    assert hypoxic_radius(fields, 4, (0.0, 0.0), units="%", threshold_percent=1.32) == 0.0
    radii = np.array([5.0, 10.0, 20.0, 30.0])
    live = np.array([True, True, True, True])
    cycling = np.array([False, False, True, True])
    radius = inhibited_radius(radii, live, cycling, outer_radius=30.0, bins=4)
    assert 5.0 < radius < 25.0
    assert inhibited_radius(radii, live, np.zeros(4, dtype=bool), outer_radius=30.0) == 0.0


def test_equatorial_slice_filters_out_of_plane_cells(tmp_path):
    snapshot = make_snapshot(tmp_path)
    # Edit cells.mat to move one outer cell far in z; slab around z=0 excludes it.
    data = np.frombuffer((tmp_path / "cells.mat").read_bytes()[22:], dtype="<f8").reshape(-1, 10).copy()
    data[0, 4] = 100.0
    write_mat(tmp_path / "cells.mat", data)
    snapshot = Snapshot(tmp_path / "initial.json")
    result = read_snapshot(snapshot, slice_half_width_um=5.0)
    assert result["selected_cell_count"] == 15
    assert result["outer_radius_um"] < 40.0


def test_readout_recovers_known_radial_boundaries():
    angles = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
    radii = np.arange(0.0, 42.0, 2.0)
    xy = np.asarray([[r * math.cos(a), r * math.sin(a)] for r in radii for a in angles])
    radial = np.hypot(xy[:, 0], xy[:, 1])
    live = np.ones(len(xy), dtype=bool)
    cycling = radial >= 25.0
    outer = region_radius(xy, np.ones(len(xy)), center=(0.0, 0.0))
    inhibited = inhibited_radius(radial, live, cycling, outer_radius=outer, bins=40)
    assert abs(inhibited - 25.0) < 3.0

    necrotic_xy = np.asarray([[0.0, 0.0], [10.0, 0.0]])
    necrotic_radii = np.ones(2)
    dead = np.ones(2)
    death_model = np.full(2, 101.0)
    assert necrotic_radius(necrotic_xy, necrotic_radii, dead, death_model, (0.0, 0.0)) == pytest.approx(11.0)

    coords = np.arange(-50.0, 51.0, 1.0)
    field_xy = np.asarray([[x, y] for y in coords for x in coords])
    field_r = np.hypot(field_xy[:, 0], field_xy[:, 1])
    oxygen = np.where(field_r < 20.0, 0.5, 21.0)
    fields = np.column_stack([field_xy, np.zeros(len(field_xy)), np.full(len(field_xy), 1.0), oxygen])
    hypoxic = hypoxic_radius_from_fields(fields, 4, (0.0, 0.0), units="%", bins=60)
    assert abs(hypoxic - 20.0) < 2.0
