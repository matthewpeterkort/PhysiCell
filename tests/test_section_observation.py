"""Section-thickness-aware spheroid observation checks."""

import json
import math
import struct

import numpy as np
import pytest
from physicell import Snapshot

from examples.tumor_biology.section_observation import SectionGeometry, read_section
from examples.tumor_biology.spheroid_readout import read_snapshot


def write_mat(path, data):
    rows, width = data.shape
    dtype = np.dtype(data.dtype).newbyteorder("<")
    header = struct.pack("<5i", 10 if dtype.itemsize == 4 else 0, width, rows, 0, 2)
    path.write_bytes(header + b"m\0" + np.asarray(data, dtype=dtype).tobytes())


def make_multiz_snapshot(tmp_path):
    rows = []
    cell_id = 1
    def add(x, y, z, radius=5.0, dead=0.0, model=7.0, phase=17.0):
        nonlocal cell_id
        rows.append([cell_id, 0.0, x, y, z, radius, dead,
                     101.0 if dead else 0.0, model, phase])
        cell_id += 1
    angles = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
    for angle in angles:
        add(30.0 * math.cos(angle), 30.0 * math.sin(angle), 0.0, dead=1.0, model=101.0, phase=101.0)
    for x, y in ((10.0, 0.0), (-10.0, 0.0), (0.0, 10.0), (0.0, -10.0)):
        add(x, y, 0.0, model=7.0, phase=18.0)
    for angle in angles:
        add(35.0 * math.cos(angle), 35.0 * math.sin(angle), 8.0)
        add(35.0 * math.cos(angle), 35.0 * math.sin(angle), -8.0)
        add(50.0 * math.cos(angle), 50.0 * math.sin(angle), 25.0)
        add(50.0 * math.cos(angle), 50.0 * math.sin(angle), -25.0)
    cells = np.asarray(rows, dtype="<f8")
    write_mat(tmp_path / "cells.mat", cells)
    xy = np.arange(-60.0, 61.0, 20.0)
    zs = (-20.0, 0.0, 20.0)
    xyz = np.asarray([[x, y, z] for z in zs for y in xy for x in xy], dtype="<f8")
    oxygen = np.zeros(len(xyz), dtype="<f8")
    for index, z in enumerate(xyz[:, 2]):
        oxygen[index] = 0.2 if z == 0.0 else 0.0
    (tmp_path / "field").write_bytes(oxygen.astype("<f8")[:, None].tobytes())
    meta = {
        "schema_version": 3,
        "simulation_time": 120.0,
        "time_units": "min",
        "cells": {
            "count": len(cells), "width": 10, "file": "cells.mat",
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
            "x_coordinates": xy.tolist(), "y_coordinates": xy.tolist(),
            "z_coordinates": list(zs), "voxel_volume": 8000.0,
            "units": "micron", "bounding_box": [-70, -70, -30, 70, 70, 30],
            "uniform": True,
        },
        "fields": {"file": "field", "layout": "voxel-major-f64-le",
                   "substrates": [{"name": "oxygen", "index": 4, "units": "mM"}]},
    }
    (tmp_path / "initial.json").write_text(json.dumps(meta), encoding="utf-8")
    return Snapshot(tmp_path / "initial.json")


def test_center_section_matches_existing_slab_readout(tmp_path):
    snapshot = make_multiz_snapshot(tmp_path)
    geometry = SectionGeometry.equatorial(snapshot, 5.0)
    section = read_section(snapshot, geometry, radial_bins=20)
    baseline = read_snapshot(snapshot, center=geometry.center_xyz,
                             slice_half_width_um=5.0, radial_bins=20)
    assert section["selected_cell_count"] == baseline["selected_cell_count"]
    for key in ("outer_radius_um", "inhibited_radius_um", "necrotic_radius_um"):
        assert section[key] == pytest.approx(baseline[key], abs=1e-9)
    assert section["hypoxic_radius_um"] == pytest.approx(baseline["hypoxic_radius_um"], abs=1e-9)
    assert geometry.as_dict()["thickness_um"] == 10.0


def test_cell_inclusion_and_field_inclusion_change_multi_z_readouts(tmp_path):
    snapshot = make_multiz_snapshot(tmp_path)
    center = (0.0, 0.0, 0.0)
    center_geometry = SectionGeometry(center, 5.0, cell_inclusion="center", field_inclusion="center")
    intersect_geometry = SectionGeometry(center, 5.0, cell_inclusion="intersect", field_inclusion="center")
    projection_geometry = SectionGeometry(center, 5.0, cell_inclusion="projection", field_inclusion="center")
    center_result = read_section(snapshot, center_geometry)
    intersect_result = read_section(snapshot, intersect_geometry)
    projection_result = read_section(snapshot, projection_geometry)
    # z=0 ring only vs also z=+/-8 cells vs full projection including z=+/-25.
    assert center_result["selected_cell_count"] == 12
    assert intersect_result["selected_cell_count"] == 28
    assert projection_result["selected_cell_count"] == 44
    assert center_result["outer_radius_um"] < intersect_result["outer_radius_um"] < projection_result["outer_radius_um"]
    # Field center selection picks only z=0 (normoxic, no hypoxic radius);
    # intersecting section at half-thickness 10 includes +/-20 hypoxic layers.
    field_center = SectionGeometry(center, 10.0, cell_inclusion="center", field_inclusion="center")
    field_intersect = SectionGeometry(center, 10.0, cell_inclusion="center", field_inclusion="intersect")
    center_field = read_section(snapshot, field_center)
    intersect_field = read_section(snapshot, field_intersect)
    assert center_field["field_voxel_count"] == 49
    assert intersect_field["field_voxel_count"] == 147
    assert center_field["hypoxic_radius_um"] == pytest.approx(0.0)
    assert intersect_field["hypoxic_radius_um"] > 0.0
    full_field = read_section(snapshot, projection_geometry)
    assert full_field["field_voxel_count"] == 49


def test_section_geometry_validation_and_empty_section():
    with pytest.raises(ValueError, match="center_xyz"):
        SectionGeometry((0.0, 0.0, math.nan), 5.0)
    with pytest.raises(ValueError, match="half_thickness"):
        SectionGeometry((0.0, 0.0, 0.0), 0.0)
    with pytest.raises(ValueError, match="cell_inclusion"):
        SectionGeometry((0.0, 0.0, 0.0), 5.0, cell_inclusion="bad")
    with pytest.raises(ValueError, match="field_inclusion"):
        SectionGeometry((0.0, 0.0, 0.0), 5.0, field_inclusion="bad")
