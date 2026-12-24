"""Rendering checks use two analytic circular segments, with no simulation."""

import math

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")


class TwoCells:
    simulation_time = 10.0
    time_units = "min"
    space_units = "micron"

    def __init__(self):
        area = 100 * (math.pi-math.acos(.6)) + 48
        self.data = dict(position=np.array([[-6, 0, 0], [6, 0, 0], [0, 1, 0]]),
                         total_volume=np.array([1200, 1000, 50]), sheet_area_um2=np.array([area, area, 0]),
                         cell_type=np.array([1, 2, 1]), dead=np.zeros(3),
                         ID=np.arange(2**55, 2**55+3, dtype=np.uint64), signal=np.array([.2, .4, .8]))

    def cell_column(self, key):
        return self.data[key]


def test_shared_face_and_exact_cell_metadata(tmp_path):
    from physicell.visualization import sheet_mesh

    snap = TwoCells()
    mesh = sheet_mesh(snap, 10, "signal")
    assert mesh.n_open_edges == 0
    assert mesh.volume == pytest.approx(2200., rel=1e-6)
    assert mesh.field_data["simulation_time"].item() == 10
    ids = snap.data["ID"]
    path = tmp_path/"cells.vtp"
    mesh.save(path)
    saved = pv.read(path)
    np.testing.assert_array_equal(np.unique(saved.cell_data["ID"]), ids[:2])
    for i in range(2):
        region = saved.extract_cells(saved.cell_data["ID"] == ids[i])
        assert np.all(region.cell_data["signal"] == snap.data["signal"][i])
        face = region.points[abs(region.points[:, 0]) < 1e-10]
        assert np.allclose(np.sort(face[:, 1]), [-8., -8., 8., 8.])
        top = region.points[region.points[:, 2] > 0]
        assert np.ptp(top[:, 2]) == 0
        centroid = top[:, :2].mean(axis=0)
        xy = top[:, :2] - centroid
        x, y = xy[np.argsort(np.arctan2(xy[:, 1], xy[:, 0]))].T
        drawn = (x @ np.roll(y, -1) - y @ np.roll(x, -1))/2
        assert drawn * top[0, 2] == pytest.approx(snap.data["total_volume"][i])
    flat = sheet_mesh(snap, 10, height_um=5)
    assert flat.bounds[4:] == (0., 5.)


def test_isolated_disk_and_wrong_support():
    from physicell.visualization import sheet_mesh

    snap = TwoCells()
    with pytest.raises(ValueError, match="radius_um"):
        sheet_mesh(snap, 20)
    snap.data["sheet_area_um2"][:] = [100*math.pi, 0, 0]
    mesh = sheet_mesh(snap, 10)
    assert mesh.n_open_edges == 0
    assert mesh.volume == pytest.approx(1200.)
