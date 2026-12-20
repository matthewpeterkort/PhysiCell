"""Checks for classifying 3D cell crossings, exits, and reentries."""


import numpy as np
from metabolism_checks import hybrid_3d as hybrid


def test_mesh_transition_readout_distinguishes_crossings_exits_reentries():
    from types import SimpleNamespace

    class FakeFrame:
        def __init__(self, time, positions):
            self.simulation_time = time
            self._positions = np.asarray(positions, dtype=float)
            self._ids = np.arange(len(positions), dtype=np.uint64)
            self.mesh = SimpleNamespace(
                bounding_box=[-10.0, -10.0, -10.0, 10.0, 10.0, 10.0],
                coordinates=([-5.0, 5.0], [-5.0, 5.0], [-5.0, 5.0]),
                voxel_volume=1000.0)

        def cell_column(self, name):
            if name == "ID":
                return self._ids
            if name == "position":
                return self._positions
            raise KeyError(name)

    frames = [
        FakeFrame(0.0, [[0.0, 0.0, 0.0]]),
        FakeFrame(1.0, [[20.0, 0.0, 0.0]]),  # exit
        FakeFrame(2.0, [[0.0, 0.0, 0.0]]),   # reentry
        FakeFrame(3.0, [[-8.0, 0.0, 0.0]]),  # genuine in-domain voxel crossing
    ]
    events = hybrid.mesh_transition_events(frames)
    assert len(events["exits_by_id"]) == 1 and events["exits_by_id"][0]["time_before_min"] == 0.0
    assert len(events["reentries_by_id"]) == 1 and events["reentries_by_id"][0]["time_before_min"] == 1.0
    assert len(events["crossings_by_id"]) == 1
    assert events["crossings_by_id"][0]["from_voxel"] == [1, 1, 1]
    assert events["crossings_by_id"][0]["to_voxel"] == [0, 1, 1]
