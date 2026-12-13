"""Portable snapshot contract checks. These do not require a simulator binary."""

import json
import struct

import numpy as np
import pytest
from physicell import Snapshot


def write_mat(path, data):
    rows, width = data.shape
    header = struct.pack("<5i", 0, width, rows, 0, 2)
    path.write_bytes(header + b"m\0" + np.asarray(data, dtype="<f8").tobytes())


class TestSnapshot:
    @pytest.fixture(autouse=True)
    def setup_snapshot(self, tmp_path):
        self.root = tmp_path
        self.meta = {
            "schema_version": 3,
            "simulation_time": 6.125,
            "time_units": "min",
            "cells": {
                "count": 3,
                "width": 6,
                "file": "cells.mat",
                "types": [{"id": 41}, {"id": 8}],
                "columns": [
                    {"name": "ID", "index": 0, "size": 1},
                    {"name": "cell_type", "index": 1, "size": 1},
                    {"name": "velocity", "index": 2, "size": 3},
                    {"name": "dead", "index": 5, "size": 1},
                ],
            },
            "mesh": {
                "x_coordinates": [5, 15],
                "y_coordinates": [-5, 5],
                "z_coordinates": [0],
                "voxel_volume": 1000,
            },
            "fields": {
                "file": "field",
                "substrates": [
                    {"name": "oxygen", "index": 4},
                    {"name": "signal", "index": 5},
                ],
            },
            "graphs": {"neighbors": "neighbors", "springs": None},
            "graph_layout": "csr-slots-u32-le",
        }
        self.cells = np.array(
            [[501, 8, 1.5, 2.0, 3.0, 0.0], [19, 41, 2.5, 4.0, 5.0, 1.0], [9, 8, 1.5, -0.0, 3.0, 0.0]],
            dtype="<f8",
        )
        self.field = np.array(
            [
                [5, -5, 0, 1000, 11, 12],
                [15, -5, 0, 1000, 21, 22],
                [5, 5, 0, 1000, 31, 32],
                [15, 5, 0, 1000, 41, 42],
            ],
            dtype="<f8",
        )
        write_mat(self.root / "cells.mat", self.cells)

    def snapshot(self):
        path = self.root / "state.json"
        path.write_text(json.dumps(self.meta))
        return Snapshot(path)

    def check_cells(self):
        snapshot = self.snapshot()
        assert snapshot.cells().tobytes() == self.cells.tobytes()
        ids = snapshot.cell_column("ID")
        np.testing.assert_array_equal(ids, self.cells[:, 0].astype("<u8"))
        assert ids.dtype == np.dtype("<u8")
        assert not ids.flags.writeable
        for name, column in [("cell_type", 1), ("velocity", slice(2, 5)), ("dead", 5)]:
            values = snapshot.cell_column(name)
            assert not values.flags.writeable
            assert values.tobytes() == self.cells[:, column].tobytes()

    def test_exact_ids_and_sparse_wide_attack_targets(self):
        ids = np.array([2**53, 2**53 + 1, 2**63 + 7], dtype="<u8")
        attack_ids = [(0, 2**53 + 3)]
        matrix = np.array([[2**53, np.nan], [np.nan, -1], [np.nan, 2**53]], dtype="<f8")
        self.meta["cells"].update(
            count=3,
            width=2,
            columns=[
                {"name": "ID", "index": 0, "size": 1},
                {"name": "attack_target", "index": 1, "size": 1},
            ],
            exact_ids={
                "ID": {"file": "ids.bin", "layout": "u64-le", "count": 3},
                "attack_target": {
                    "file": "attack_ids.bin",
                    "layout": "row-u32-id-u64-le",
                    "count": 1,
                },
            },
        )
        write_mat(self.root / "cells.mat", matrix)
        ids.tofile(self.root / "ids.bin")
        records = np.array(attack_ids, dtype=[("row", "<u4"), ("id", "<u8")])
        records.tofile(self.root / "attack_ids.bin")

        snapshot = self.snapshot()
        np.testing.assert_array_equal(snapshot.cell_column("ID"), ids)
        np.testing.assert_array_equal(snapshot.cell_ids(), ids)
        assert snapshot.cell_column("ID").dtype == np.dtype("<u8")
        np.testing.assert_array_equal(
            snapshot.cell_id_column("attack_target"),
            np.array([2**53 + 3, 2**64 - 1, 2**53], dtype="<u8"),
        )
        assert np.isnan(snapshot.cells()[1:, 0]).all()
        assert np.isnan(snapshot.cell_column("attack_target")[0])
        assert snapshot.cell_column("attack_target")[1] == -1

    def test_legacy_ids_above_float_exact_range_are_rejected(self):
        self.cells[0, 0] = float(2**54)
        write_mat(self.root / "cells.mat", self.cells)
        with pytest.raises(ValueError, match="not provably exact"):
            self.snapshot().cell_column("ID")

    def test_exact_id_sidecar_must_match_the_compatibility_matrix(self):
        ids = np.array([501, 19, 9], dtype="<u8")
        self.meta["cells"]["exact_ids"] = {
            "ID": {"file": "ids.bin", "layout": "u64-le", "count": 3}
        }
        ids.tofile(self.root / "ids.bin")
        self.cells[0, 0] = 500
        write_mat(self.root / "cells.mat", self.cells)
        with pytest.raises(ValueError, match="disagrees with exact ID"):
            self.snapshot().cell_column("ID")

    def test_legacy_text_graph_uses_ids_and_compact_graph_uses_slots(self):
        graph = self.root / "neighbors"
        for version in (1, 2, 3):
            self.meta["schema_version"] = version
            if version < 3:
                graph.write_text("501:9,19\n19:\n9:501\n")
            else:
                np.array([0, 2, 2, 3, 2, 1, 0], dtype="<u4").tofile(graph)
            offsets, targets = self.snapshot().graph()
            assert not (offsets.flags.writeable or targets.flags.writeable)
            np.testing.assert_array_equal(offsets, [0, 2, 2, 3])
            np.testing.assert_array_equal(targets, [2, 1, 0])
        offsets, targets = self.snapshot().graph("springs")
        np.testing.assert_array_equal(offsets, [0, 0, 0, 0])
        assert targets.size == 0

    def test_reject_corrupt_graphs(self):
        for data in ([0, 1], [0, 0, 0, 1], [0, 2, 1, 2, 1, 0], [0, 0, 0, 1, 3]):
            np.array(data, dtype="<u4").tofile(self.root / "neighbors")
            with pytest.raises(ValueError):
                self.snapshot().graph()
        self.meta["schema_version"] = 2
        (self.root / "neighbors").write_text("501:0\n19:\n9:\n")
        with pytest.raises(ValueError, match="unknown graph target"):
            self.snapshot().graph()

    def test_field_orders(self):
        path = self.root / "field"
        self.meta["schema_version"] = 1
        write_mat(path, self.field)
        self.check_cells()
        np.testing.assert_array_equal(self.snapshot().fields(), self.field)
        for version, layout, payload in [
            (2, "voxel-major-f64-le", self.field[:, 4:]),
            (3, "substrate-major-f64-le", self.field[:, 4:].T),
            (3, "uniform-f64-le", self.field[0, 4:]),
        ]:
            self.meta["schema_version"] = version
            self.meta["fields"]["layout"] = layout
            payload.tofile(path)
            expected = self.field.copy()
            if layout == "uniform-f64-le":
                expected[:, 4:] = payload
            snapshot = self.snapshot()
            np.testing.assert_array_equal(snapshot.fields(), expected)
            np.testing.assert_array_equal(snapshot.substrate("signal"), expected[:, 5])
            assert not snapshot.substrate("oxygen").flags.writeable
            path.write_bytes(path.read_bytes()[:-1])
            with pytest.raises(ValueError, match="concentration payload"):
                snapshot.fields()

    def test_type_defaults_and_dense_override_batch(self):
        self.meta["schema_version"] = 2
        self.meta["cells"]["type_defaults"] = {
            "file": "defaults",
            "columns": [3, 4, 5],
            "rows_per_batch": 2,
        }
        write_mat(self.root / "cells.mat", self.cells[:, :3])
        defaults = self.cells[[1, 0], 3:].copy()
        defaults[0, 2] = 0
        path = self.root / "defaults"
        path.write_bytes(
            defaults.tobytes() + struct.pack("<IIdI", 1, 5, 1.0, 0xFFFFFFFF) + self.cells[2, 3:].tobytes()
        )
        self.check_cells()
        path.write_bytes(path.read_bytes()[:-1])
        with pytest.raises(ValueError, match="truncated cell defaults"):
            self.snapshot().cells()

    def test_profiles_and_signed_zero(self):
        self.meta["cells"]["profiles"] = {
            "file": "profiles",
            "columns": [2, 4, 5],
            "count": 2,
            "layout": "rows-f64-le-then-indices-u32-le",
        }
        write_mat(self.root / "cells.mat", self.cells[:, [0, 1, 3]])
        table = self.cells[:2, [2, 4, 5]].tobytes()
        path = self.root / "profiles"
        path.write_bytes(table + struct.pack("<3I", 0, 1, 0))
        self.check_cells()
        path.write_bytes(table + struct.pack("<3I", 0, 2, 0))
        with pytest.raises(ValueError, match="invalid cell profile"):
            self.snapshot().cell_column("dead")
        path.write_bytes(table)
        with pytest.raises(ValueError, match="profiles do not match"):
            self.snapshot().cells()

    def test_empty_population(self):
        self.meta["cells"]["count"] = 0
        write_mat(self.root / "cells.mat", self.cells[:0])
        snapshot = self.snapshot()
        assert snapshot.cells().shape == (0, 6)
        assert snapshot.cell_column("velocity").shape == (0, 3)
        assert not snapshot.cells().flags.writeable
        np.testing.assert_array_equal(snapshot.graph("springs")[0], [0])
