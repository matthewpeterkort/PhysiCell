"""Portable snapshot contract checks. These do not require a simulator binary."""

import json
import struct

import numpy as np
import pytest
from mechanism_cases import assert_column, assert_same_observations, frames
from physicell import Snapshot

from tools.visualization.render_svg import render


def write_mat(path, data):
    rows, width = data.shape
    dtype = np.dtype(data.dtype).newbyteorder("<")
    header = struct.pack("<5i", 10 if dtype.itemsize == 4 else 0, width, rows, 0, 2)
    path.write_bytes(header + b"m\0" + np.asarray(data, dtype=dtype).tobytes())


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

    @pytest.mark.parametrize("version", [True, 3.0])
    def test_version_requires_an_integer(self, version):
        self.meta["schema_version"] = version
        with pytest.raises(ValueError, match="schema version"):
            self.snapshot()

    @pytest.mark.parametrize(("key", "value"), [("count", False), ("count", -1), ("width", 6.0), ("width", 2**31)])
    def test_invalid_dimensions_rejected_before_mapping(self, key, value):
        self.meta["cells"][key] = value
        with pytest.raises(ValueError, match="cell dimensions"):
            self.snapshot()

    def test_exact_ids_are_scalar_even_on_empty_frames(self):
        self.meta["cells"]["count"] = 0
        self.meta["cells"]["columns"][0]["size"] = 2
        write_mat(self.root / "cells.mat", self.cells[:0])
        with pytest.raises(ValueError, match="invalid cell column"):
            self.snapshot().cell_column("ID")

    @pytest.mark.parametrize(("layout", "key", "value", "error"), [
        ("profiles", "columns", [True], "shared cell columns"),
        ("profiles", "count", True, "profile count"),
        ("type_defaults", "rows_per_batch", 1.0, "batch size"),
    ])
    def test_shared_layout_requires_integer_indices_and_counts(self, layout, key, value, error):
        self.meta["cells"][layout] = {"file": "shared", "columns": [5], key: value}
        write_mat(self.root / "cells.mat", self.cells[:, :5])
        with pytest.raises(ValueError, match=error):
            self.snapshot().cell_column("dead")

    def test_mechanism_sentinels_follow_time_and_identity(self):
        self.meta["schema_version"] = 1
        self.meta["cells"]["columns"][-1].update(name="hypoxia_memory", units="none")
        self.cells[:, -1] = [0.1, 0.4, 0.9]
        write_mat(self.root / "cells.mat", self.cells)
        write_mat(self.root / "field", self.field)
        reference = self.snapshot()
        self.meta["cells"]["file"] = "moved.mat"
        write_mat(self.root / "moved.mat", self.cells[::-1])
        (self.root / "output00000008.json").write_text(json.dumps(self.meta))
        moved = frames(self.root)
        assert_same_observations({6.125: reference}, moved, ["hypoxia_memory"])
        expected = {501: 0.1, 19: 0.4, 9: 0.9}
        assert_column(moved[6.125], "hypoxia_memory", "none", expected)
        with pytest.raises(AssertionError):
            assert_column(reference, "missing", "none", expected)
        with pytest.raises(AssertionError):
            assert_column(reference, "hypoxia_memory", "none", {**expected, 19: 0})

    def test_projected_flux_totals_include_omitted_extent(self):
        totals = {"spheroid.readout": {"rate_fmol_per_min": 1.0, "extent_fmol": 2.5}}
        self.meta.update(schema_version=5, resident_flux_totals=totals)
        self.meta["cells"]["columns"][-1]["name"] = "chemical_rate_spheroid.readout"
        frame = self.snapshot()
        assert frame.flux_totals() == totals
        assert frame.cell_column("chemical_rate_spheroid.readout").sum() == 1
        with pytest.raises(KeyError):
            frame.cell_column("chemical_extent_spheroid.readout")
        totals.clear()
        with pytest.raises(ValueError, match="missing total"):
            self.snapshot()

    @pytest.mark.parametrize("schema", [1, 4])
    def test_glucose_report(self, schema):
        self.meta.update(schema_version=schema, simulation_time=0)
        self.meta["mesh"].update(units="micron", bounding_box=[0, -10, -5, 20, 10, 5])
        self.meta["fields"]["substrates"][0].update(name="glucose", units="mM")
        self.meta["cells"]["columns"][-1].update(name="metabolic_uptake_glucose", units="fmol/min")
        for name in ("initial", "output00000001", "final"):
            self.meta["fields"].update(file=f"{name}_field")
            if schema == 1:
                write_mat(self.root / f"{name}_field", self.field)
            else:
                self.meta["fields"]["layout"] = "voxel-major-f64-le"
                self.field[:, 4:].tofile(self.root / f"{name}_field")
            (self.root / f"{name}.json").write_text(json.dumps(self.meta))
            if name == "initial":
                self.meta["simulation_time"] = 5
                self.field[:, 4] -= 1
                self.field[:, 4] *= 1000
                self.meta["fields"]["substrates"][0]["units"] = "uM"

        rows = {}
        for name in ("initial", "output00000001", "final"):
            frame = Snapshot(self.root / f"{name}.json")
            units = frame.substrates[0].units
            assert units in {"mM", "uM"}
            glucose = frame.substrate("glucose") * (1 if units == "mM" else 0.001)
            volumes = frame.fields()[:, 3] if schema == 1 else np.full(glucose.size, frame.mesh.voxel_volume)
            amount = np.dot(glucose, volumes) / 1000  # mM × µm³ to fmol
            rate = frame.cell_column("metabolic_uptake_glucose").sum()
            # The first voxel is the core. Its two nearest neighbors form the rim.
            rim = np.average(glucose[1:3], weights=volumes[1:3])
            if name == "initial":
                initial_amount = amount
            row = [frame.simulation_time, amount, rate, glucose[0], rim, initial_amount - amount]
            if frame.simulation_time in rows:
                np.testing.assert_allclose(row, rows[frame.simulation_time])
            rows[frame.simulation_time] = row
        np.testing.assert_allclose(list(rows.values()), [[0, 104, 1, 11, 26, 0], [5, 100, 1, 10, 25, 4]])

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
        assert snapshot.cell_column("ID").dtype == np.dtype("<u8")
        np.testing.assert_array_equal(
            snapshot.cell_column("attack_target"),
            np.array([2**53 + 3, 2**64 - 1, 2**53], dtype="<u8"),
        )
        assert np.isnan(snapshot.cells()[1:, 0]).all()
        assert np.isnan(snapshot.cells()[0, 1])
        assert snapshot.cells()[1, 1] == -1
        for name, count in [("ID", 3.0), ("attack_target", True)]:
            snapshot.metadata["cells"]["exact_ids"][name]["count"] = count
            with pytest.raises(ValueError, match="payload does not match"):
                snapshot.cell_column(name)

    def test_legacy_ids_above_float_exact_range_are_rejected(self):
        self.cells[0, 0] = float(2**54)
        write_mat(self.root / "cells.mat", self.cells)
        with pytest.raises(ValueError, match="not provably exact"):
            self.snapshot().cell_column("ID")

    def test_fp32_exact_id_limit_and_sparse_attack_targets(self):
        self.meta["cells"].update(
            scalar_type="f32-le",
            count=3,
            width=2,
            columns=[
                {"name": "ID", "index": 0, "size": 1},
                {"name": "attack_target", "index": 1, "size": 1},
            ],
            exact_ids={
                "ID": {"file": "ids.bin", "layout": "u64-le", "count": 3},
                "attack_target": {"file": "attack_ids.bin", "layout": "row-u32-id-u64-le", "count": 1},
            },
        )
        write_mat(self.root / "cells.mat", np.array([[2**24, 2**24], [np.nan, np.nan], [np.nan, -1]], dtype="<f4"))
        ids = np.array([2**24, 2**24 + 1, 2**40 + 7], dtype="<u8")
        ids.tofile(self.root / "ids.bin")
        np.array([(1, 2**24 + 2)], dtype=[("row", "<u4"), ("id", "<u8")]).tofile(self.root / "attack_ids.bin")

        snapshot = self.snapshot()
        np.testing.assert_array_equal(snapshot.cell_column("ID"), ids)
        np.testing.assert_array_equal(snapshot.cell_column("attack_target"),
                                      [2**24, 2**24 + 2, 2**64 - 1])
        assert snapshot.cells().dtype == np.dtype("<f4")

    def test_legacy_fp32_ids_above_exact_range_are_rejected(self):
        self.meta["cells"].update(scalar_type="f32-le")
        values = self.cells.astype("<f4")
        values[0, 0] = 2**24 + 2
        write_mat(self.root / "cells.mat", values)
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
        for version in (1, 2, 3, 4):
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

    @pytest.mark.parametrize("dtype", ["<f4", "<f8"])
    def test_legacy_mesh_reads_volume_from_field_payload(self, dtype):
        self.meta["schema_version"] = 1
        self.meta["cells"]["scalar_type"] = "f32-le" if dtype == "<f4" else "f64-le"
        mesh = self.meta["mesh"]
        volume = mesh.pop("voxel_volume")
        mesh.update(bounding_box=[0, -10, -5, 20, 10, 5], uniform=True)
        write_mat(self.root / "field", self.field.astype(dtype))
        assert self.snapshot().mesh.voxel_volume == volume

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

    def test_pyvista_voxel_centers_and_selected_fields(self):
        pv = pytest.importorskip("pyvista")
        from physicell.visualization import field_grid

        self.meta["mesh"].update(units="micron", bounding_box=[0, -10, -5, 19, 10, 5])
        self.meta["fields"]["layout"] = "substrate-major-f64-le"
        self.field[:, 4:].T.tofile(self.root / "field")
        frame = self.snapshot()
        grid = field_grid(frame, "signal")
        assert list(grid.cell_data) == ["signal"]
        assert grid.dimensions == (3, 3, 2)
        np.testing.assert_array_equal(grid.cell_centers().points, self.field[:, :3])
        np.testing.assert_array_equal(grid.cell_data["signal"], self.field[:, 5])
        path = self.root / "fields.vti"
        field_grid(frame).save(path)
        loaded = pv.read(path)
        np.testing.assert_array_equal(loaded.cell_data["oxygen"], self.field[:, 4])
        assert loaded.field_data["space_units"][0] == "micron"

    def test_pyvista_points_and_exact_ids(self):
        pv = pytest.importorskip("pyvista")
        from physicell.visualization import cell_cloud

        self.meta["mesh"]["units"] = "micron"
        cells = self.meta["cells"]
        cells["columns"][2]["name"] = "position"
        cells["columns"].append({"name": "radius", "index": 6, "size": 1})
        cells["width"] = 7
        ids = np.array([2**53 + 9, 19, 9], dtype="<u8")
        ids.tofile(self.root / "ids.bin")
        cells["exact_ids"] = {"ID": {"file": "ids.bin", "layout": "u64-le", "count": 3}}
        self.cells[0, 0] = np.nan
        write_mat(self.root / "cells.mat", np.column_stack((self.cells, [2, 4, 8])))
        frame = self.snapshot()
        cloud = cell_cloud(frame)
        path = self.root / "cells.vtp"
        cloud.save(path)
        loaded = pv.read(path)
        np.testing.assert_array_equal(loaded.points, self.cells[:, 2:5])
        np.testing.assert_array_equal(loaded["ID"], ids)
        np.testing.assert_array_equal(loaded["radius"], [2, 4, 8])
        assert loaded.field_data["simulation_time"][0] == frame.simulation_time
        cloud.points[0] = 0
        np.testing.assert_array_equal(frame.cell_column("position"), self.cells[:, 2:5])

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

    def test_fp32_type_defaults_and_dense_override_batch(self):
        self.meta["schema_version"] = 2
        self.meta["cells"].update(scalar_type="f32-le", type_defaults={
            "file": "defaults",
            "columns": [3, 4, 5],
            "rows_per_batch": 2,
        })
        values = self.cells.astype("<f4")
        write_mat(self.root / "cells.mat", values[:, :3])
        defaults = values[[1, 0], 3:].copy()
        defaults[0, 2] = 0
        (self.root / "defaults").write_bytes(
            defaults.tobytes() + struct.pack("<II f I", 1, 5, 1.0, 0xFFFFFFFF) + values[2, 3:].tobytes()
        )
        snapshot = self.snapshot()
        np.testing.assert_array_equal(snapshot.cells(), values)
        assert snapshot.cells().dtype == np.dtype("<f4")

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
        frame = self.snapshot()
        blocks = list(frame.iter_cell_blocks((("velocity", 3), ("dead", 1)), block_rows=2))
        assert [(rows.start, rows.stop) for rows, _ in blocks] == [(0, 2), (2, 3)]
        assert all(not values.flags.writeable for _, values in blocks)
        np.testing.assert_array_equal(np.concatenate([values for _, values in blocks]), frame.cells()[:, 2:])
        with pytest.raises(ValueError, match="exact IDs"):
            list(frame.iter_cell_blocks((("ID", 1),)))
        path.write_bytes(table + struct.pack("<3I", 0, 2, 0))
        with pytest.raises(ValueError, match="invalid cell profile"):
            self.snapshot().cell_column("dead")
        path.write_bytes(table)
        with pytest.raises(ValueError, match="profiles do not match"):
            self.snapshot().cells()

    def test_fp32_profiles_and_signed_zero(self):
        self.meta["cells"]["scalar_type"] = "f32-le"
        self.meta["cells"]["profiles"] = {
            "file": "profiles",
            "columns": [2, 4, 5],
            "count": 2,
            "layout": "rows-f32-le-then-indices-u32-le",
        }
        values = self.cells.astype("<f4")
        write_mat(self.root / "cells.mat", values[:, [0, 1, 3]])
        path = self.root / "profiles"
        path.write_bytes(values[:2, [2, 4, 5]].tobytes() + struct.pack("<3I", 0, 1, 0))
        snapshot = self.snapshot()
        np.testing.assert_array_equal(snapshot.cells(), values)
        assert snapshot.cell_column("velocity").dtype == np.dtype("<f4")

    def test_fp32_compact_field_layouts(self):
        self.meta["cells"]["scalar_type"] = "f32-le"
        path = self.root / "field"
        source = self.field.astype("<f4")
        for layout, payload in (
            ("uniform-f32-le", source[0, 4:]),
            ("substrate-major-f32-le", source[:, 4:].T),
        ):
            self.meta["fields"]["layout"] = layout
            payload.tofile(path)
            expected = source.copy()
            if layout == "uniform-f32-le":
                expected[:, 4:] = payload
            snapshot = self.snapshot()
            np.testing.assert_array_equal(snapshot.fields(), expected)
            assert snapshot.fields().dtype == np.dtype("<f4")
            np.testing.assert_array_equal(snapshot.substrate("signal"), expected[:, 5])

    def test_svg_uses_snapshot_decoder_for_fp32_cells_and_field(self):
        cells = np.asarray([[501, 8, 5, 0, 0, 2], [19, 41, 15, 0, 0, 2]], dtype="<f4")
        write_mat(self.root / "cells.mat", cells)
        self.meta["schema_version"] = 4
        self.meta["cells"].update(count=2, scalar_type="f32-le")
        self.meta["cells"]["columns"][2]["name"] = "position"
        self.meta["cells"]["columns"][3]["name"] = "radius"
        self.meta["cells"]["types"] = [{"id": 41, "name": "second"}, {"id": 8, "name": "first"}]
        self.meta["mesh"].update(uniform=True, bounding_box=[0, -10, -5, 20, 10, 5])
        self.meta["fields"]["layout"] = "uniform-f32-le"
        np.array([0.25, 0.75], dtype="<f4").tofile(self.root / "field")
        frame = self.snapshot()

        tree = render(frame.path, z=0, substrate="signal")
        cells = [item for item in tree.findall(".//circle") if item.get("vector-effect") == "non-scaling-stroke"]
        assert len(cells) == 2
        assert [float(item.get("r")) for item in cells] == [2, 2]
        assert any("signal" in (item.text or "") for item in tree.findall(".//text"))

    def test_empty_population(self):
        self.meta["cells"]["count"] = 0
        write_mat(self.root / "cells.mat", self.cells[:0])
        snapshot = self.snapshot()
        assert snapshot.cells().shape == (0, 6)
        assert snapshot.cell_column("velocity").shape == (0, 3)
        assert not snapshot.cells().flags.writeable
        np.testing.assert_array_equal(snapshot.graph("springs")[0], [0])
