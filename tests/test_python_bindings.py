"""Exercise the Python interface against the native CUDA executable."""

from copy import deepcopy
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import yaml

from physicell import SimulationError, Snapshot, run

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "config/settings.yaml"


class PythonBindingsTest(unittest.TestCase):
    def assert_graphs_equal(self, legacy, compact):
        self.assertEqual(legacy.metadata["graphs"].keys(), compact.metadata["graphs"].keys())
        for graph in legacy.metadata["graphs"]:
            expected = legacy.graph(graph)
            actual = compact.graph(graph)
            for original, decoded in zip(expected, actual):
                self.assertFalse(decoded.flags.writeable)
                np.testing.assert_array_equal(original, decoded)

    def test_run_and_read_snapshots(self):
        with tempfile.TemporaryDirectory(prefix="physicell-python-") as temporary:
            directory = Path(temporary)
            result = run(MODEL, cwd=ROOT, output_dir=directory / "saved run", snapshots=True,
                         snapshot_format="legacy")

            self.assertEqual(result.cell_count, 48)
            self.assertGreater(result.simulation_wall_seconds, 0)
            self.assertEqual(result.snapshots[0].name, "initial.json")
            self.assertEqual(result.snapshots[-1].name, "final.json")
            self.assertIn("output00000001.json", [path.name for path in result.snapshots])
            log = result.log_path.read_text()
            self.assertIn("Simulated", log)
            self.assertIn("Snapshot final drain wall time:", log)
            snapshot = result.final_snapshot
            self.assertEqual(snapshot.cell_count, result.cell_count)
            self.assertEqual(snapshot.simulation_time, result.simulation_time)
            self.assertEqual(snapshot.time_units, result.time_units)

            cells = snapshot.cells()
            self.assertEqual(cells.shape, (48, snapshot.metadata["cells"]["width"]))
            self.assertIsInstance(cells, np.memmap)
            self.assertFalse(cells.flags.writeable)
            positions = snapshot.cell_column("position")
            self.assertEqual(positions.shape, (48, 3))
            np.testing.assert_array_equal(positions, cells[:, 1:4])
            fields = snapshot.fields()
            self.assertIsInstance(fields, np.memmap)
            self.assertFalse(fields.flags.writeable)
            np.testing.assert_array_equal(snapshot.substrate("cytokine"), fields[:, 8])
            with self.assertRaises(KeyError):
                snapshot.cell_column("unknown_column")

            model_with_saves = directory / "snapshots.yaml"
            source = MODEL.read_text(encoding="utf-8")
            configured = source.replace("full_data: {interval: 0.25, enable: false}",
                                        "full_data: {interval: 0.25, enable: true}")
            self.assertNotEqual(source, configured)
            model_with_saves.write_text(configured, encoding="utf-8")
            repeated = run(model_with_saves, cwd=ROOT, output_dir=directory / "compact", snapshots=False)
            self.assertEqual(repeated.cell_count, result.cell_count)
            self.assertEqual(repeated.simulation_time, result.simulation_time)
            self.assertEqual(repeated.snapshots, ())
            self.assertIsNone(repeated.final_snapshot)
            self.assertFalse((repeated.directory / "final.json").exists())
            self.assertNotIn("Snapshot final drain wall time:", repeated.log_path.read_text())
            with self.assertRaises(FileExistsError):
                run(MODEL, cwd=ROOT, output_dir=repeated.directory)

    def test_device_count_is_scoped_to_the_child(self):
        with tempfile.TemporaryDirectory(prefix="physicell-gpus-") as temporary:
            output = Path(temporary)
            for devices, error in ((False, TypeError), (0, ValueError), (-1, ValueError)):
                with self.assertRaises(error):
                    run(MODEL, cwd=ROOT, output_dir=output / "invalid", gpus=devices)
            self.assertFalse((output / "invalid").exists())
            with self.assertRaises(SimulationError) as caught:
                run(MODEL, cwd=ROOT, output_dir=output / "unavailable", gpus=999999)
            self.assertIn("visible", caught.exception.log_path.read_text())
            result = run(MODEL, cwd=ROOT, output_dir=output / "one", gpus=1)
            self.assertEqual(result.cell_count, 48)

    def test_host_volume_storage(self):
        with tempfile.TemporaryDirectory(prefix="physicell-volumes-") as temporary:
            output = Path(temporary)
            for slots, error in ((True, TypeError), (1.5, TypeError), (-1, ValueError),
                                 (2**32, ValueError), (65, ValueError)):
                with self.assertRaises(error):
                    run(MODEL, cwd=ROOT, output_dir=output / "invalid", cell_capacity=64,
                        host_volume_slots=slots)
            self.assertFalse((output / "invalid").exists())
            reference = run(MODEL, cwd=ROOT, output_dir=output / "device",
                            cell_capacity=64, snapshots=True)
            with self.assertRaises(TypeError):
                run(MODEL, cwd=ROOT, output_dir=output / "invalid", host_columns="off")
            for slots, host_columns in ((33, False), (64, False), (0, True), (33, True)):
                trial = run(MODEL, cwd=ROOT, output_dir=output / f"{slots}-{host_columns}",
                            cell_capacity=64, host_volume_slots=slots, host_columns=host_columns, snapshots=True)
                self.assertEqual(trial.cell_count, reference.cell_count)
                for path in reference.directory.iterdir():
                    if path.is_file() and path.suffix in {".bin", ".mat", ".json"} and path.name != "run.json":
                        self.assertEqual(path.read_bytes(), (trial.directory / path.name).read_bytes())

    def test_cell_capacity_is_scoped_to_the_child(self):
        key = "PHYSICELL_GPU_CELL_CAPACITY"
        original = os.environ.get(key)
        with tempfile.TemporaryDirectory(prefix="physicell-python-") as temporary:
            output = Path(temporary)
            with self.assertRaises(ValueError):
                run(MODEL, cwd=ROOT, output_dir=output / "invalid", cell_capacity=0)
            self.assertFalse((output / "invalid").exists())
            with self.assertRaises(SimulationError) as caught:
                run(MODEL, cwd=ROOT, output_dir=output / "too-small", cell_capacity=47)
            self.assertIn("capacity must cover the initial population", caught.exception.log_path.read_text())
            result = run(MODEL, cwd=ROOT, output_dir=output / "sufficient", cell_capacity=48)
            self.assertEqual(result.cell_count, 48)
        self.assertEqual(os.environ.get(key), original)

    def test_growth_is_independent_of_reserved_capacity(self):
        with tempfile.TemporaryDirectory(prefix="physicell-growth-") as temporary:
            directory = Path(temporary)
            fixture = ROOT / "tests/fixtures/growing"
            config = yaml.safe_load((fixture / "model.yaml").read_text())
            config["initial_conditions"]["cell_positions"]["folder"] = str(fixture)
            phenotype = config["cell_definitions"][0]["phenotype"]
            phenotype["cycle"]["phase_transition_rates"][0]["value"] = 1.0
            phenotype["motility"]["options"]["enabled"] = True
            model = directory / "model.yaml"
            model.write_text(yaml.safe_dump(config, sort_keys=False))

            # Force three generations, crossing two 128-thread boundaries.
            fixed, active = (
                run(model, cwd=ROOT, output_dir=directory / str(slots),
                    cell_capacity=slots, snapshots=True)
                for slots in (512, 65_537)
            )
            self.assertEqual(fixed.cell_count, 33 * 2**3)
            self.assertEqual(active.cell_count, fixed.cell_count)
            self.assertEqual(len(fixed.snapshots), len(active.snapshots))
            for dense_path, active_path in zip(fixed.snapshots, active.snapshots):
                dense, limited = Snapshot(dense_path), Snapshot(active_path)
                self.assertEqual(dense.simulation_time, limited.simulation_time)
                np.testing.assert_array_equal(dense.cells().view("<u8"), limited.cells().view("<u8"))
                np.testing.assert_array_equal(dense.fields().view("<u8"), limited.fields().view("<u8"))
                self.assert_graphs_equal(dense, limited)

    def test_compact_snapshots_decode_like_legacy(self):
        with tempfile.TemporaryDirectory(prefix="physicell-compact-") as temporary:
            directory = Path(temporary)
            legacy = run(MODEL, cwd=ROOT, output_dir=directory / "legacy", snapshots=True,
                         snapshot_format="legacy")
            compact = run(MODEL, cwd=ROOT, output_dir=directory / "compact", snapshots=True)
            self.assertEqual(len(legacy.snapshots), len(compact.snapshots))
            for old_path, new_path in zip(legacy.snapshots, compact.snapshots):
                old, new = Snapshot(old_path), Snapshot(new_path)
                self.assertEqual(old.simulation_time, new.simulation_time)
                self.assertEqual(new.metadata["schema_version"], 3)
                self.assertFalse(new.fields().flags.writeable)
                np.testing.assert_array_equal(old.fields().view("<u8"), new.fields().view("<u8"))
                for substrate in new.metadata["fields"]["substrates"]:
                    actual = new.substrate(substrate["name"])
                    if new.metadata["fields"]["layout"] == "uniform-f64-le":
                        self.assertEqual(actual.strides, (0,))
                    else:
                        self.assertIsInstance(actual, np.memmap)
                    self.assertFalse(actual.flags.writeable)
                    np.testing.assert_array_equal(old.substrate(substrate["name"]).view("<u8"), actual.view("<u8"))
                np.testing.assert_array_equal(old.cells().view("<u8"), new.cells().view("<u8"))
                self.assertIsInstance(new.cell_column("position"), np.memmap)
                np.testing.assert_array_equal(new.cell_column("velocity"), old.cell_column("velocity"))
                self.assert_graphs_equal(old, new)
                payload = new_path.parent / new.metadata["fields"]["file"]
                records = 1 if new.metadata["fields"]["layout"] == "uniform-f64-le" else new.fields().shape[0]
                self.assertEqual(payload.stat().st_size, records * len(new.metadata["fields"]["substrates"]) * 8)
            self.assertEqual(list(compact.directory.glob("*_mesh0.mat")), [])
            for name, snapshot in (("legacy", legacy.snapshots[-1]), ("compact", compact.snapshots[-1])):
                subprocess.run([sys.executable, str(ROOT / "scripts/render_svg.py"), str(snapshot),
                                "--substrate", "cytokine", "-o", str(directory / f"{name}.svg")], check=True)
            self.assertEqual((directory / "legacy.svg").read_bytes(), (directory / "compact.svg").read_bytes())
            with payload.open("r+b") as stream:
                stream.truncate(payload.stat().st_size - 1)
            with self.assertRaisesRegex(ValueError, "payload does not match"):
                new.substrate("cytokine")

    def test_compact_cells_preserve_type_overrides(self):
        with tempfile.TemporaryDirectory(prefix="physicell-cell-overrides-") as temporary:
            directory = Path(temporary)
            (directory / "overrides.csv").write_text(
                "x,y,z,type,migration bias\n"
                "10,10,0,tumor,0.2\n20,20,0,tumor,0.8\n40,40,0,t_cell,0.4\n",
                encoding="utf-8",
            )
            model = directory / "model.yaml"
            model.write_text(MODEL.read_text().replace(
                'folder: "./config", filename: cells.csv',
                f'folder: "{directory}", filename: overrides.csv'), encoding="utf-8")
            result = run(model, cwd=ROOT, output_dir=directory / "compact", snapshots=True)
            snapshot = Snapshot(result.snapshots[0])
            np.testing.assert_array_equal(snapshot.cell_column("migration_bias"), [0.2, 0.8, 0.4])
            defaults = snapshot.metadata["cells"]["type_defaults"]
            count = len(snapshot.metadata["cells"]["types"]) * len(defaults["columns"])
            with (snapshot.path.parent / defaults["file"]).open("rb") as stream:
                stream.seek(count * 8)
                self.assertEqual(int.from_bytes(stream.read(4), "little"), 1)

    @staticmethod
    def write_population(directory, *, mixed):
        # A full transfer batch followed by a partial one.
        count = 65_539
        with (directory / "cells.csv").open("w") as stream:
            stream.write("x,y,z,type\n")
            for i in range(count):
                kind = "other" if mixed and i % 3 == 0 else "spheroid"
                stream.write(f"{i % 41 * 16 - 320},{i // 41 % 41 * 16 - 320},{i // 1681 * 16 - 320},{kind}\n")
        return count

    def test_long_volume_histories_preserve_the_full_matrix(self):
        with tempfile.TemporaryDirectory(prefix="physicell-volumes-") as temporary:
            directory = Path(temporary)
            count = self.write_population(directory, mixed=False)
            config = yaml.safe_load((ROOT / "tests/fixtures/growing/model.yaml").read_text())
            config["overall"]["max_time"] = 300
            config["save"]["full_data"]["interval"] = 360
            for axis in "xyz":
                config["domain"].update({f"{axis}_min": -500, f"{axis}_max": 500})
            config["initial_conditions"]["cell_positions"]["folder"] = str(directory)
            phenotype = config["cell_definitions"][0]["phenotype"]
            phenotype["cycle"]["phase_transition_rates"][0]["value"] = 0.003
            phenotype["death"][0]["death_rate"] = 0.003
            phenotype["motility"]["options"]["enabled"] = True
            model = directory / "model.yaml"
            model.write_text(yaml.safe_dump(config, sort_keys=False))
            compact, legacy = (
                run(model, cwd=ROOT, output_dir=directory / fmt, cell_capacity=3 * count,
                    snapshots=True, snapshot_format=fmt).final_snapshot
                for fmt in ("compact", "legacy")
            )
            cells = compact.metadata["cells"]
            total = next(c["index"] for c in cells["columns"] if c["name"] == "total_volume")
            self.assertNotIn(total, cells["profiles"]["columns"])
            np.testing.assert_array_equal(compact.cells().view("<u8"), legacy.cells().view("<u8"))
            np.testing.assert_array_equal(compact.fields().view("<u8"), legacy.fields().view("<u8"))
            self.assert_graphs_equal(legacy, compact)

    def test_projected_snapshots_preserve_division_death_and_contacts(self):
        with tempfile.TemporaryDirectory(prefix="physicell-projection-") as temporary:
            directory = Path(temporary)
            config = yaml.safe_load((ROOT / "tests/fixtures/growing/model.yaml").read_text())
            config["overall"]["max_time"] = 0.5
            for axis in "xyz":
                config["domain"].update({f"{axis}_min": -500, f"{axis}_max": 500})
            config["initial_conditions"]["cell_positions"]["folder"] = str(directory)
            cell = config["cell_definitions"][0]
            cell["phenotype"]["cycle"]["phase_transition_rates"][0]["value"] = 0.01
            cell["phenotype"]["death"][0]["death_rate"] = 0.01
            cell["phenotype"]["motility"]["options"]["enabled"] = True
            other = deepcopy(cell)
            other.update(name="other", ID=1)
            other["phenotype"]["motility"]["speed"] = 0.2
            config["cell_definitions"].append(other)
            model = directory / "model.yaml"
            model.write_text(yaml.safe_dump(config, sort_keys=False))

            count = self.write_population(directory, mixed=True)
            compact, legacy = (
                run(model, cwd=ROOT, output_dir=directory / fmt, snapshots=True, snapshot_format=fmt)
                for fmt in ("compact", "legacy")
            )
            self.assertGreater(compact.cell_count, count)
            self.assertGreater(compact.final_snapshot.cell_column("dead").sum(), 0)
            self.assertEqual(len(compact.snapshots), len(legacy.snapshots))
            for path, original in zip(compact.snapshots, legacy.snapshots):
                frame, full = Snapshot(path), Snapshot(original)
                self.assertEqual(frame.simulation_time, full.simulation_time)
                self.assertEqual(frame.metadata["cells"]["columns"], full.metadata["cells"]["columns"])
                self.assertLess((path.parent / frame.metadata["cells"]["file"]).stat().st_size,
                                (original.parent / full.metadata["cells"]["file"]).stat().st_size // 2)
                np.testing.assert_array_equal(frame.cells().view("<u8"), full.cells().view("<u8"))
                np.testing.assert_array_equal(frame.fields().view("<u8"), full.fields().view("<u8"))
                self.assert_graphs_equal(full, frame)

            profiles = frame.metadata["cells"]["profiles"]
            self.assertLess(profiles["count"], frame.cell_count)
            profile_path = frame.path.parent / profiles["file"]
            with profile_path.open("r+b") as stream:
                stream.seek(-4, os.SEEK_END)
                stream.write(profiles["count"].to_bytes(4, "little"))
            with self.assertRaisesRegex(ValueError, "invalid cell profile index"):
                frame.cell_column("dead")
            with profile_path.open("r+b") as stream:
                stream.truncate(profile_path.stat().st_size - 1)
            with self.assertRaisesRegex(ValueError, "profiles do not match"):
                frame.cell_column("dead")

            graph = frame.path.parent / frame.metadata["graphs"]["neighbors"]
            with graph.open("r+b") as stream:
                stream.seek(-4, os.SEEK_END)
                stream.write(frame.cell_count.to_bytes(4, "little"))
            with self.assertRaisesRegex(ValueError, "invalid graph target"):
                frame.graph()

    def test_native_failure_preserves_log(self):
        with tempfile.TemporaryDirectory(prefix="physicell-python-") as temporary:
            directory = Path(temporary)
            malformed = directory / "invalid.yaml"
            malformed.write_text("overall: [\n", encoding="utf-8")
            with self.assertRaises(SimulationError) as caught:
                run(malformed, cwd=ROOT, output_dir=directory / "failed")
            self.assertEqual(caught.exception.returncode, 1)
            self.assertIn("YAML line", caught.exception.log_path.read_text())
            self.assertFalse((caught.exception.log_path.parent / "run.json").exists())


if __name__ == "__main__":
    unittest.main()
