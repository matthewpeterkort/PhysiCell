"""Exercise the Python interface against the native CUDA executable."""

import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from physicell import SimulationError, run

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "config/PhysiCell_settings.yaml"


class PythonBindingsTest(unittest.TestCase):
    def test_run_and_read_snapshots(self):
        with tempfile.TemporaryDirectory(prefix="physicell-python-") as temporary:
            directory = Path(temporary)
            result = run(MODEL, cwd=ROOT, output_dir=directory / "saved run", snapshots=True)

            self.assertEqual(result.cell_count, 48)
            self.assertGreater(result.simulation_wall_seconds, 0)
            self.assertEqual(result.snapshots[0].name, "initial.json")
            self.assertEqual(result.snapshots[-1].name, "final.json")
            self.assertIn("output00000001.json", [path.name for path in result.snapshots])
            self.assertIn("Simulated", result.log_path.read_text())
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
            with self.assertRaises(FileExistsError):
                run(MODEL, cwd=ROOT, output_dir=repeated.directory)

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
