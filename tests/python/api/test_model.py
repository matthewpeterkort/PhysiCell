import json
import tempfile
import unittest
from os import fsdecode
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import flatbuffers
import physicell_api as api
import yaml
from physicell import Model


class TestModel(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def test_simulate_uses_model_paths_and_preserves_configuration(self):
        inputs = self.root / "inputs"
        inputs.mkdir()
        (inputs / "cells.csv").write_text("test data", encoding="utf-8")
        source = inputs / "model.yaml"
        source.write_text(
            "overall: {max_time: 1}\n"
            "initial_conditions:\n"
            "  cell_positions: {enabled: true, type: csv, filename: cells.csv}\n"
            "custom_metadata: {off: {parameter: 2026-12-17}}\n",
            encoding="utf-8",
        )
        model = Model.from_yaml(source)
        model.duration = 2
        summary = {
            "schema_version": 1,
            "snapshots": False,
            "simulation_time": 2,
            "time_units": "min",
            "cell_count": 1,
            "simulation_wall_seconds": 0,
        }
        def simulate(model_buffer, directory, *options):
            directory = Path(fsdecode(directory))
            self.assertIsInstance(model_buffer, bytes)
            self.assertEqual(model_buffer, (directory / "model.bin").read_bytes())
            self.assertFalse((directory / "model.yaml").exists())
            self.assertEqual(options, (None, 0.0, -1, False, 0, 0, 0, False))
            obj = api.Model.InitFromPackedBuf(model_buffer)
            self.assertEqual(obj.overall.maxTime, 2)
            config = Model.from_object(obj).settings
            filename = config["initial_conditions"]["cell_positions"]["filename"]
            self.assertEqual(Path(filename).read_text(encoding="utf-8"), "test data")
            (directory / "run.json").write_text(json.dumps(summary), encoding="utf-8")

        output = self.root / "experiment"
        with patch("physicell.runner._select_backend", return_value=SimpleNamespace(simulate_flatbuffer=simulate)):
            result = model.simulate(output_dir=output)
            with self.assertRaises(FileExistsError):
                model.simulate(output_dir=output)
        self.assertEqual((result.simulation_time, result.cell_count), (2, 1))
        saved = (output / "model.bin").read_bytes()
        restored = Model.from_object(api.Model.InitFromPackedBuf(saved))
        settings = restored.settings
        positions = settings["initial_conditions"]["cell_positions"]
        self.assertEqual(positions["filename"], str(inputs / "cells.csv"))
        self.assertEqual(settings["custom_metadata"], {"off": {"parameter": "2026-12-17"}})
        self.assertEqual(restored.to_bytes(), saved)
        self.assertEqual(model.settings["initial_conditions"]["cell_positions"]["filename"], "cells.csv")

    def test_explicit_seed_overrides_legacy_integer_seed(self):
        settings = {
            "options": {"random_seed": 3},
            "user_parameters": {"random_seed": {"type": "int", "value": 9}, "other": {"value": 2}},
        }
        self.assertEqual(Model(settings=settings).settings, settings)
        overridden = Model(settings=settings, seed=0).settings
        self.assertEqual(overridden["options"]["random_seed"], 0)
        self.assertEqual(overridden["user_parameters"], {"other": {"value": 2}})
        self.assertEqual(settings["user_parameters"]["random_seed"]["value"], 9)

    def test_yaml_retains_scalar_text(self):
        source = self.root / "model.yaml"
        source.write_text(
            "settings: {on: 001, true: TRUE, when: 2026-12-17, rate: 1e-4, name: 1.00}\n",
            encoding="utf-8",
        )
        model = Model.from_yaml(source)
        expected = {"on": "001", "true": "TRUE", "when": "2026-12-17", "rate": "1e-4", "name": "1.00"}
        self.assertEqual(model.settings["settings"], expected)
        self.assertEqual(yaml.safe_load(model.to_yaml())["settings"], expected)

    def test_yaml_rejects_duplicate_keys(self):
        source = self.root / "model.yaml"
        source.write_text("overall: {max_time: 1, max_time: 2}\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate model setting"):
            Model.from_yaml(source)

    def test_input_root_overrides_the_config_directory(self):
        source = self.root / "model.yaml"
        source.write_text(
            "cell_rules: [{filename: rules.csv, folder: config, enabled: true}]\n"
            "cell_insertions: [{time: 1, positions: extra.csv}]\n"
            "microenvironment_setup:\n"
            "  options: {initial_condition: {filename: field.csv, enabled: true}}\n",
            encoding="utf-8",
        )
        root = self.root / "project"
        root.mkdir()
        settings = yaml.safe_load(Model.from_yaml(source, input_root=root).to_yaml())
        self.assertEqual(settings["cell_rules"][0]["filename"], str(root / "config/rules.csv"))
        self.assertEqual(settings["cell_insertions"][0]["positions"], str(root / "extra.csv"))
        field = settings["microenvironment_setup"]["options"]["initial_condition"]
        self.assertEqual(field["filename"], str(root / "field.csv"))

    def test_packed_paths_resolve_without_mutating_unpacked_input(self):
        source = Model(settings={
            "initial_conditions": {"cell_positions": {"folder": "cells", "filename": "initial.csv"}},
            "matrix": {"geometry": "matrix.csv"},
            "vascular_supply": {"geometry": "vessels.csv"},
            "cell_rules": [{"folder": "rules", "filename": "rules.csv"}],
            "cell_insertions": [{"time": 0, "positions": "dose.csv"}],
            "microenvironment_setup": {"options": {"initial_condition": {"filename": "field.csv"}}},
        })
        builder = flatbuffers.Builder(0)
        builder.Finish(source.to_object().Pack(builder))
        obj = api.Model.InitFromPackedBuf(builder.Output())
        model = Model.from_object(obj, input_root=self.root)
        resolved = api.Model.InitFromPackedBuf(model.to_bytes())
        self.assertEqual(resolved.initialConditions.cellPositions.filename.decode(), str(self.root / "cells/initial.csv"))
        self.assertIsNone(resolved.initialConditions.cellPositions.folder)
        self.assertEqual(resolved.matrix.geometry.decode(), str(self.root / "matrix.csv"))
        self.assertEqual(resolved.vascularSupply.geometry.decode(), str(self.root / "vessels.csv"))
        self.assertEqual(resolved.cellRules[0].filename.decode(), str(self.root / "rules/rules.csv"))
        self.assertEqual(resolved.cellInsertions[0].positions.decode(), str(self.root / "dose.csv"))
        initial = resolved.microenvironmentSetup.options.initialCondition
        self.assertEqual(initial.filename.decode(), str(self.root / "field.csv"))
        self.assertEqual(model.settings, source.settings)
        self.assertEqual(model.to_bytes(), Model.from_object(resolved).to_bytes())
