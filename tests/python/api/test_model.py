import json
import tempfile
import unittest
from os import fsdecode
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import flatbuffers
import physicell as pc
import yaml
from physicell import messages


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
            "initial: {enabled: true, filename: cells.csv}\n"
            "custom_metadata: {off: {parameter: 2026-12-17}}\n",
            encoding="utf-8",
        )
        model = pc.Model.from_yaml(source)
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
            restored = pc.Model.from_bytes(model_buffer)
            self.assertEqual(restored.duration, 2)
            config = restored.settings
            filename = config["initial"]["filename"]
            self.assertEqual(Path(filename).read_text(encoding="utf-8"), "test data")
            (directory / "run.json").write_text(json.dumps(summary), encoding="utf-8")

        output = self.root / "experiment"
        with patch("physicell.runner._select_backend", return_value=SimpleNamespace(simulate_flatbuffer=simulate)):
            result = model.simulate(output_dir=output)
            with self.assertRaises(FileExistsError):
                model.simulate(output_dir=output)
        self.assertEqual((result.simulation_time, result.cell_count), (2, 1))
        saved = (output / "model.bin").read_bytes()
        restored = pc.Model.from_bytes(saved)
        settings = restored.settings
        positions = settings["initial"]
        self.assertEqual(positions["filename"], str(inputs / "cells.csv"))
        self.assertEqual(settings["custom_metadata"], {"off": {"parameter": "2026-12-17"}})
        self.assertEqual(restored.to_bytes(), saved)
        self.assertEqual(model.settings["initial"]["filename"], "cells.csv")

    def test_explicit_seed_overrides_clock_seed(self):
        options = pc.Options(clock_seed=True)
        overridden = pc.Model(options=options, parameters={"other": pc.Parameter(integer=2)}, seed=0).settings
        self.assertEqual(overridden["options"], {"seed": 0})
        self.assertEqual(overridden["parameters"], {"other": {"integer": 2}})
        self.assertIs(options.clockSeed, True)

    def test_seed_requires_an_unsigned_integer(self):
        for seed in ("random", "system_clock"):
            with self.subTest(seed=seed), self.assertRaisesRegex(ValueError, "unsigned 32-bit seed"):
                pc.Model(seed=seed)

    def test_yaml_retains_scalar_text(self):
        source = self.root / "model.yaml"
        source.write_text(
            "settings: {on: 001, true: TRUE, when: 2026-12-17, rate: 1e-4, name: 1.00}\n",
            encoding="utf-8",
        )
        model = pc.Model.from_yaml(source)
        expected = {"on": "001", "true": "TRUE", "when": "2026-12-17", "rate": "1e-4", "name": "1.00"}
        self.assertEqual(model.settings["settings"], expected)
        self.assertEqual(yaml.safe_load(model.to_yaml())["settings"], expected)

    def test_settings_keyword_authors_the_schema_field(self):
        model = pc.Model(settings=pc.YamlValue(scalar="first"))
        view = model.settings
        self.assertEqual(view["settings"], "first")
        view["settings"] = "second"
        restored = pc.Model.from_bytes(model.to_bytes())
        self.assertEqual(restored.settings["settings"], "second")

    def test_yaml_rejects_duplicate_keys(self):
        source = self.root / "model.yaml"
        source.write_text("overall: {max_time: 1, max_time: 2}\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate model setting"):
            pc.Model.from_yaml(source)

    def test_input_root_overrides_the_config_directory(self):
        source = self.root / "model.yaml"
        source.write_text(
            "rule_files:\n  - filename: config/rules.csv\n"
            "insertions:\n  - time: 1\n    positions: extra.csv\n"
            "field_options:\n  initial_condition:\n    filename: field.csv\n",
            encoding="utf-8",
        )
        root = self.root / "project"
        root.mkdir()
        settings = yaml.safe_load(pc.Model.from_yaml(source, input_root=root).to_yaml())
        self.assertEqual(settings["rule_files"][0]["filename"], str(root / "config/rules.csv"))
        self.assertEqual(settings["insertions"][0]["positions"], str(root / "extra.csv"))
        field = settings["field_options"]["initial_condition"]
        self.assertEqual(field["filename"], str(root / "field.csv"))

    def test_selected_record_uses_the_yaml_directory(self):
        source = self.root / "assays.yaml"
        source.write_text(
            "records:\n"
            "  control: {initial: {filename: control.csv}}\n"
            "  treatment: {initial: {filename: treated.csv}}\n",
            encoding="utf-8",
        )
        model = pc.Model.from_yaml(f"{source}#control")
        self.assertEqual(model.to_object().initial.filename, "control.csv")
        self.assertEqual(yaml.safe_load(model.to_yaml())["initial"]["filename"], str(self.root / "control.csv"))
        with self.assertRaisesRegex(ValueError, "missing YAML record"):
            pc.Model.from_yaml(f"{source}#absent")

    def test_packed_paths_resolve_without_mutating_unpacked_input(self):
        source = pc.Model(
            initial=pc.InitialPopulation(filename="cells/initial.csv"),
            matrix=pc.FiberMatrix(geometry="matrix.csv"),
            vascular_supply=pc.PerfusedVessels(geometry="vessels.csv"),
            rule_files=[pc.RuleFile(filename="rules/rules.csv")],
            insertions=[pc.Insertion(time=0, positions="dose.csv")],
            field_options=pc.FieldOptions(initial_condition=pc.ExternalInput(filename="field.csv")),
        )
        builder = flatbuffers.Builder(0)
        builder.Finish(source.to_object().Pack(builder), file_identifier=messages.FILE_IDENTIFIER)
        model = pc.Model.from_bytes(builder.Output(), input_root=self.root)
        packed = model.to_bytes()
        resolved = pc.Model.from_bytes(packed).to_object()
        self.assertEqual(resolved.initial.filename.decode(), str(self.root / "cells/initial.csv"))
        self.assertEqual(resolved.matrix.geometry.decode(), str(self.root / "matrix.csv"))
        self.assertEqual(resolved.vascularSupply.geometry.decode(), str(self.root / "vessels.csv"))
        self.assertEqual(resolved.ruleFiles[0].filename.decode(), str(self.root / "rules/rules.csv"))
        self.assertEqual(resolved.insertions[0].positions.decode(), str(self.root / "dose.csv"))
        initial = resolved.fieldOptions.initialCondition
        self.assertEqual(initial.filename.decode(), str(self.root / "field.csv"))
        self.assertEqual(model.settings, source.settings)
        self.assertEqual(model.to_bytes(), pc.Model.from_bytes(packed).to_bytes())
