import json
import tempfile
from os import fsdecode
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml

from physicell import CellType, Domain, Model, Substrate, TimeSettings


class TestModel(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def test_python_and_xml_author_equivalent_models(self):
        model = Model(
            domain=Domain(use_2d=True),
            time=TimeSettings(duration=10),
            substrates=[Substrate(name="on", initial_concentration=0.25, diffusion_coefficient=1e-4)],
            cell_types=[CellType(name="default", id=0)],
            seed=5,
            cells_per_type=2,
            input_root=self.root,
        )
        source = self.root / "model.xml"
        source.write_text(
            """
            <PhysiCell_settings>
              <domain>
                <x_min>-100</x_min><x_max>100</x_max>
                <y_min>-100</y_min><y_max>100</y_max>
                <z_min>-100</z_min><z_max>100</z_max>
                <dx>20</dx><dy>20</dy><dz>20</dz><use_2D>true</use_2D>
              </domain>
              <overall>
                <max_time>10</max_time><time_units>min</time_units><space_units>micron</space_units>
                <dt_diffusion>0.01</dt_diffusion><dt_mechanics>0.1</dt_mechanics>
                <dt_phenotype>6</dt_phenotype>
              </overall>
              <microenvironment_setup>
                <variable name="on" units="dimensionless">
                  <physical_parameter_set>
                    <diffusion_coefficient>0.0001</diffusion_coefficient><decay_rate>0</decay_rate>
                  </physical_parameter_set>
                  <initial_condition>0.25</initial_condition>
                </variable>
              </microenvironment_setup>
              <cell_definitions><cell_definition name="default" ID="0"/></cell_definitions>
              <options><random_seed>5</random_seed></options>
              <user_parameters><number_of_cells type="int">2</number_of_cells></user_parameters>
            </PhysiCell_settings>
            """,
            encoding="utf-8",
        )
        imported = Model.from_xml(source)
        expected = yaml.safe_load(model.to_yaml())
        actual = yaml.safe_load(imported.to_yaml())
        cell = actual["cell_definitions"][0]
        cell.update(phenotype={}, custom_data={})
        self.assertEqual(actual, expected)
        self.assertEqual(imported.duration, 10)

    def test_simulate_uses_model_paths_and_preserves_configuration(self):
        inputs = self.root / "inputs"
        inputs.mkdir()
        (inputs / "cells.csv").write_text("test data", encoding="utf-8")
        source = inputs / "model.yaml"
        source.write_text(
            "overall: {max_time: 1}\n"
            "initial_conditions:\n"
            "  cell_positions: {enabled: true, type: csv, filename: cells.csv}\n"
            "extensions: {off: {parameter: 2026-12-17}}\n",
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
        def simulate(model_path, directory, *options):
            directory = Path(fsdecode(directory))
            self.assertEqual(Path(fsdecode(model_path)), directory / "model.yaml")
            self.assertEqual(options, (None, 0.0, -1, False, 0, 0, 0, False))
            config = yaml.safe_load((directory / "model.yaml").read_text(encoding="utf-8"))
            filename = config["initial_conditions"]["cell_positions"]["filename"]
            self.assertEqual(Path(filename).read_text(encoding="utf-8"), "test data")
            (directory / "run.json").write_text(json.dumps(summary), encoding="utf-8")

        output = self.root / "experiment"
        with patch.dict("sys.modules", {"physicell._native": SimpleNamespace(simulate=simulate)}):
            result = model.simulate(output_dir=output)
            with self.assertRaises(FileExistsError):
                model.simulate(output_dir=output)
        self.assertIsNone(result.log_path)
        self.assertEqual((result.simulation_time, result.cell_count), (2, 1))
        saved = output / "model.yaml"
        saved_yaml = saved.read_text(encoding="utf-8")
        settings = yaml.safe_load(saved_yaml)
        positions = settings["initial_conditions"]["cell_positions"]
        self.assertEqual(positions["filename"], str(inputs / "cells.csv"))
        self.assertEqual(settings["extensions"], {"off": {"parameter": "2026-12-17"}})
        self.assertEqual(Model.from_yaml(saved).to_yaml(), saved_yaml)
        self.assertEqual(model.settings["initial_conditions"]["cell_positions"]["filename"], "cells.csv")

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
