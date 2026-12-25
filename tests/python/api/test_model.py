import json
import tempfile
import unittest
from os import fsdecode
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml
from physicell import (
    AdvancedChemotaxis,
    CellType,
    Chemotaxis,
    Cycle,
    DeathModel,
    Domain,
    InitialConditions,
    Mechanics,
    Model,
    Motility,
    PhaseDuration,
    PhaseTransition,
    Substrate,
    TimeSettings,
)
from physicell_api import ModelT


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
            initial_conditions=InitialConditions(cells_per_type=2),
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
            obj = ModelT.InitFromPackedBuf(model_buffer)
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
        restored = Model.from_object(ModelT.InitFromPackedBuf(saved))
        settings = restored.settings
        positions = settings["initial_conditions"]["cell_positions"]
        self.assertEqual(positions["filename"], str(inputs / "cells.csv"))
        self.assertEqual(settings["custom_metadata"], {"off": {"parameter": "2026-12-17"}})
        self.assertEqual(restored.to_bytes(), saved)
        self.assertEqual(model.settings["initial_conditions"]["cell_positions"]["filename"], "cells.csv")

    def test_authored_cell_type_can_edit_its_model(self):
        cell_type = CellType(name="default", id=0)
        model = Model(cell_types=[cell_type])
        cell_type.configure(motility=Motility(speed=0.2))
        selected = model.get_cell_type("default")
        self.assertIsInstance(selected, CellType)
        self.assertEqual(selected.phenotype.motility.speed, 0.2)
        selected.configure(motility=Motility(enabled=True))
        self.assertEqual(cell_type.phenotype.motility, Motility(speed=0.2, enabled=True))
        settings = yaml.safe_load(model.to_yaml())
        self.assertEqual(settings["cell_definitions"][0]["phenotype"]["motility"]["speed"], "0.2")

    def test_typed_phenotype_edits_preserve_other_settings(self):
        model = Model.from_yaml(Path(__file__).resolve().parents[2] / "fixtures/growing/model.yaml", input_root=self.root)
        original = model.settings["cell_definitions"][0]["phenotype"]
        original["motility"]["options"]["advanced_chemotaxis"] = {"enabled": False}
        self.assertEqual([cell.name for cell in model.cell_types], ["spheroid"])
        with self.assertRaisesRegex(KeyError, "Available cell types: spheroid"):
            model.get_cell_type("unknown")
        cell_type = model.get_cell_type("spheroid")
        self.assertEqual((cell_type.name, cell_type.id), ("spheroid", 0))
        cell_type.configure(
            cycle=Cycle(model="advanced_ki67", durations=[PhaseDuration(index=1, duration=2)]),
            death=[DeathModel(model="apoptosis", rate=0), DeathModel(model="necrosis", rate=0)],
            motility=Motility(speed=0, enabled=True, chemotaxis=Chemotaxis(substrate="nutrient")),
        )
        model.configure_initial_conditions(InitialConditions(cells_per_type=0, positions=Path("seeds.csv")))
        settings = yaml.safe_load(model.to_yaml())
        phenotype = settings["cell_definitions"][0]["phenotype"]
        self.assertEqual(phenotype["cycle"], {
            "code": "0", "phase_durations": [{"index": "1", "value": "2", "fixed_duration": "true"}],
        })
        self.assertEqual([entry["code"] for entry in phenotype["death"]], ["100", "101"])
        motility = phenotype["motility"]
        self.assertEqual(motility["speed"], "0")
        self.assertIn("persistence_time", motility)
        self.assertEqual(motility["options"]["chemotaxis"]["substrate"], "nutrient")
        self.assertNotIn("advanced_chemotaxis", motility["options"])
        self.assertIn("volume", phenotype)
        positions = settings["initial_conditions"]["cell_positions"]
        self.assertEqual(positions["filename"], str(self.root / "seeds.csv"))
        self.assertEqual(settings["user_parameters"]["number_of_cells"]["value"], "0")

    def test_erlang_phase_duration_round_trips_and_rejects_invalid_settings(self):
        model = Model.from_yaml(Path(__file__).resolve().parents[2] / "fixtures/growing/model.yaml")
        duration = PhaseDuration(index=0, duration=18, erlang_stages=8)
        self.assertFalse(duration.fixed_duration)
        model.get_cell_type("spheroid").configure(cycle=Cycle(model="live", durations=[duration]))
        path = self.root / "stage.yaml"
        path.write_text(model.to_yaml())
        restored = Model.from_yaml(path).get_cell_type("spheroid").phenotype.cycle
        self.assertEqual(restored.durations, [duration])
        for stages in (0, -1, 256, 1.5, True):
            with self.assertRaisesRegex(ValueError, "erlang_stages"):
                PhaseDuration(index=0, duration=1, erlang_stages=stages)
        with self.assertRaisesRegex(ValueError, "stochastic"):
            PhaseDuration(index=0, duration=1, erlang_stages=2, fixed_duration=True)
        with self.assertRaisesRegex(ValueError, "positive"):
            PhaseDuration(index=0, duration=0, erlang_stages=2)

    def test_typed_phenotype_read_is_detached(self):
        model = Model.from_yaml(Path(__file__).resolve().parents[2] / "fixtures/growing/model.yaml")
        cell = model.get_cell_type("spheroid")
        read = cell.phenotype
        self.assertEqual(read.cycle.model, "live")
        self.assertEqual(read.cycle.transitions[0].rate, 0)
        self.assertEqual(read.death[0].model, "apoptosis")
        self.assertEqual(read.volume.total, 2494)
        self.assertEqual(read.secretion[0].name, "nutrient")
        read.motility.speed = 0.3
        self.assertEqual(cell.phenotype.motility.speed, 0.1)
        cell.configure(motility=read.motility)
        self.assertEqual(cell.phenotype.motility.speed, 0.3)

    def test_typed_death_edit_preserves_legacy_transition_precedence(self):
        model = Model.from_yaml(Path(__file__).resolve().parents[2] / "fixtures/growing/model.yaml")
        definition = model.settings["cell_definitions"][0]
        death = definition["phenotype"]["death"][0]
        death["phase_transition_rates"] = [{"start_index": 0, "end_index": 1, "value": 0.25}]
        death["transition_rates"] = [{"start_index": 0, "end_index": 1, "value": 0.5}]

        cell = model.get_cell_type("spheroid")
        typed_death = cell.phenotype.death
        self.assertEqual(typed_death[0].transitions[0].rate, 0.5)
        cell.configure(death=typed_death)
        saved_death = definition["phenotype"]["death"][0]
        self.assertEqual(saved_death["phase_transition_rates"][0]["value"], 0.5)
        self.assertNotIn("transition_rates", saved_death)

    def test_typed_choices_reject_conflicts(self):
        cell = CellType(name="default", id=0)
        with self.assertRaisesRegex(ValueError, "rate or duration"):
            cell.configure(cycle=Cycle(
                model="live",
                transitions=[PhaseTransition(start_index=0, end_index=0, rate=1)],
                durations=[PhaseDuration(index=0, duration=2)],
            ))
        with self.assertRaisesRegex(ValueError, "either chemotaxis or advanced_chemotaxis"):
            cell.configure(motility=Motility(
                chemotaxis=Chemotaxis(substrate="nutrient"),
                advanced_chemotaxis=AdvancedChemotaxis(sensitivities={"nutrient": 1}),
            ))
        with self.assertRaisesRegex(ValueError, "adhesion strength or one equilibrium distance"):
            cell.configure(mechanics=Mechanics(cell_cell_adhesion_strength=1, relative_equilibrium_distance=2))

    def test_typed_edits_select_one_mechanics_or_chemotaxis_mode(self):
        cell = CellType(name="default", id=0)
        cell.configure(
            motility=Motility(advanced_chemotaxis=AdvancedChemotaxis(sensitivities={"nutrient": 1})),
            mechanics=Mechanics(absolute_equilibrium_distance=8),
        )
        cell.configure(
            motility=Motility(chemotaxis=Chemotaxis(substrate="nutrient")),
            mechanics=Mechanics(cell_cell_adhesion_strength=0.5),
        )
        self.assertIsNone(cell.phenotype.motility.advanced_chemotaxis)
        self.assertIsNone(cell.phenotype.mechanics.absolute_equilibrium_distance)
        self.assertEqual(cell.phenotype.mechanics.cell_cell_adhesion_strength, 0.5)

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
