"""Exercise the Python binding against the selected native engine."""

import os
import subprocess
import sys
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pytest
import yaml
from physicell import (
    Glycolysis,
    HypoxiaResponse,
    InitialConditions,
    Metabolism,
    MichaelisMenten,
    Model,
    Snapshot,
    Substrate,
)

from examples.tumor_biology.model import tissue

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "examples/tumor_immune/model.yaml"
METABOLISM_MODEL = ROOT / "examples/metabolism/model.yaml"


def synthetic_flux_model(*, hypoxic):
    baseline = load_model(METABOLISM_MODEL)
    oxygen = 0.1 if hypoxic else 0.8
    model = Model(settings=baseline.settings, substrates=[
        Substrate(name="glucose", units="mM", initial_concentration=2.0),
        Substrate(name="oxygen", units="mM", initial_concentration=oxygen),
        Substrate(name="lactate", units="mM"),
    ])
    model.duration = 0
    cell = model.get_cell_type("HCT116")
    cell.configure(
        metabolism=Metabolism(
            uptake=[
                MichaelisMenten(substrate="glucose", max_rate=6.0, half_saturation=0.5,
                                hypoxic_uptake_factor=2.0),
                MichaelisMenten(substrate="oxygen", max_rate=3.0, half_saturation=0.25),
            ],
            glycolysis=Glycolysis(glucose="glucose", lactate="lactate",
                                  lactate_per_glucose=1.2,
                                  hypoxic_lactate_per_glucose=1.8),
        ),
        adaptation=HypoxiaResponse(oxygen="oxygen", threshold=0.2, induction_time=10,
                                   recovery_time=10, initial=float(hypoxic)),
    )
    return model


def load_model(path=MODEL):
    return Model.from_yaml(path, input_root=ROOT)


@pytest.fixture
def native_extension(monkeypatch):
    path = os.environ.get("PHYSICELL_TEST_EXTENSION")
    if path is not None:
        name = f"physicell_{os.environ['PHYSICELL_BACKEND']}._native"
        spec = spec_from_file_location(name, path)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        monkeypatch.setitem(sys.modules, name, module)


@pytest.mark.parametrize("interval", [0, -1, float("inf"), float("nan")])
def test_invalid_checkpoint_interval(tmp_path, interval):
    with pytest.raises(ValueError, match="checkpoint_interval"):
        load_model().simulate(output_dir=tmp_path / "invalid", checkpoint_interval=interval)
    assert not (tmp_path / "invalid").exists()


def test_checkpoint_paths_before_launch(tmp_path):
    with pytest.raises(TypeError, match="checkpoint_interval"):
        load_model().simulate(output_dir=tmp_path / "invalid", checkpoint_interval=True)
    with pytest.raises(FileNotFoundError):
        load_model().simulate(output_dir=tmp_path / "invalid", resume_from=tmp_path / "missing")
    with pytest.raises(ValueError, match="resume_from"):
        load_model().simulate(output_dir=tmp_path / "invalid", resume_from=tmp_path)
    assert not (tmp_path / "invalid").exists()


@pytest.mark.gpu
@pytest.mark.usefixtures("native_extension")
class TestPythonBindings:
    @pytest.mark.parametrize("hypoxic", [False, True])
    def test_glucose_lactate_exchange(self, tmp_path, hypoxic):
        model = synthetic_flux_model(hypoxic=hypoxic)
        result = model.simulate(output_dir=tmp_path / "exchange", snapshots=True)
        final = result.final_snapshot
        factor = 2.0 if hypoxic else 1.0
        uptake = 6.0 * factor * 2.0 / (0.5 + 2.0)
        yield_ratio = 1.8 if hypoxic else 1.2
        release = uptake * yield_ratio
        assert final.cell_column("metabolic_uptake_glucose")[0] == pytest.approx(uptake)
        assert final.cell_column("metabolic_release_lactate")[0] == pytest.approx(release)
        assert final.cell_column("metabolic_uptake_oxygen")[0] > 0
        assert final.substrate("lactate")[0] == pytest.approx(
            release * float(result.simulation_time) / 2000.0)

    def test_coupled_tissue_model(self, tmp_path):
        run = tissue().simulate(output_dir=tmp_path / "coupled", snapshots=True, cell_capacity=32)
        assert run.cell_count == 4
        np.testing.assert_array_equal(run.final_snapshot.lineage["founder"], 0)
        assert (run.directory / "lineage.csv").is_file()

    def test_change_nutrient_kinetics(self, tmp_path):
        model = load_model(ROOT / "examples/metabolism/model.yaml")
        tumor = model.get_cell_type("HCT116")
        _, oxygen = tumor.phenotype.metabolism.uptake
        for maximum in (4.272, 5.4):
            glucose = MichaelisMenten(substrate="glucose", max_rate=maximum, half_saturation=0.092)
            tumor.configure(metabolism=Metabolism(uptake=[glucose, oxygen]))
            frame = model.simulate(output_dir=tmp_path / str(maximum), snapshots=True).final_snapshot
            c = frame.substrate("glucose")[0]
            assert 1 - c - 0.092 * np.log(c) == pytest.approx(maximum * 60 / 2000, rel=1e-4)
            assert 0 < frame.cell_column("metabolic_uptake_glucose")[0] < maximum

    def test_resume_in_new_directory(self, tmp_path):
        first = load_model().simulate(output_dir=tmp_path / "original", snapshots=True, checkpoint_interval=0.3)
        assert first.checkpoint_path == first.directory / "latest.pc"
        second = load_model().simulate(
            output_dir=tmp_path / "resumed", snapshots=True, resume_from=first.checkpoint_path
        )
        assert second.checkpoint_path is None
        assert second.simulation_time == first.simulation_time
        assert second.cell_count == first.cell_count
        assert [frame.name for frame in second.snapshots] == ["output00000002.json", "final.json"]
        assert second.final_snapshot is not None
        self.assert_same_bits(first.final_snapshot.cells(), second.final_snapshot.cells())
        self.assert_same_bits(first.final_snapshot.fields(), second.final_snapshot.fields())
        self.assert_graphs_equal(first.final_snapshot, second.final_snapshot)

    def assert_same_bits(self, left, right):
        assert left.dtype == right.dtype
        integer_dtype = left.dtype.str.replace("f", "u")
        np.testing.assert_array_equal(left.view(integer_dtype), right.view(integer_dtype))

    def assert_cell_layouts_equal(self, legacy, compact):
        old_labels = legacy.metadata["cells"]["columns"]
        timers = [label["index"] for label in old_labels if label["name"] == "elapsed_time_in_phase"]
        assert len(timers) == 2
        expected = [
            dict(label, index=label["index"] - (label["index"] > timers[1]))
            for label in old_labels if label["index"] != timers[1]
        ]
        assert compact.metadata["cells"]["columns"] == expected
        self.assert_same_bits(np.delete(legacy.cells(), timers[1], axis=1), compact.cells())

    def assert_graphs_equal(self, legacy, compact):
        assert legacy.metadata["graphs"].keys() == compact.metadata["graphs"].keys()
        for graph in legacy.metadata["graphs"]:
            expected = legacy.graph(graph)
            actual = compact.graph(graph)
            for original, decoded in zip(expected, actual):
                assert not decoded.flags.writeable
                np.testing.assert_array_equal(original, decoded)

    def test_run_and_read_snapshots(self, tmp_path):
        directory = tmp_path
        result = load_model().simulate(
            output_dir=directory / "saved run", snapshots=True, snapshot_format="legacy"
        )

        assert result.cell_count == 48
        assert result.simulation_wall_seconds > 0
        assert result.snapshots[0].name == "initial.json"
        assert result.snapshots[-1].name == "final.json"
        assert "output00000001.json" in [path.name for path in result.snapshots]
        assert (result.directory / "run.json").is_file()
        snapshot = result.final_snapshot
        assert snapshot.cell_count == result.cell_count
        assert snapshot.simulation_time == result.simulation_time
        assert snapshot.time_units == result.time_units

        cells = snapshot.cells()
        assert cells.shape == (48, snapshot.metadata["cells"]["width"])
        assert isinstance(cells, np.memmap)
        assert not cells.flags.writeable
        ids = snapshot.cell_column("ID")
        assert ids.dtype == np.dtype("<u8") and not ids.flags.writeable
        np.testing.assert_array_equal(ids, cells[:, 0])
        positions = snapshot.cell_column("position")
        assert positions.shape == (48, 3)
        np.testing.assert_array_equal(positions, cells[:, 1:4])
        fields = snapshot.fields()
        assert isinstance(fields, np.memmap)
        assert not fields.flags.writeable
        np.testing.assert_array_equal(snapshot.substrate("cytokine"), fields[:, 8])
        with pytest.raises(KeyError):
            snapshot.cell_column("unknown_column")

        model_with_saves = directory / "snapshots.yaml"
        source = MODEL.read_text(encoding="utf-8")
        configured = source.replace(
            "full_data: {interval: 0.25, enable: false}", "full_data: {interval: 0.25, enable: true}"
        )
        assert source != configured
        model_with_saves.write_text(configured, encoding="utf-8")
        repeated = load_model(model_with_saves).simulate(output_dir=directory / "compact", snapshots=False)
        assert repeated.cell_count == result.cell_count
        assert repeated.simulation_time == result.simulation_time
        assert repeated.snapshots == ()
        assert repeated.final_snapshot is None
        assert not (repeated.directory / "final.json").exists()
        with pytest.raises(FileExistsError):
            load_model().simulate(output_dir=repeated.directory)

    def test_device_count_applies_per_simulation(self, tmp_path):
        output = tmp_path
        for devices, error in ((False, TypeError), (0, ValueError), (-1, ValueError)):
            with pytest.raises(error):
                load_model().simulate(output_dir=output / "invalid", gpus=devices)
        assert not (output / "invalid").exists()
        with pytest.raises(ValueError, match="visible"):
            load_model().simulate(output_dir=output / "unavailable", gpus=999999)
        result = load_model().simulate(output_dir=output / "one", gpus=1)
        assert result.cell_count == 48

    def test_host_volume_storage(self, tmp_path):
        output = tmp_path
        for slots, error in (
            (True, TypeError),
            (1.5, TypeError),
            (-1, ValueError),
            (2**32, ValueError),
            (65, ValueError),
        ):
            with pytest.raises(error):
                load_model().simulate(output_dir=output / "invalid", cell_capacity=64, host_volume_slots=slots)
        assert not (output / "invalid").exists()
        reference = load_model().simulate(output_dir=output / "device", cell_capacity=64, snapshots=True)
        with pytest.raises(TypeError):
            load_model().simulate(output_dir=output / "invalid", host_columns="off")
        for slots, host_columns in ((33, False), (64, False), (0, True), (33, True)):
            trial = load_model().simulate(
                output_dir=output / f"{slots}-{host_columns}",
                cell_capacity=64,
                host_volume_slots=slots,
                host_columns=host_columns,
                snapshots=True,
            )
            assert trial.cell_count == reference.cell_count
            for path in reference.directory.iterdir():
                if path.is_file() and path.suffix in {".bin", ".mat", ".json"} and path.name != "run.json":
                    assert path.read_bytes() == (trial.directory / path.name).read_bytes()

    def test_explicit_cell_capacity(self, tmp_path):
        output = tmp_path
        with pytest.raises(ValueError):
            load_model().simulate(output_dir=output / "invalid", cell_capacity=0)
        assert not (output / "invalid").exists()
        with pytest.raises(ValueError, match="capacity must cover the initial population"):
            load_model().simulate(output_dir=output / "too-small", cell_capacity=47)
        result = load_model().simulate(output_dir=output / "sufficient", cell_capacity=48)
        assert result.cell_count == 48

    def test_growth_is_independent_of_reserved_capacity(self, tmp_path):
        directory = tmp_path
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
            load_model(model).simulate(output_dir=directory / str(slots), cell_capacity=slots, snapshots=True)
            for slots in (512, 65_537)
        )
        assert fixed.cell_count == 33 * 2**3
        assert active.cell_count == fixed.cell_count
        assert len(fixed.snapshots) == len(active.snapshots)
        for dense_path, active_path in zip(fixed.snapshots, active.snapshots):
            dense, limited = Snapshot(dense_path), Snapshot(active_path)
            assert dense.simulation_time == limited.simulation_time
            self.assert_same_bits(dense.cells(), limited.cells())
            self.assert_same_bits(dense.fields(), limited.fields())
            self.assert_graphs_equal(dense, limited)

    def test_compact_snapshots_decode_like_legacy(self, tmp_path):
        directory = tmp_path
        legacy = load_model().simulate(
            output_dir=directory / "legacy", snapshots=True, snapshot_format="legacy"
        )
        compact = load_model().simulate(output_dir=directory / "compact", snapshots=True)
        assert len(legacy.snapshots) == len(compact.snapshots)
        for old_path, new_path in zip(legacy.snapshots, compact.snapshots):
            old, new = Snapshot(old_path), Snapshot(new_path)
            assert old.simulation_time == new.simulation_time
            assert new.metadata["schema_version"] == 4
            scalar_type = new.metadata["cells"]["scalar_type"]
            scalar_size = 4 if scalar_type == "f32-le" else 8
            scalar_dtype = np.dtype("<f4" if scalar_size == 4 else "<f8")
            assert old.cells().dtype == new.cells().dtype == scalar_dtype
            assert not new.fields().flags.writeable
            self.assert_same_bits(old.fields(), new.fields())
            for substrate in new.metadata["fields"]["substrates"]:
                actual = new.substrate(substrate["name"])
                if new.metadata["fields"]["layout"].startswith("uniform-"):
                    assert actual.strides == (0,)
                else:
                    assert isinstance(actual, np.memmap)
                assert not actual.flags.writeable
                self.assert_same_bits(old.substrate(substrate["name"]), actual)
            self.assert_cell_layouts_equal(old, new)
            assert isinstance(new.cell_column("position"), np.memmap)
            np.testing.assert_array_equal(new.cell_column("velocity"), old.cell_column("velocity"))
            self.assert_graphs_equal(old, new)
            payload = new_path.parent / new.metadata["fields"]["file"]
            records = 1 if new.metadata["fields"]["layout"].startswith("uniform-") else new.fields().shape[0]
            assert payload.stat().st_size == records * len(new.metadata["fields"]["substrates"]) * scalar_size
        assert list(compact.directory.glob("*_mesh0.mat")) == []
        for name, snapshot in (("legacy", legacy.snapshots[-1]), ("compact", compact.snapshots[-1])):
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/render_svg.py"),
                    str(snapshot),
                    "--substrate",
                    "cytokine",
                    "-o",
                    str(directory / f"{name}.svg"),
                ],
                check=True,
            )
        assert (directory / "legacy.svg").read_bytes() == (directory / "compact.svg").read_bytes()
        with payload.open("r+b") as stream:
            stream.truncate(payload.stat().st_size - 1)
        with pytest.raises(ValueError, match="payload does not match"):
            new.substrate("cytokine")

    def test_compact_cells_preserve_supported_per_cell_overrides(self, tmp_path):
        directory = tmp_path
        (directory / "overrides.csv").write_text(
            "x,y,z,type,damage rate\n10,10,0,tumor,0.2\n20,20,0,tumor,0.8\n40,40,0,t_cell,0.4\n",
            encoding="utf-8",
        )
        model = load_model()
        model.configure_initial_conditions(InitialConditions(positions=directory / "overrides.csv"))
        result = model.simulate(output_dir=directory / "compact", snapshots=True)
        snapshot = Snapshot(result.snapshots[0])
        rate = snapshot.cell_column("damage_rate")
        expected = np.array([0.2, 0.8, 0.4], dtype=rate.dtype)
        np.testing.assert_array_equal(rate, expected)
        defaults = snapshot.metadata["cells"]["type_defaults"]
        count = len(snapshot.metadata["cells"]["types"]) * len(defaults["columns"])
        with (snapshot.path.parent / defaults["file"]).open("rb") as stream:
            stream.seek(count * rate.itemsize)
            assert int.from_bytes(stream.read(4), "little") == 1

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

    def test_long_volume_histories_preserve_the_full_matrix(self, tmp_path):
        directory = tmp_path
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
            load_model(model).simulate(
                output_dir=directory / fmt,
                cell_capacity=3 * count,
                snapshots=True,
                snapshot_format=fmt,
            ).final_snapshot
            for fmt in ("compact", "legacy")
        )
        cells = compact.metadata["cells"]
        total = next(c["index"] for c in cells["columns"] if c["name"] == "total_volume")
        assert total not in cells["profiles"]["columns"]
        self.assert_cell_layouts_equal(legacy, compact)
        self.assert_same_bits(compact.fields(), legacy.fields())
        self.assert_graphs_equal(legacy, compact)

    def test_projected_snapshots_preserve_division_death_and_contacts(self, tmp_path):
        directory = tmp_path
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
            load_model(model).simulate(output_dir=directory / fmt, snapshots=True, snapshot_format=fmt)
            for fmt in ("compact", "legacy")
        )
        assert compact.cell_count > count
        assert compact.final_snapshot.cell_column("dead").sum() > 0
        assert len(compact.snapshots) == len(legacy.snapshots)
        for path, original in zip(compact.snapshots, legacy.snapshots):
            frame, full = Snapshot(path), Snapshot(original)
            assert frame.simulation_time == full.simulation_time
            assert (path.parent / frame.metadata["cells"]["file"]).stat().st_size < (
                original.parent / full.metadata["cells"]["file"]
            ).stat().st_size // 2
            self.assert_cell_layouts_equal(full, frame)
            self.assert_same_bits(frame.fields(), full.fields())
            self.assert_graphs_equal(full, frame)

        profiles = frame.metadata["cells"]["profiles"]
        assert profiles["count"] < frame.cell_count
        profile_path = frame.path.parent / profiles["file"]
        with profile_path.open("r+b") as stream:
            stream.seek(-4, os.SEEK_END)
            stream.write(profiles["count"].to_bytes(4, "little"))
        with pytest.raises(ValueError, match="invalid cell profile index"):
            frame.cell_column("dead")
        with profile_path.open("r+b") as stream:
            stream.truncate(profile_path.stat().st_size - 1)
        with pytest.raises(ValueError, match="profiles do not match"):
            frame.cell_column("dead")

        graph = frame.path.parent / frame.metadata["graphs"]["neighbors"]
        with graph.open("r+b") as stream:
            stream.seek(-4, os.SEEK_END)
            stream.write(frame.cell_count.to_bytes(4, "little"))
        with pytest.raises(ValueError, match="invalid graph target"):
            frame.graph()

    def test_native_failure_preserves_model(self, tmp_path):
        model = load_model()
        model.duration = -1
        output = tmp_path / "failed"
        with pytest.raises(ValueError, match="Invalid simulation time"):
            model.simulate(output_dir=output)
        assert (output / "model.yaml").is_file()
        assert not (output / "run.json").exists()
