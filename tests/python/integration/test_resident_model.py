"""Exercise the standalone CUDA timestep with snapshot and forced-event checks."""

import math
import re
import struct
import subprocess
from copy import deepcopy
from pathlib import Path

import pytest
from physicell import Snapshot
from resident_cases import (
    ROOT,
    SOURCE,
    configure,
    contact_sets,
    load_mat,
    named,
    read_column,
    read_model,
    run,
    run_model,
    write_model,
)

pytestmark = pytest.mark.gpu


def check_yaml_errors(directory):
    model = directory / "invalid.yaml"
    for contents, diagnostic in (
        ("domain: {}\ndomain: {}\n", "duplicate key domain"),
        ("overall: [\n", "YAML line"),
        ("overall: {max_time: bogus}\n", "expected a finite number"),
        ("overall: {max_time: 1}\n", "missing required field domain"),
    ):
        model.write_text(contents)
        run = subprocess.run(
            [str(ROOT / "project_gpu"), str(model)], cwd=ROOT, capture_output=True, text=True
        )
        assert run.returncode != 0 and diagnostic in run.stderr, run

    for option, value in (
        ("gpu_mechanics_bin_width", "17"),
        ("gpu_spring_degree", "0"),
        ("gpu_mechanics_work", "slab"),
    ):
        config = read_model(SOURCE)
        config["options"][option] = value
        write_model(config, model)
        run = subprocess.run(
            [str(ROOT / "project_gpu"), str(model)], cwd=ROOT, capture_output=True, text=True
        )
        assert run.returncode != 0 and f"options.{option}" in run.stderr, run


def check_snapshot_write_error(directory):
    filename, _ = configure(directory, "generated")
    failed_output = directory / "async-write-error"
    (failed_output / "final_cells.mat").mkdir(parents=True)
    command = [str(ROOT / "project_gpu"), str(filename), "--run-dir", str(failed_output)]
    failed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert failed.returncode != 0 and "Cannot open snapshot payload" in failed.stderr, failed
    assert str(failed_output / "final_cells.mat") in failed.stderr, failed
    assert not (failed_output / "final.json").exists()
    assert not (failed_output / "run.json").exists()
    print("Default CUDA snapshot writer propagates write errors")


def check_rate_columns_during_population_changes(directory, scalar):
    for case in ("division", "removal"):
        filename, output = configure(directory, case)
        config = read_model(filename)
        config["user_parameters"]["number_of_cells"]["value"] = "0"
        output = output.with_name("rate-" + output.name)
        config["save"]["folder"] = str(output)
        for axis in "xyz":
            config["domain"][f"{axis}_min"] = "0"
            config["domain"][f"{axis}_max"] = "180"
            config["domain"][f"d{axis}"] = "30"
        positions = config["initial_conditions"]["cell_positions"]
        positions["folder"] = str(directory)
        positions["filename"] = "rate-cells.csv"
        (directory / "rate-cells.csv").write_text(
            "x,y,z,type,anti_tumoral_factor secretion,apoptosis\n"
            "45,45,45,tumor,3.125,skip\n"
            "90,90,90,t_cell,2.25,0.0007\n"
            "135,135,135,macrophage,5.25,0.0009\n"
        )
        tumor = named(config["cell_definitions"], "tumor")["phenotype"]
        if case == "division":
            tumor["cycle"]["phase_transition_rates"][0]["value"] = "100"
        write_model(config, filename)
        assert run_model(ROOT / "project_gpu", filename) == (4 if case == "division" else 2)
        actual = dict(
            zip(
                read_column(output, "ID"),
                zip(read_column(output, "secretion_rates"), read_column(output, "death_rates")),
            )
        )
        expected = {1: (2.25, scalar(0.0007)), 2: (5.25, scalar(0.0009))}
        if case == "division":
            expected.update({0: (3.125, 0.0), 3: (3.125, 0.0)})
        assert actual == expected, (case, actual)
    print("Mutable rate columns passed daughter inheritance and swap-removal")


def check_removal_order(directory):
    """Exercise tail chains, simultaneous births and a partial last CUDA block."""
    filename, output = configure(directory, "removal")
    config = read_model(filename)
    config["user_parameters"]["number_of_cells"]["value"] = "0"
    config["overall"]["max_time"] = "0"
    config["options"]["disable_automated_spring_adhesions"] = "true"
    for axis in "xyz":
        config["domain"].update({f"{axis}_min": "0", f"{axis}_max": "600", f"d{axis}": "30"})
    positions = config["initial_conditions"]["cell_positions"]
    positions.update(folder=str(directory), filename="vacancies.csv")
    t_cell = named(config["cell_definitions"], "t_cell")["phenotype"]
    t_cell["cycle"]["phase_transition_rates"][0]["value"] = "100"
    for count, removed, divide in (
        (10, {1, 6, 7, 9}, set()),
        (267, {i for i in range(267) if i % 3 != 0}, {0, 3, 240}),
        (131, set(range(131)), set()),
    ):
        target = output.with_name(f"vacancies-{count}")
        config["save"]["folder"] = str(target)
        with (directory / positions["filename"]).open("w") as stream:
            stream.write("x,y,z,type,anti_tumoral_factor secretion\n")
            for i in range(count):
                kind = "tumor" if i in removed else "t_cell" if i in divide else "macrophage"
                stream.write(
                    f"{45 + 48 * (i % 10)},{45 + 48 * (i // 10 % 10)},{45 + 48 * (i // 100)},{kind},{i + 1}\n"
                )
        write_model(config, filename)
        # CPU semantics append daughters, then swap each victim with the
        # current last cell. A later victim may have already moved.
        ids = list(range(count + len(divide)))
        sources = list(range(count)) + sorted(divide)
        for victim in sorted(removed):
            slot = ids.index(victim)
            ids[slot] = ids[-1]
            ids.pop()
        assert run_model(ROOT / "project_gpu", filename) == len(ids)
        assert read_column(target, "ID") == tuple(ids)
        assert read_column(target, "secretion_rates") == tuple(sources[i] + 1 for i in ids)
    print("Ordered removal chains and simultaneous division passed")


@pytest.fixture(scope="module")
def fp32():
    report = subprocess.run(
        [ROOT / "project_gpu", "--validate", SOURCE], cwd=ROOT, text=True, capture_output=True, check=True
    )
    return report.stdout.rstrip().endswith("(fp32)")


@pytest.fixture(scope="module")
def scalar(fp32):
    if fp32:
        return lambda value: struct.unpack("f", struct.pack("f", value))[0]
    return float


def test_initial_conditions(tmp_path, scalar):
    directory = tmp_path
    check_yaml_errors(directory)
    count, gpu = run(directory, "parity")
    assert count == 48
    assert read_column(gpu, "ID") == tuple(range(48))
    _, _, field = load_mat(gpu / "final_microenvironment0.mat")
    assert all(math.isfinite(value) for value in field)
    for case in ("seed-v1", "seed-v2"):
        count, initial_gpu = run(directory, case)
        assert count == 8
        assert read_column(initial_gpu, "ID", snapshot="initial") == tuple(range(8))
        if case == "seed-v2":
            assert read_column(initial_gpu, "total_volume", snapshot="initial")[7] == 3000
            assert read_column(initial_gpu, "sample")[6] == 8.0
            assert read_column(initial_gpu, "migration_speed")[-2:] == (scalar(0.31), scalar(0.41))
            assert read_column(initial_gpu, "secretion_rates")[6] == 3.125
            assert read_column(initial_gpu, "death_rates")[6] == scalar(0.0007)
            assert all(
                2800 <= value <= 2900
                for cell_type, value in zip(
                    read_column(initial_gpu, "cell_type", snapshot="initial"),
                    read_column(initial_gpu, "total_volume", snapshot="initial"),
                )
                if cell_type == 0
            )
    print("Initial snapshot checks passed for both CSV versions, random placement and distributions")
    check_snapshot_write_error(directory)


def test_initial_fields(tmp_path):
    directory = tmp_path
    for case in ("field-csv", "field-matlab", "field-csv-unlabeled"):
        count, field = run(directory, case)
        assert count == 0
        width, voxels, values = load_mat(field / "initial_microenvironment0.mat")
        assert (width, voxels) == (9, 27)
        assert load_mat(field / "final_microenvironment0.mat") == (width, voxels, values)
        assert all(values[width * i + 4 + s] == i + s / 8 for i in range(voxels) for s in range(5))
        print(f"Initial {case} snapshot passed")

    for case in ("field-csv-duplicate", "field-matlab-duplicate"):
        filename, _ = configure(directory, case)
        result = subprocess.run(
            [str(ROOT / "project_gpu"), str(filename)], cwd=ROOT, capture_output=True, text=True
        )
        assert result.returncode != 0 and "repeats the same voxel" in result.stderr, result

    for case, message in (
        ("field-csv-outside", "outside the configured domain"),
        ("field-matlab-nonfinite", "requires finite concentrations"),
    ):
        filename, _ = configure(directory, case)
        result = subprocess.run(
            [str(ROOT / "project_gpu"), str(filename)], cwd=ROOT, capture_output=True, text=True
        )
        assert result.returncode == 1 and message in result.stderr, result


def test_initial_csv_preserves_omitted_substrate_defaults(tmp_path):
    filename, output = configure(tmp_path, "field-csv")
    model = read_model(filename)
    substrates = model["microenvironment_setup"]["substrates"]
    defaults = [10 + index for index in range(len(substrates))]
    for substrate, value in zip(substrates, defaults):
        substrate["initial_condition"] = str(value)

    field_file = Path(model["microenvironment_setup"]["options"]["initial_condition"]["filename"])
    field_file.write_text(
        "x,y,z," + substrates[0]["name"] + "\n" + "".join(
            f"{x + 0.5},{y + 0.5},{z + 0.5},{100 + x + 3 * y + 9 * z}\n"
            for z in range(3)
            for y in range(3)
            for x in range(3)
        )
    )
    write_model(model, filename)
    assert run_model(ROOT / "project_gpu", filename) == 0

    width, voxels, values = load_mat(output / "initial_microenvironment0.mat")
    assert (width, voxels) == (9, 27)
    for voxel in range(voxels):
        x, y, z = voxel % 3, voxel // 3 % 3, voxel // 9
        assert values[width * voxel + 4] == 100 + x + 3 * y + 9 * z
        for substrate in range(1, len(substrates)):
            assert values[width * voxel + 4 + substrate] == defaults[substrate]


def test_fixed_field_snapshot(tmp_path):
    filename, output = configure(tmp_path, "field-csv")
    model = read_model(filename)
    substrate = model["microenvironment_setup"]["substrates"][0]
    substrate["Dirichlet_boundary_condition"] = {"enabled": "true", "value": "30"}
    substrate["Dirichlet_options"] = [
        {"ID": "xmin", "enabled": "false"},
        {"ID": "zmax", "enabled": "true", "value": "50"},
    ]
    write_model(model, filename)
    assert run_model(ROOT / "project_gpu", filename) == 0
    width, count, values = load_mat(output / "final_microenvironment0.mat")
    assert (width, count) == (9, 27)
    for voxel in range(count):
        x, y, z = voxel % 3, voxel // 3 % 3, voxel // 9
        expected = 50 if z == 2 else 30 if x == 2 or y in (0, 2) or z == 0 else voxel
        assert values[width * voxel + 4] == expected
        assert values[width * voxel + 5] == voxel + 1 / 8


def test_generated_cells(tmp_path):
    directory = tmp_path
    count, generated = run(directory, "generated")
    assert count == 192
    width, voxels, values = load_mat(generated / "initial_microenvironment0.mat")
    assert all(values[width * i + 4 + s] == (s + 1) / 8 for i in range(voxels) for s in range(5))
    assert read_column(generated, "ID", snapshot="initial") == tuple(range(192))
    assert read_column(generated, "cell_type", snapshot="initial") == (0.0,) * 64 + (1.0,) * 64 + (2.0,) * 64
    reference = {f.name: f.read_bytes() for f in generated.iterdir() if f.suffix in (".mat", ".txt")}
    replay_dir = directory / "replay"
    replay_dir.mkdir()
    _, replay = run(replay_dir, "generated")
    assert all((replay / name).read_bytes() == data for name, data in reference.items())
    for line in (generated / "final_cell_neighbor_graph.txt").read_text().splitlines():
        links = [int(target) for target in line.partition(":")[2].strip().split(",") if target]
        assert links == sorted(links)
    print("Device-generated seeding, ordered voxel membership, and replay passed")


def set_rules(model, directory, rules):
    path = directory / "rules.csv"
    path.write_text(rules)
    model["cell_rules"] = [
        {"enabled": "true", "protocol": "CBHG", "version": "3.0", "format": "csv",
         "folder": str(directory), "filename": path.name}
    ]


def test_other_dead_phagocytosis_rule_preserves_spatial_mechanics(tmp_path, monkeypatch):
    model = read_model(ROOT / "tests/fixtures/growing/model.yaml")
    model["overall"]["max_time"] = "0"
    model["initial_conditions"]["cell_positions"]["enabled"] = "false"
    model["user_parameters"]["number_of_cells"]["value"] = "1"
    set_rules(model, tmp_path, "spheroid,volume,increases,phagocytose other dead cell,1,1,1,0\n")
    filename = tmp_path / "rules.yaml"
    write_model(model, filename)
    monkeypatch.setenv("PHYSICELL_REPORT_PHASE_TIMES", "1")

    result = subprocess.run(
        [ROOT / "project_gpu", filename, "--run-dir", tmp_path / "output", "--snapshots", "off"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    assert "mechanics spatial" in result.stderr


def test_volume_rule_drives_substrate_uptake(tmp_path):
    model = read_model(ROOT / "tests/fixtures/growing/model.yaml")
    model["overall"]["max_time"] = "0.25"
    model["save"]["folder"] = str(tmp_path / "output")
    model["initial_conditions"]["cell_positions"] = dict(enabled=True, filename=str(tmp_path / "cells.csv"))
    (tmp_path / "cells.csv").write_text("x,y,z,type\n0,0,0,spheroid\n")
    model["user_parameters"]["number_of_cells"]["value"] = "0"
    model["cell_definitions"][0]["phenotype"]["secretion"][0].update(uptake_rate="0", secretion_rate="0")
    set_rules(model, tmp_path, "spheroid,volume,increases,nutrient uptake,2,1,1,0\n")
    filename = tmp_path / "rules.yaml"
    write_model(model, filename)

    assert run_model(ROOT / "project_gpu", filename) == 1
    final = Snapshot(tmp_path / "output" / "final.json")
    assert final.cell_column("uptake_rates")[0] > 1
    assert final.substrate("nutrient").min() < 1


@pytest.mark.parametrize("width", ["10", "30"])
def test_rule_expands_mechanics_contact_search(tmp_path, width):
    model = read_model(ROOT / "tests/fixtures/growing/model.yaml")
    model["overall"]["max_time"] = "0.125"
    model["options"]["gpu_mechanics_bin_width"] = width
    output = tmp_path / "output"
    model["save"]["folder"] = str(output)
    model["initial_conditions"]["cell_positions"] = dict(enabled=True, filename=str(tmp_path / "cells.csv"))
    (tmp_path / "cells.csv").write_text("x,y,z,type\n-15,0,0,spheroid\n35,0,0,spheroid\n")
    model["user_parameters"]["number_of_cells"]["value"] = "0"
    set_rules(model, tmp_path, "spheroid,volume,increases,relative maximum adhesion distance,8,1,1,0\n")
    filename = tmp_path / "rules.yaml"
    write_model(model, filename)

    assert run_model(ROOT / "project_gpu", filename) == 2
    final = Snapshot(output / "final.json")
    assert min(final.cell_column("relative_maximum_adhesion_distance")) > 7
    assert contact_sets(output / "final_cell_neighbor_graph.txt") == {0: {1}, 1: {0}}


@pytest.mark.parametrize("generated", [False, True])
def test_planar_model(tmp_path, generated):
    model = read_model(ROOT / "tests/fixtures/growing/model.yaml")
    model["domain"]["use_2D"] = "true"
    model["overall"]["max_time"] = "0.375"
    output = tmp_path / "output"
    model["save"]["folder"] = str(output)
    nutrient = model["microenvironment_setup"]["substrates"][0]
    nutrient["physical_parameter_set"]["decay_rate"] = "1"
    nutrient["Dirichlet_options"] = [{"ID": "zmax", "enabled": "true", "value": "99"}]
    phenotype = model["cell_definitions"][0]["phenotype"]
    phenotype["secretion"][0]["uptake_rate"] = "0"
    set_rules(model, tmp_path, "spheroid,nutrient,increases,cycle entry,10,0.1,1,0\n")
    phenotype["motility"]["options"]["enabled"] = "true"
    phenotype["motility"]["persistence_time"] = "0.1"

    model["initial_conditions"]["cell_positions"] = dict(
        enabled=not generated, filename=str(tmp_path / "cells.csv")
    )
    (tmp_path / "cells.csv").write_text("x,y,z,type\n0,0,17,spheroid\n")
    model["user_parameters"]["number_of_cells"]["value"] = "1" if generated else "0"
    insertion = tmp_path / "insert.csv"
    insertion.write_text("x,y,z,type\n40,40,-17,spheroid\n")
    model["cell_insertions"] = [{"time": "0.125", "positions": str(insertion)}]

    filename = tmp_path / "planar.yaml"
    write_model(model, filename)
    assert run_model(ROOT / "project_gpu", filename) == 3
    initial = Snapshot(output / "initial.json")
    final = Snapshot(output / "final.json")
    assert (initial.cell_column("position")[:, 2] == 0).all()
    positions = final.cell_column("position")
    assert (positions[:, 2] == 0).all()
    assert (positions[0, :2] != initial.cell_column("position")[0, :2]).any()
    assert final.cell_column("current_cycle_phase_exit_rate").max() > 0
    assert final.substrate("nutrient").shape == (12 * 12,)
    assert final.substrate("nutrient") == pytest.approx([1 / (1 + 0.125 / 2) ** 8] * (12 * 12))


@pytest.mark.parametrize("behavior", ["attack", "transformation"])
def test_rules_read_cell_signals(tmp_path, behavior):
    model = read_model(ROOT / "tests/fixtures/growing/model.yaml")
    model["domain"]["use_2D"] = "true"
    model["overall"].update(max_time="0.375", dt_phenotype="0.125", dt_mechanics="0.125")
    output = tmp_path / "output"
    model["save"]["folder"] = str(output)
    model["initial_conditions"]["cell_positions"] = dict(enabled=True, filename=str(tmp_path / "cells.csv"))
    target = model["cell_definitions"][0]
    for name in ("cell_cell_adhesion_strength", "cell_cell_repulsion_strength"):
        target["phenotype"]["mechanics"][name] = "0"
    actor = deepcopy(target)
    actor.update(name="actor", ID="1")
    model["cell_definitions"].append(actor)
    (tmp_path / "cells.csv").write_text("x,y,z,type\n0,0,0,spheroid\n5,0,0,actor\n")

    if behavior == "attack":
        actor["phenotype"]["cell_interactions"] = {"attack_damage_rate": "100", "attack_duration": "100"}
        set_rules(
            model, tmp_path,
            "actor,contact with spheroid,increases,attack spheroid,100,0.1,1,0\n"
            "actor,pressure,increases,migration speed,4,0.1,1,0\n"
            "spheroid,damage,increases,apoptosis,100,0.1,1,0\n"
            "spheroid,dead,increases,nutrient secretion,2,0.1,1,1\n"
            "spheroid,dead,increases,nutrient uptake,2,0.1,1,1\n"
            "spheroid,dead,increases,nutrient export,2,0.1,1,1\n",
        )
    else:
        named(target["phenotype"]["death"], "apoptosis")["death_rate"] = "100"
        converted = deepcopy(actor)
        converted.update(name="converted", ID="2")
        model["cell_definitions"].append(converted)
        set_rules(model, tmp_path, "actor,contact with dead cell,increases,transform to converted,100,0.1,1,0\n")

    filename = tmp_path / "rules.yaml"
    write_model(model, filename)
    assert run_model(ROOT / "project_gpu", filename) == 2
    final = Snapshot(output / "final.json")
    assert final.cell_column("dead").tolist() == [1, 0]
    if behavior == "attack":
        assert final.cell_column("damage")[0] >= 12.5
        assert final.cell_column("migration_speed")[1] > 1
        assert final.cell_column("attack_rates")[1, 0] > 50
        assert final.cell_column("secretion_rates")[0] > 1
        assert final.cell_column("uptake_rates")[0] > 1
        assert final.cell_column("net_export_rates")[0] > 1
    else:
        assert final.cell_column("cell_type").tolist() == [0, 2]


@pytest.mark.parametrize("bin_width", ["10", "30"], ids=["spatial", "indexed"])
def test_immovable_cells_observe_contact_rules(tmp_path, bin_width):
    model = read_model(ROOT / "tests/fixtures/growing/model.yaml")
    model["domain"]["use_2D"] = "true"
    model["overall"].update(max_time="0.375", dt_phenotype="0.125", dt_mechanics="0.125")
    model["options"]["gpu_mechanics_bin_width"] = bin_width
    output = tmp_path / "output"
    model["save"]["folder"] = str(output)
    model["initial_conditions"]["cell_positions"] = dict(enabled=True, filename=str(tmp_path / "cells.csv"))
    (tmp_path / "cells.csv").write_text(
        "x,y,z,type,is_movable\n0,0,0,spheroid,0\n5,0,0,spheroid,1\n65,0,0,spheroid,0\n"
    )
    set_rules(model, tmp_path, "spheroid,contact with live cell,increases,nutrient secretion,2,0.1,1,0\n")
    filename = tmp_path / "rules.yaml"
    write_model(model, filename)

    assert run_model(ROOT / "project_gpu", filename) == 3
    final = Snapshot(output / "final.json")
    assert final.cell_column("secretion_rates").ravel().tolist() == pytest.approx([2 / 1.1, 2 / 1.1, 0])
    positions = final.cell_column("position")
    assert positions[0].tolist() == [0, 0, 0]
    assert positions[1, 0] > 5
    assert positions[2].tolist() == [65, 0, 0]


def test_contact_sets(tmp_path, fp32):
    directory = tmp_path
    count, sparse = run(directory, "compact-bins")
    assert count == 3
    graph = contact_sets(sparse / "final_cell_neighbor_graph.txt")
    assert graph[0] == {1} and graph[1] == {0}
    assert not graph.get(2)
    print("Compact mechanics contacts across a voxel boundary and empty bins passed")

    count, wide = run(directory, "wide-contacts")
    assert count == 3
    graph = contact_sets(wide / "final_cell_neighbor_graph.txt")
    positions = ((29, 44, 44), (61, 44, 44), (135, 75, 75))
    for actor, position in enumerate(positions):
        expected = {
            target
            for target, other in enumerate(positions)
            if target != actor and math.dist(position, other) < 50
        }
        assert graph.get(actor, set()) == expected, (actor, expected, graph)
    expected_pressure = (1 - 32 / 40) ** 2 / 0.027288820670331
    pressure = read_column(wide, "pressure")
    assert all(
        math.isclose(value, expected_pressure, rel_tol=2e-6 if fp32 else 1e-10) for value in pressure[:2]
    )
    assert pressure[2] == 0
    print("Wide-contact all-pairs oracle passed")


def test_secretion_order(tmp_path):
    directory = tmp_path
    count, transport = run(directory, "transport-order")
    width, voxels, field = load_mat(transport / "final_microenvironment0.mat")
    assert count == 1 and voxels == 2
    assert math.isclose(field[4], 1.0, rel_tol=1e-10) and field[width + 4] == 0.0
    print("Two-voxel diffusion-before-secretion contract passed")

    count, transport = run(directory, "transport-shared")
    width, voxels, field = load_mat(transport / "final_microenvironment0.mat")
    assert count == 2 and voxels == 2
    # With dt = 0.01 and unit cell and voxel volumes, the first cell produces 1
    # and the second divides it by 2. Reversing the order would produce 1.
    assert math.isclose(field[4], 0.5, rel_tol=1e-10) and field[width + 4] == 0.0
    print("Shared-voxel resident secretion order passed")


@pytest.mark.parametrize(("event", "count"), [("division", 2), ("fusion", 1), ("ingest", 1)])
def test_internalized_substrates_follow_cell_events(tmp_path, event, count):
    filename, output = configure(tmp_path, event)
    model = read_model(filename)
    model["overall"].update(max_time="0", dt_diffusion="0.01", dt_phenotype="0.1", dt_mechanics="0.1")
    for axis in "xyz":
        model["domain"].update({f"{axis}_max": "60", f"d{axis}": "10"})
    model["user_parameters"]["number_of_cells"]["value"] = "0"
    positions = model["initial_conditions"]["cell_positions"]
    positions.update(enabled="true", folder=str(tmp_path), filename="cells.csv")
    cells = "x,y,z,type\n27,27,27,tumor\n"
    if event != "division":
        cells += "28,27,27,t_cell\n"
    (tmp_path / "cells.csv").write_text(cells)

    microenvironment = model["microenvironment_setup"]
    microenvironment["options"]["track_internalized_substrates_in_each_agent"] = "true"
    substrate = microenvironment["substrates"][0]
    solute = substrate["name"]
    substrate["initial_condition"] = "1"
    substrate["physical_parameter_set"].update(diffusion_coefficient="0", decay_rate="0")
    for definition in model["cell_definitions"]:
        named(definition["phenotype"]["secretion"], solute).update(
            secretion_rate="0", uptake_rate="1", net_export_rate="0"
        )
    if event == "division":
        tumor = named(model["cell_definitions"], "tumor")["phenotype"]
        tumor["cycle"]["phase_transition_rates"][0].update(value="100", fixed_duration="true")
    write_model(model, filename)

    assert run_model(ROOT / "project_gpu", filename) == count
    initial = Snapshot(output / "initial.json")
    final = Snapshot(output / "final.json")
    loss = (initial.substrate(solute) - final.substrate(solute)).sum(dtype="float64") * 1000
    amounts = final.cell_column("internalized_total_substrates")[:, 0]
    assert loss > 0
    assert amounts == pytest.approx([loss / count] * count, rel=1e-6)


def test_per_cell_attachment_limits_enable_springs(tmp_path):
    filename, output = configure(tmp_path, "empty")
    model = read_model(filename)
    for axis in "xyz":
        model["domain"].update({f"{axis}_max": "60", f"d{axis}": "10"})
    model["options"]["disable_automated_spring_adhesions"] = "false"
    for definition in model["cell_definitions"]:
        definition["phenotype"]["mechanics"].update(
            maximum_number_of_attachments="0", attachment_rate="1000", detachment_rate="0"
        )
    model["initial_conditions"]["cell_positions"].update(
        enabled="true", folder=str(tmp_path), filename="cells.csv"
    )
    (tmp_path / "cells.csv").write_text(
        "x,y,z,type,maximum number of cell attachments\n"
        "27,27,27,tumor,1\n"
        "28,27,27,tumor,1\n"
    )
    write_model(model, filename)

    assert run_model(ROOT / "project_gpu", filename) == 2
    assert contact_sets(output / "final_spring_attached_cells_graph.txt") == {0: {1}, 1: {0}}


@pytest.mark.parametrize("diffusion", ["0", "100"])
def test_cell_exchange_preserves_fixed_faces(tmp_path, diffusion):
    filename, output = configure(tmp_path, "transport-order")
    model = read_model(filename)
    model["overall"]["max_time"] = "0.02"
    substrates = model["microenvironment_setup"]["substrates"]
    for substrate in substrates:
        substrate["physical_parameter_set"]["diffusion_coefficient"] = diffusion
    substrate = named(substrates, "anti_tumoral_factor")
    xmin = next(face for face in substrate["Dirichlet_options"] if face["ID"] == "xmin")
    xmin.update(enabled="true", value="30")
    write_model(model, filename)
    assert run_model(ROOT / "project_gpu", filename) == 1
    _, voxels, field = load_mat(output / "final_microenvironment0.mat")
    assert voxels == 2 and field[4] == 30.0


def test_removal_and_rate_columns(tmp_path, scalar):
    directory = tmp_path
    check_rate_columns_during_population_changes(directory, scalar)
    check_removal_order(directory)


@pytest.mark.parametrize("ids", [(42, 0, 19), (10, 49, 3)])
def test_asymmetric_division_with_sparse_type_ids(tmp_path, ids):
    filename, output = configure(tmp_path, "asymmetric")
    model = read_model(filename)
    for definition, cell_type in zip(model["cell_definitions"], ids):
        definition["ID"] = str(cell_type)
    write_model(model, filename)

    assert run_model(ROOT / "project_gpu", filename) == 64
    final_types = read_column(output, "cell_type")
    assert final_types.count(ids[0]) == 16
    assert final_types.count(ids[1]) == 32
    assert final_types.count(ids[2]) == 16


@pytest.mark.parametrize(
    "case",
    (
        "division",
        "asymmetric",
        "death",
        "removal",
        "necrosis",
        "fusion",
        "ingest",
        "springs",
        "attack",
        "transformation",
        "empty",
        "ingest-chain",
        "death-template-isolation",
    ),
)
def test_cell_events(tmp_path, case, scalar):
    directory = tmp_path
    count, output = run(directory, case)
    if case in ("division", "asymmetric"):
        assert count == 64
        assert math.isclose(sum(read_column(output, "sample")), 96.0)
        if case == "asymmetric":
            assert read_column(output, "cell_type").count(1.0) == 32
    if case == "death":
        assert count == 48
        assert sum(read_column(output, "dead")) == 16
    if case == "removal":
        assert count == 32
        survivors = {
            cell_id
            for cell_id, cell_type in zip(
                read_column(output, "ID", snapshot="initial"),
                read_column(output, "cell_type", snapshot="initial"),
            )
            if cell_type != 0
        }
        assert set(read_column(output, "ID")) == survivors
    if case == "death-template-isolation":
        assert count == 32
        death_by_type = list(zip(read_column(output, "cell_type"), read_column(output, "dead")))
        assert death_by_type.count((1.0, 1.0)) == 16
        assert death_by_type.count((2.0, 0.0)) == 16
    if case == "necrosis":
        phases = read_column(output, "current_phase")
        assert phases.count(102.0) == 16
        assert all(
            rate == scalar(0.08)
            for phase, rate in zip(phases, read_column(output, "fluid_change_rate"))
            if phase == 102.0
        )
    if case in ("fusion", "ingest"):
        assert count < 48
        # The reference transfers custom mass in phagocytosis. Fusion
        # keeps the actor's custom values and discards the target's.
        expected = 96.0 if case == "ingest" else 96.0 - 2 * (48 - count)
        assert math.isclose(sum(read_column(output, "sample")), expected)
        if case == "fusion":
            assert sum(read_column(output, "number_of_nuclei")) == 48
    if case == "springs":
        rows = (output / "final_spring_attached_cells_graph.txt").read_text().splitlines()
        edges = {
            int(key): set(map(int, links.strip().split(","))) if links.strip() else set()
            for key, links in (row.split(":", maxsplit=1) for row in rows)
        }
        assert any(edges.values())
        assert all(
            len(links) <= 2 and all(actor in edges[target] for target in links)
            for actor, links in edges.items()
        )
    if case == "attack":
        assert max(read_column(output, "damage")) > 0.0
    if case == "transformation":
        assert read_column(output, "cell_type").count(0.0) == 0
        assert read_column(output, "fluid_change_rate") == read_column(
            output, "fluid_change_rate", snapshot="initial"
        )
    if case == "empty":
        assert count == 0
    if case == "ingest-chain":
        assert count == 2
        assert read_column(output, "ID") == (0.0, 2.0)
    print(f"Resident CUDA {case} passed ({count} cells)")


def test_capacity(tmp_path):
    directory = tmp_path
    filename, _ = configure(directory, "division")
    config = read_model(filename)
    config["save"]["full_data"]["enable"] = "false"
    write_model(config, filename)
    command = [str(ROOT / "project_gpu"), str(filename)]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True)
    assert re.search(r"Simulated [\d.]+ min with 64 cells", result.stdout), result.stdout

    for invalid in (["0"], ["-1"], ["48x"], [str(2**64)], ["64", "--capacity", "65"]):
        result = subprocess.run([*command, "--capacity", *invalid], cwd=ROOT, capture_output=True, text=True)
        assert result.returncode and "Usage:" in result.stderr, result
    result = subprocess.run([*command, "--capacity", "48"], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode != 0 and "slot or spring degree capacity exhausted" in result.stderr, result
