"""Restart a resident run in a fresh process and compare every subsequent frame."""

import json
import os
from copy import deepcopy

import numpy as np
import pytest
from physicell import Snapshot
from resident_cases import ROOT, configure, launch, named, read_column, read_model, write_model
from storage_cases import regrowth_model

pytestmark = pytest.mark.gpu
MISSING_TARGET = 2**64 - 1


def execute(model, destination, *flags, success=True, memcheck=False):
    result = launch(
        ROOT / "project_gpu", model, "--run-dir", destination, *flags,
        env=dict(os.environ, PHYSICELL_REPORT_STATE="1"), timeout=120, memcheck=memcheck,
    )
    if not success:
        assert result.returncode == 1, result
        return result.stderr
    assert result.returncode == 0, result.stderr + result.stdout
    return next(line for line in result.stderr.splitlines() if line.startswith("CUDA state "))


def model_for(directory, case):
    model, _ = configure(directory, case)
    data = read_model(model)
    data["overall"].update(max_time="0.25", dt_diffusion="0.01", dt_mechanics="0.10", dt_phenotype="0.10")
    data["save"]["full_data"].update(interval="0.05", enable="true")
    if case == "division":
        data["cell_definitions"][0]["phenotype"]["cycle"]["phase_transition_rates"][0]["value"] = "100"
    write_model(data, model)
    return model


@pytest.mark.parametrize(
    ("case", "layout"),
    [
        ("division", "compact"),
        ("removal", "legacy"),
        ("springs", "compact"),
        ("attack", "legacy"),
        ("generated", "compact"),
        ("wide-contacts", "compact"),
        ("seed-v2", "compact"),
        ("empty", "compact"),
    ],
)
def test_restart(tmp_path, case, layout):
    model = model_for(tmp_path, case)
    state = tmp_path / "restart.pc"
    common = ["--capacity", "512", "--snapshot-format", layout]
    if case in ("division", "seed-v2"):
        common += ["--host-columns", "on", "--host-volume-slots", "480"]
    reference = tmp_path / "reference"
    original = execute(model, reference, *common, "--checkpoint", state, "--checkpoint-interval", "0.15")
    assert state.stat().st_size > 0
    resumed = tmp_path / "resumed"
    assert execute(model, resumed, *common, "--resume", state) == original
    expected = {
        p.name
        for p in reference.iterdir()
        if p.name.startswith(("output00000004", "output00000005", "final"))
    }
    assert {"output00000004.json", "output00000005.json", "final.json"} <= expected
    if layout == "legacy":
        expected.add("initial_mesh0.mat")
    assert {p.name for p in resumed.iterdir()} == expected | {"run.json"}
    for name in expected:
        assert (resumed / name).read_bytes() == (reference / name).read_bytes(), name
    for name in ("simulation_time", "cell_count"):
        assert (
            json.loads((resumed / "run.json").read_text())[name]
            == json.loads((reference / "run.json").read_text())[name]
        )


@pytest.mark.parametrize(("code", "phases", "division_index"), [
    (0, (3, 0, 1), 1),
    (1, (3, 2), 1),
    (2, (4, 10, 11), 2),
    (6, (4, 10, 12, 13), 3),
    (7, (18, 17), 1),
])
def test_standard_cycle_division_and_restart(tmp_path, code, phases, division_index):
    model = read_model(ROOT / "tests/fixtures/growing/model.yaml")
    steps = 2 * len(phases)
    end = str((steps - 1) * 0.125)
    model["overall"].update(max_time=end, dt_phenotype="0.125", dt_mechanics="0.125")
    model["save"]["full_data"]["interval"] = "0.125"
    model["initial_conditions"]["cell_positions"]["enabled"] = "false"
    model["user_parameters"]["number_of_cells"]["value"] = "1"
    model["cell_definitions"][0]["phenotype"]["cycle"] = {
        "code": str(code),
        "phase_durations": [
            {"index": index, "fixed_duration": "true", "value": "0.25"} for index in range(len(phases))
        ],
    }
    source = tmp_path / "cycle.yaml"
    write_model(model, source)
    reference = tmp_path / "reference"
    state = tmp_path / "restart.pc"
    execute(source, reference, "--capacity", "16", "--checkpoint", state, "--checkpoint-interval", end)

    initial = Snapshot(reference / "initial.json")
    targets = ("target_solid_nuclear", "target_solid_cytoplasmic")
    initial_targets = [initial.cell_column(target)[0] for target in targets]
    assert all(value > 0 for value in initial_targets)
    for step in range(1, steps + 1):
        index = (step // 2) % len(phases)
        count = 1 if step < 2 * (division_index + 1) else 2
        frame = Snapshot(reference / f"output{step:08}.json")
        assert tuple(frame.cell_column("cycle_model")) == (code,) * count
        assert tuple(frame.cell_column("current_phase")) == (phases[index],) * count
        assert tuple(frame.cell_column("elapsed_time_in_phase")) == ((step % 2) * 0.125,) * count
        for target, value in zip(targets, initial_targets, strict=True):
            expected = value * (2 if 1 <= index <= division_index else 1)
            assert tuple(frame.cell_column(target)) == pytest.approx((expected,) * count)

    resumed = tmp_path / "resumed"
    execute(source, resumed, "--capacity", "16", "--resume", state)
    frame = Snapshot(resumed / f"output{steps:08}.json")
    assert tuple(frame.cell_column("current_phase")) == (phases[0],) * 2
    assert tuple(frame.cell_column("elapsed_time_in_phase")) == (0, 0)


def test_per_cell_parameters_drive_exchange_and_survive_restart(tmp_path):
    source = model_for(tmp_path, "empty")
    model = read_model(source)
    for axis in "xyz":
        model["domain"].update({f"{axis}_max": "60", f"d{axis}": "10"})
    model["overall"].update(max_time="0.25", dt_diffusion="0.01")
    substrate = model["microenvironment_setup"]["substrates"][0]
    solute = substrate["name"]
    substrate["initial_condition"] = "1"
    substrate["physical_parameter_set"].update(diffusion_coefficient="0", decay_rate="0")
    model["microenvironment_setup"]["options"]["track_internalized_substrates_in_each_agent"] = "true"
    tumor = named(model["cell_definitions"], "tumor")["phenotype"]
    named(tumor["secretion"], solute).update(
        secretion_rate="1", secretion_target="1", uptake_rate="0", net_export_rate="0"
    )
    positions = tmp_path / "overrides.csv"
    positions.write_text(
        f"x,y,z,type,{solute} uptake,{solute} secretion target,{solute} export,"
        "adhesive affinity to t_cell,maximum number of cell attachments,damage rate\n"
        "2,2,2,tumor,2,0.5,1,0.25,2,0.2\n"
        "42,42,2,tumor,,,,,,\n"
    )
    model["initial_conditions"]["cell_positions"].update(
        enabled="true", folder=str(tmp_path), filename=positions.name
    )
    write_model(model, source)
    original, resumed = tmp_path / "original", tmp_path / "resumed"
    state = tmp_path / "state.pc"
    execute(source, original, "--checkpoint", state, "--checkpoint-interval", "0.15")
    execute(source, resumed, "--resume", state)
    final = Snapshot(original / "final.json")
    restored = Snapshot(resumed / "final.json")
    np.testing.assert_array_equal(final.cells(), restored.cells())
    np.testing.assert_array_equal(final.fields(), restored.fields())
    assert final.cell_column("uptake_rates")[:, 0] == pytest.approx([2, 0])
    assert final.cell_column("saturation_densities")[:, 0] == pytest.approx([0.5, 1])
    assert final.cell_column("net_export_rates")[:, 0] == pytest.approx([1, 0])
    assert final.cell_column("cell_adhesion_affinities")[0, 1] == pytest.approx(0.25)
    assert final.cell_column("maximum_number_of_attachments")[0] == 2
    assert final.cell_column("damage_rate") == pytest.approx([0.2, 0])
    assert final.cell_column("damage")[0] > 0
    assert final.substrate(solute).min() < 1
    initial = Snapshot(original / "initial.json")
    voxel_volume = np.prod([float(model["domain"][f"d{axis}"]) for axis in "xyz"])
    extracellular_loss = np.sum(initial.substrate(solute) - final.substrate(solute), dtype=np.float64)
    assert final.cell_column("internalized_total_substrates")[:, 0] == pytest.approx(
        [extracellular_loss * voxel_volume, 0], abs=1e-5
    )


@pytest.mark.parametrize("layout", ["compact", "legacy"])
def test_immune_heterogeneity_survives_restart(tmp_path, layout):
    model = ROOT / "examples/immune_heterogeneity/model.yaml"
    state = tmp_path / "attack.pc"
    source, resumed = tmp_path / "source", tmp_path / "resumed"
    flags = ("--snapshot-format", layout)
    original = execute(model, source, *flags, "--checkpoint", state, "--checkpoint-interval", "17")
    assert execute(model, resumed, *flags, "--resume", state) == original
    targets, actors = slice(0, None, 2), slice(1, None, 2)
    final = Snapshot(source / "final.json")
    np.testing.assert_array_equal(final.cells(), Snapshot(resumed / "final.json").cells())
    for frame in (Snapshot(source / "initial.json"), final):
        assert frame.cell_column("attack_rates")[actors, 0] == pytest.approx([2, 2, 2, 2, 2, 0])
        assert frame.cell_column("immunogenicities")[targets, 1] == pytest.approx([1, 1, 1, 1, 0, 1])
        assert frame.cell_column("attack_damage_rate")[actors] == pytest.approx([0.01, 0.03, 0.01, 0.03, 0.03, 0.03])
        assert frame.cell_column("damage_repair_rate")[targets] == pytest.approx([0.01, 0.01, 0.05, 0.05, 0.01, 0.01])
    assert final.cell_column("total_attack_time")[targets] == pytest.approx([30, 30, 30, 30, 0, 0])
    assert final.cell_column("attack_total_damage_delivered")[actors] == pytest.approx(
        [0.3, 0.9, 0.3, 0.9, 0, 0], rel=1e-5
    )
    damage = final.cell_column("damage")[targets]
    assert 0 < damage[2] < damage[0] and 0 < damage[3] < damage[1]
    assert damage[1::2] == pytest.approx(3 * damage[::2], rel=1e-5)
    assert damage[4] == damage[5] == 0


def attack_model(directory):
    model = read_model(ROOT / "tests/fixtures/growing/model.yaml")
    model["overall"].update(max_time="0.125", dt_phenotype="0.125", dt_mechanics="0.125")
    model["save"]["full_data"]["interval"] = "0.125"
    model["initial_conditions"]["cell_positions"]["folder"] = str(directory)
    actor = deepcopy(model["cell_definitions"][0])
    actor.update(name="actor", ID="1")
    actor["phenotype"]["cell_interactions"] = {
        "attack_rates": [{"name": "spheroid", "value": "100"}],
        "attack_damage_rate": "4",
        "attack_duration": "1000000",
    }
    model["cell_definitions"].append(actor)
    return model


@pytest.mark.parametrize("use_rule", [False, True])
def test_attack_rate_only_import_enables_mechanics(tmp_path, use_rule):
    model = attack_model(tmp_path)
    target, actor = model["cell_definitions"]
    target["ID"], actor["ID"] = "11", "42"
    actor["phenotype"]["cell_interactions"]["attack_rates"][0]["value"] = "0"
    if use_rule:
        model["cell_rules"] = [{"enabled": "true", "folder": str(tmp_path), "filename": "rules.csv"}]
        (tmp_path / "rules.csv").write_text("actor,damage,increases,attack damage rate,8,1,1,0\n")
    (tmp_path / "cells.csv").write_text(
        "x,y,z,type,attack cell type 11,attack damage rate,attack duration,immunogenicity to cell type 42\n"
        "0,0,0,spheroid,,,,0.5\n5,0,0,actor,100,2,0,\n"
        "50,0,0,spheroid\n55,0,0,actor,skip,,skip,\n"
    )
    path = tmp_path / "model.yaml"
    write_model(model, path)
    output = tmp_path / "result"
    execute(path, output)
    initial, final = (Snapshot(output / f"{name}.json") for name in ("initial", "final"))
    assert initial.cell_column("attack_damage_rate")[[1, 3]] == pytest.approx([2, 4])
    for frame in (initial, final):
        assert frame.cell_column("attack_rates")[[1, 3], 0] == pytest.approx([100, 0])
        assert frame.cell_column("attack_duration")[[1, 3]] == pytest.approx([0, 1000000])
        assert frame.cell_column("immunogenicities")[[0, 2], 1] == pytest.approx([0.5, 1])
    # At the first phenotype update the rule uses the type baseline, with zero damage on the actor.
    strength = 4 if use_rule else 2
    assert final.cell_column("attack_damage_rate")[1] == pytest.approx(strength)
    assert final.cell_column("damage")[[0, 2]] == pytest.approx([0.25 * strength, 0])
    assert int(final.cell_column("attack_target")[1]) == MISSING_TARGET


def test_attack_distributions_follow_csv_overrides(tmp_path):
    model = attack_model(tmp_path)
    target, actor = model["cell_definitions"]
    for definition, settings in (
        (actor, [("attack spheroid", 100), ("attack damage rate", 3), ("attack duration", 5000)]),
        (target, [("immunogenicity to actor", 0.5)]),
    ):
        definition["initial_parameter_distributions"] = {
            "distributions": [
                {"behavior": name, "type": "Uniform", "min": value, "max": value, "check_base": False}
                for name, value in settings
            ]
        }
    (tmp_path / "cells.csv").write_text(
        "x,y,z,type,attack spheroid,attack damage rate,attack duration,immunogenicity to actor\n"
        "0,0,0,spheroid,,,,0\n5,0,0,actor,0,9,0,\n"
    )
    path = tmp_path / "model.yaml"
    write_model(model, path)
    output = tmp_path / "result"
    execute(path, output)
    final = Snapshot(output / "final.json")
    for frame in (Snapshot(output / "initial.json"), final):
        assert frame.cell_column("attack_rates")[1, 0] == 100
        assert frame.cell_column("attack_damage_rate")[1] == 3
        assert frame.cell_column("attack_duration")[1] == 5000
        assert frame.cell_column("immunogenicities")[0, 1] == 0.5
    assert final.cell_column("damage")[0] == pytest.approx(0.75)


@pytest.mark.parametrize("ordinary_spring", [False, True])
def test_attack_ends_on_transformation_after_restart(tmp_path, ordinary_spring):
    model = attack_model(tmp_path)
    model["options"]["disable_automated_spring_adhesions"] = "false"
    converted = deepcopy(model["cell_definitions"][0])
    converted.update(name="converted", ID="2")
    model["cell_definitions"].append(converted)
    if ordinary_spring:
        for definition in model["cell_definitions"]:
            mechanics = definition["phenotype"]["mechanics"]
            mechanics.update(maximum_number_of_attachments="2", detachment_rate="0",
                             attachment_rate="100" if definition["name"] == "actor" else "0")
    model["cell_rules"] = [{"enabled": "true", "folder": str(tmp_path), "filename": "rules.csv"}]
    (tmp_path / "rules.csv").write_text(
        "actor,nutrient,increases,transform to converted,100,0.1,1,0\n"
    )
    (tmp_path / "cells.csv").write_text("x,y,z,type\n0,0,0,spheroid\n5,0,0,actor\n")
    filename = tmp_path / "model.yaml"
    write_model(model, filename)

    checkpoint = tmp_path / "attack.pc"
    source = tmp_path / "source"
    resumed = tmp_path / "resumed"
    original = execute(filename, source, "--checkpoint", checkpoint, "--checkpoint-interval", "0.17")
    assert execute(filename, resumed, "--resume", checkpoint) == original
    assert Snapshot(source / "output00000001.json").cell_column("attack_target").tolist() == [MISSING_TARGET, 0]
    assert (source / "output00000001_springs.bin").is_file()
    for path in (source, resumed):
        final = Snapshot(path / "final.json")
        assert final.cell_column("cell_type").tolist() == [0, 2]
        assert final.cell_column("attack_target").tolist() == [MISSING_TARGET, MISSING_TARGET]
        assert final.cell_column("damage")[0] == pytest.approx(0.5)
        assert (path / "final_springs.bin").exists() == ordinary_spring


def test_attack_retains_target_id_after_compaction(tmp_path):
    model = attack_model(tmp_path)
    target = model["cell_definitions"][0]
    transient = deepcopy(target)
    transient.update(name="transient", ID="2")
    apoptosis = named(transient["phenotype"]["death"], "apoptosis")
    apoptosis["death_rate"] = "100"
    apoptosis["phase_durations"] = [{"index": "0", "fixed_duration": "true", "value": "0.25"}]
    model["cell_definitions"].append(transient)
    (tmp_path / "cells.csv").write_text(
        "x,y,z,type\n60,60,0,transient\n0,0,0,actor\n5,0,0,spheroid\n"
    )
    filename = tmp_path / "model.yaml"
    write_model(model, filename)

    output = tmp_path / "compacted"
    execute(filename, output)
    first = Snapshot(output / "output00000001.json")
    assert first.cell_column("attack_target").tolist() == [MISSING_TARGET, 2, MISSING_TARGET]
    final = Snapshot(output / "final.json")
    assert final.cell_column("ID").tolist() == [2, 1]
    assert final.cell_column("attack_target").tolist() == [MISSING_TARGET, 2]
    assert final.cell_column("damage")[0] == pytest.approx(1.0)


def test_batched_attack_damage_matches_ordered_commit(tmp_path):
    model = attack_model(tmp_path)
    model["overall"]["max_time"] = "0.625"
    second_actor = deepcopy(model["cell_definitions"][1])
    second_actor.update(name="second_actor", ID="2")
    second_actor["phenotype"]["cell_interactions"]["attack_damage_rate"] = "11.4"
    bystander = deepcopy(model["cell_definitions"][0])
    bystander.update(name="bystander", ID="3")
    model["cell_definitions"].extend([second_actor, bystander])
    (tmp_path / "cells.csv").write_text(
        "x,y,z,type\n0,0,0,spheroid\n5,0,0,actor\n-5,0,0,second_actor\n"
    )
    config = tmp_path / "attack.yaml"
    write_model(model, config)
    batched = tmp_path / "batched"
    state = execute(config, batched)

    bystander["phenotype"]["cell_interactions"] = {
        "live_phagocytosis_rates": [{"name": "spheroid", "value": "1"}]
    }
    write_model(model, config)
    ordered = tmp_path / "ordered"
    assert execute(config, ordered) == state
    batch = Snapshot(batched / "final.json")
    serial = Snapshot(ordered / "final.json")
    assert batch.cell_column("attack_target").tolist() == [MISSING_TARGET, 0, 0]
    for column in ("damage", "total_attack_time", "attack_total_damage_delivered"):
        assert batch.cell_column(column).tolist() == serial.cell_column(column).tolist()


def test_mechanics_uses_actual_interval_after_restart(tmp_path):
    model = read_model(ROOT / "tests/fixtures/growing/model.yaml")
    model["overall"].update(max_time="0.25", dt_mechanics="0.2")
    model["save"]["full_data"]["interval"] = "0.125"
    model["initial_conditions"]["cell_positions"]["folder"] = str(tmp_path)
    start_x = 113.0
    (tmp_path / "cells.csv").write_text(f"x,y,z,type\n{start_x},0,0,spheroid\n")
    filename = tmp_path / "model.yaml"
    write_model(model, filename)

    checkpoint = tmp_path / "motion.pc"
    source = tmp_path / "source"
    resumed = tmp_path / "resumed"
    original = execute(filename, source, "--checkpoint", checkpoint, "--checkpoint-interval", "0.25")
    assert execute(filename, resumed, "--resume", checkpoint) == original
    first = Snapshot(source / "output00000001.json")
    final = Snapshot(resumed / "final.json")
    first_position = float(first.cell_column("position")[0, 0])

    def wall_velocity(position, snapshot):
        radius = float(snapshot.cell_column("radius")[0])
        return -100 * max(0, 1 - (120 - position) / radius) ** 2

    first_velocity = wall_velocity(start_x, first)
    current_velocity = wall_velocity(first_position, final)
    step = 0.25
    correction = 0.5 * step**2 / 0.2
    assert first_position == pytest.approx(start_x + 0.3 * first_velocity, abs=2e-5)
    assert float(final.cell_column("position")[0, 0]) == pytest.approx(
        first_position + (step + correction) * current_velocity - correction * first_velocity, abs=2e-5
    )


def test_restart_without_snapshots(tmp_path, pytestconfig):
    model = model_for(tmp_path, "division")
    state = tmp_path / "latest.pc"
    common = ["--capacity", "131072", "--snapshots", "off"]
    expected = execute(
        model, tmp_path / "source", *common, "--checkpoint", state, "--checkpoint-interval", "0.10"
    )
    actual = execute(
        model,
        tmp_path / "restored",
        *common,
        "--resume",
        state,
        memcheck=pytestconfig.getoption("--memcheck"),
    )
    assert actual == expected
    # The 25th addition of 0.01 puts the FP64 clock just beyond 0.25.
    assert "diffusion_steps 25 mechanics_steps 3 phenotype_steps 3" in actual


def test_restart_after_compaction(tmp_path):
    model, block = regrowth_model(tmp_path)
    state = tmp_path / "compacted.pc"
    common = ["--capacity", str(7 * block), "--host-columns", "on"]
    expected = execute(
        model, tmp_path / "source", *common, "--checkpoint", state, "--checkpoint-interval", "0.57"
    )
    actual = execute(model, tmp_path / "restored", *common, "--resume", state)
    assert actual == expected
    assert f"CUDA state live {4 * block} dead 0 outside 0 " in actual
    for name in ("output00000003", "output00000004", "final"):
        files = list((tmp_path / "source").glob(f"{name}*"))
        assert files
        for path in files:
            assert path.read_bytes() == (tmp_path / "restored" / path.name).read_bytes(), path.name


def test_reject_incompatible_checkpoint(tmp_path):
    model = model_for(tmp_path, "generated")
    state = tmp_path / "state.pc"
    execute(model, tmp_path / "source", "--checkpoint", state, "--checkpoint-interval", "0.15")
    target = tmp_path / "bad"
    corrupt = tmp_path / "corrupt.pc"
    corrupt.write_bytes(state.read_bytes()[:-1])
    assert "integrity" in execute(model, target, "--resume", corrupt, success=False)
    assert "slot capacity" in execute(model, target, "--resume", state, "--capacity", "4096", success=False)
    model.write_text(model.read_text() + "\n# changed input\n")
    assert "model inputs" in execute(model, target, "--resume", state, success=False)
    assert not list(target.glob("*.json"))


def test_checkpoint_preserves_interval_remainder(tmp_path):
    model = model_for(tmp_path, "generated")
    state = tmp_path / "start.pc"
    execute(model, tmp_path / "source", "--checkpoint", state, "--checkpoint-interval", "0.064")
    # The fourth boundary (0.256) rounds to 0.26, after the 0.25 stop time.
    # The previous checkpoint was at t=0.19. Restarting from it must remember
    # the unspent fraction. A fresh interval would write another file at 0.25.
    destination = tmp_path / "next.pc"
    execute(
        model,
        tmp_path / "resumed",
        "--resume",
        state,
        "--checkpoint",
        destination,
        "--checkpoint-interval",
        "0.064",
    )
    assert not destination.exists()


def test_scheduled_insertion(tmp_path):
    model = model_for(tmp_path, "empty")
    early = tmp_path / "early.csv"
    late = tmp_path / "late.csv"
    early.write_text("x,y,z,type\n2,2,2,t_cell\n")
    late.write_text("x,y,z,type\n3,2,2,tumor\n4,2,2,tumor\n")
    settings = read_model(model)
    settings["cell_insertions"] = [
        {"time": "0.18", "positions": str(late)},
        {"time": "0", "positions": str(early)},
        {"time": "0.051", "positions": str(early)},
        {"time": "0.06", "positions": str(late)},
    ]
    write_model(settings, model)
    original = tmp_path / "original"
    before = tmp_path / "before.pc"
    after = tmp_path / "after.pc"
    fingerprint = execute(model, original, "--checkpoint", before, "--checkpoint-interval", "0.17")
    assert "live 6 dead 0 outside 0 " in fingerprint
    assert read_column(original, "ID", snapshot="initial") == ()
    assert read_column(original, "ID", snapshot="output00000001") == (0,)
    assert read_column(original, "ID", snapshot="output00000002") == (0, 1, 2, 3)
    assert read_column(original, "ID") == tuple(range(6))
    assert execute(model, tmp_path / "other", "--checkpoint", after, "--checkpoint-interval", "0.21") == fingerprint
    for checkpoint in (before, after):
        resumed = tmp_path / checkpoint.stem
        assert execute(model, resumed, "--resume", checkpoint) == fingerprint
        for expected in original.glob("final*"):
            assert expected.read_bytes() == (resumed / expected.name).read_bytes()
    failed = tmp_path / "too-small"
    error = execute(model, failed, "--capacity", "5", success=False)
    assert "Scheduled cell batch exceeds available slots or stable IDs" in error
    assert not (failed / "final.json").exists()
    late.write_text(late.read_text() + "5,2,2,tumor\n")
    assert "model inputs" in execute(model, tmp_path / "changed", "--resume", before, success=False)


def test_scheduled_insertion_crosses_page(tmp_path, pytestconfig):
    model = model_for(tmp_path, "empty")
    data = read_model(model)
    data["overall"].update(max_time="0.04", dt_mechanics="0.1")
    data["domain"].update(z_min="-40", z_max="40", dx="5", dy="5", dz="5")
    seed = tmp_path / "seed.csv"
    seed.write_text("x,y,z,type\n30,30,0,tumor\n")
    data["initial_conditions"]["cell_positions"].update(enabled="true", folder=str(tmp_path), filename=seed.name)
    tumor = named(data["cell_definitions"], "tumor")["phenotype"]
    tumor["cycle"]["phase_transition_rates"][0].update(value="20", fixed_duration="true")
    dose = tmp_path / "large-dose.csv"
    rows = 131_080
    dose.write_text("x,y,z,type\n" + "2,2,2,t_cell\n" * rows)
    data["cell_insertions"] = [{"time": "0.02", "positions": str(dose)}]
    write_model(data, model)
    observed = execute(model, tmp_path / "cross-page", "--capacity", "196608", "--snapshots", "off",
        memcheck=pytestconfig.getoption("--memcheck"))
    assert f"live {rows + 2} dead 0 outside 0 " in observed


def test_scheduled_insertion_at_horizon(tmp_path):
    model = model_for(tmp_path, "empty")
    data = read_model(model)
    data["options"]["disable_automated_spring_adhesions"] = "false"
    tumor = named(data["cell_definitions"], "tumor")["phenotype"]
    tumor["mechanics"]["attachment_rate"] = "0.1"
    dose = tmp_path / "late.csv"
    dose.write_text("x,y,z,type\n20,20,2,tumor\n22,20,2,tumor\n")
    data["cell_insertions"] = [{"time": "0.25", "positions": str(dose)}]
    write_model(data, model)
    result = execute(model, tmp_path / "last-dose")
    assert "live 2 dead 0 outside 0 " in result
    assert "diffusion_steps 26 " in result
    assert read_column(tmp_path / "last-dose", "ID") == (0, 1)
