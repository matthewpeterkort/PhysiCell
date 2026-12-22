"""Isolate the published model's oxygen and CAR T-cell callbacks on CUDA."""

import math
from itertools import product

import numpy as np
import pytest
from physicell import Snapshot
from resident_cases import configure, contact_sets, named, read_column, read_model, write_model
from test_checkpoint import execute
from test_multi_gpu import compare


def treatment_model(directory, rows, *, time="0.11", oxygen="10", attachment_rate="100", kill_rate="100"):
    model, _ = configure(directory, "glioblastoma")
    config = read_model(model)
    config["overall"].update(max_time=time, dt_diffusion="0.01", dt_mechanics="0.1", dt_phenotype="0.1")
    config["save"]["full_data"]["interval"] = "0.05"
    for axis in "xyz":
        config["domain"].update({f"{axis}_min": "0", f"{axis}_max": "60", f"d{axis}": "10"})
    config["options"]["disable_automated_spring_adhesions"] = "true"
    config["user_parameters"]["number_of_cells"]["value"] = "0"
    config["initial_conditions"]["cell_positions"].update(
        enabled="true", folder=str(directory), filename="treatment.csv"
    )
    (directory / "treatment.csv").write_text("x,y,z,type,custom:sample,custom:antigen\n" + rows)
    for definition in config["cell_definitions"]:
        definition["custom_data"]["antigen"] = {"conserved": "false", "units": "dimensionless", "value": "1"}
        mechanics = definition["phenotype"]["mechanics"]
        mechanics.update(cell_cell_adhesion_strength="0", cell_cell_repulsion_strength="0")
    immune = named(config["cell_definitions"], "t_cell")["phenotype"]["motility"]
    immune.update(speed="1", persistence_time="0", migration_bias="0")
    immune["options"]["enabled"] = "true"
    immune["options"]["chemotaxis"].update(enabled="true", substrate="tumor_molecule")
    immune["options"]["advanced_chemotaxis"]["enabled"] = "false"
    for substrate in config["microenvironment_setup"]["substrates"]:
        substrate["physical_parameter_set"].update(diffusion_coefficient="0", decay_rate="0")
    named(config["microenvironment_setup"]["substrates"], "drug_1")["initial_condition"] = oxygen
    config["extensions"] = {
        "glioblastoma": {
            "break_distance": "25",
            "tumor": {
                "type": "tumor", "oxygen": "drug_1", "stimulant": "tumor_molecule", "oncoprotein": "sample",
                "proliferation_threshold": "1", "proliferation_saturation": "10",
                "necrosis_threshold": "1", "necrosis_max": "0.5", "necrosis_rate": "100",
                "deterministic_necrosis": "true",
            },
            "car_t_cells": [{
                "type": "t_cell", "antigen": "antigen", "antigen_threshold": "0.25", "antigen_saturation": "1",
                "min_attachment_distance": "8", "max_attachment_distance": "12",
                "attachment_rate": attachment_rate, "kill_rate": kill_rate, "attachment_lifetime": "1000000000",
            }],
        }
    }
    write_model(config, model)
    return model


def graph(output):
    return contact_sets(output / "final_spring_attached_cells_graph.txt")


def x_position(output):
    # The first component of the legacy snapshot's position column.
    return read_column(output, "position")


@pytest.mark.gpu
@pytest.mark.parametrize("oxygen,expected", [("0.1", (1, 1)), ("1", (0, 0)), ("10", (0, 0, 0))])
def test_oxygen_and_oncoprotein(tmp_path, oxygen, expected):
    model = treatment_model(tmp_path, "10,10,10,tumor,0,1\n20,20,20,tumor,1,1\n", time="0.01", oxygen=oxygen)
    config = read_model(model)
    tumor = named(config["cell_definitions"], "tumor")
    tumor["phenotype"]["cycle"]["phase_transition_rates"][0]["value"] = "100"
    write_model(config, model)
    output = tmp_path / "out"
    execute(model, output, "--snapshot-format", "legacy")
    assert read_column(output, "dead") == expected


@pytest.mark.gpu
@pytest.mark.parametrize("reach,gap,contact", [(0.5, 1.4, False), (1.5, 2.2, True)])
def test_ordered_force_ranges(tmp_path, reach, gap, contact):
    # Across a bin boundary, repulsion can extend beyond the adhesion
    # cutoff, or adhesion can act before the cell bodies touch.
    rows = f"29,15,15,tumor,1,1\n{29 + gap},15,15,tumor,1,1\n45,15,15,tumor,1,1\n"
    model = treatment_model(tmp_path, rows, time="0")
    config = read_model(model)
    mechanics = named(config["cell_definitions"], "tumor")["phenotype"]["mechanics"]
    mechanics.update(
        cell_cell_repulsion_strength="1",
        cell_cell_adhesion_strength="1",
        relative_maximum_adhesion_distance=str(reach),
    )
    write_model(config, model)
    output = tmp_path / "out"
    execute(model, output)
    frame = Snapshot(output / "final.json")
    offsets, targets = frame.graph()
    assert offsets.tolist() == ([0, 1, 2, 2] if contact else [0, 0, 0, 0])
    assert targets.tolist() == ([1, 0] if contact else [])
    x = frame.cell_column("position")[:, 0]
    assert (x[0] > 29 and x[1] < 29 + gap) if contact else (x[0] < 29 and x[1] > 29 + gap)
    assert x[2] == pytest.approx(45)


@pytest.mark.gpu
def test_failed_first_candidate(tmp_path):
    # The first candidate is exactly at max distance, so its draw always fails.
    # The second would attach with certainty if the search continued.
    model = treatment_model(tmp_path, "7,15,15,tumor,1,1\n18,15,15,tumor,1,1\n19,15,15,t_cell,,\n", time="0.01")
    output = tmp_path / "out"
    execute(model, output, "--snapshot-format", "legacy")
    assert not any(graph(output).values())
    assert math.isclose(x_position(output)[2], 19, abs_tol=1e-5)
    assert read_column(output, "is_motile")[2] == 0


@pytest.mark.gpu
def test_occupancy_limits_motion_but_not_docking(tmp_path):
    # The first actor shares its voxel with seven tumors, the next two with
    # eight. Only the last actor has an antigen-positive neighbor.
    rows = ""
    for x, y, count, eligible in [(15, 15, 7, False), (45, 15, 8, False), (15, 45, 8, True)]:
        rows += f"{x},{y},15,t_cell,,\n"
        rows += "".join(f"{x - i - 1},{y},15,tumor,1,{int(eligible and i == 0)}\n" for i in range(count))
    model = treatment_model(tmp_path, rows, time="0")
    config = read_model(model)
    config["extensions"]["glioblastoma"]["car_t_cells"][0]["max_motile_occupancy"] = "8"
    write_model(config, model)
    output = tmp_path / "out"
    execute(model, output)
    frame = Snapshot(output / "final.json")
    actors = [0, 8, 17]
    assert frame.cell_column("is_motile")[actors].tolist() == [1, 0, 0]
    speeds = np.linalg.norm(frame.cell_column("motility_vector")[actors], axis=1)
    assert speeds == pytest.approx([1, 0, 0], abs=1e-6)
    offsets, targets = frame.graph("springs")
    assert targets[offsets[17]:offsets[18]].tolist() == [18]


@pytest.mark.gpu
@pytest.mark.parametrize("distribution,expected_z2", [(None, 1 / 3), ("uniform_polar_angle", 1 / 2)])
def test_unbiased_direction_distribution(tmp_path, distribution, expected_z2):
    centers = range(15, 480, 30)
    rows = "".join(f"{x},{y},{z},t_cell,,\n" for x, y, z in product(centers, repeat=3))
    model = treatment_model(tmp_path, rows, time="0")
    config = read_model(model)
    for axis in "xyz":
        config["domain"].update({f"{axis}_max": "480", f"d{axis}": "30"})
    if distribution:
        config["extensions"]["glioblastoma"]["car_t_cells"][0]["direction_distribution"] = distribution
    write_model(config, model)
    output = tmp_path / "out"
    execute(model, output)
    directions = Snapshot(output / "final.json").cell_column("motility_vector")
    # E[cos²(phi)] distinguishes uniform polar angles from uniform area.
    assert np.mean(directions[:, 2] ** 2) == pytest.approx(expected_z2, abs=0.025)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "policy,phenotype_dt", [(None, "0.2"), ("phenotype_refresh", "0.2"), ("phenotype_refresh", "0.1")]
)
def test_exchange_after_kill(tmp_path, policy, phenotype_dt):
    model = treatment_model(tmp_path, "11,15,15,tumor,1,1\n14,15,15,t_cell,,\n", time="0.245")
    config = read_model(model)
    config["overall"]["dt_phenotype"] = phenotype_dt
    if policy:
        config["extensions"]["glioblastoma"]["tumor"]["exchange_after_kill"] = policy
    tumor = named(config["cell_definitions"], "tumor")["phenotype"]
    named(tumor["secretion"], "drug_1")["uptake_rate"] = "1"
    write_model(config, model)
    output, checkpoint = tmp_path / "out", tmp_path / "state.pc"
    state = execute(model, output, "--checkpoint", checkpoint, "--checkpoint-interval", "0.15")
    before = Snapshot(output / "output00000002.json")
    after = Snapshot(output / "output00000003.json")
    final = Snapshot(output / "final.json")
    assert before.cell_column("dead")[0] == 0 and after.cell_column("dead")[0] == 1
    assert after.cell_column("secretion_rates")[0, 3] == 0
    # Exchange precedes mechanics. Of five steps from 0.10 to 0.15, one
    # precedes the kill, four can still use the old coefficients.
    weight = 0.01 * float(before.cell_column("total_volume")[0]) / 1000
    deferred = policy == "phenotype_refresh" and phenotype_dt == "0.2"
    after_weight = weight if deferred else weight * 0.1
    expected = float(before.substrate("drug_1").min()) / (1 + weight) / (1 + after_weight) ** 4
    assert after.substrate("drug_1").min() == pytest.approx(expected, rel=2e-6)
    # At a secretion target of one, each active step divides the remaining
    # gap to the target by (1 + rate * weight).
    gap = 1 - float(before.substrate("tumor_molecule").max())
    gap /= (1 + 10 * weight) ** (5 if deferred else 1)
    assert after.substrate("tumor_molecule").max() == pytest.approx(1 - gap, rel=2e-6)
    if deferred:
        refresh = Snapshot(output / "output00000004.json")
        dead_weight = 0.01 * float(final.cell_column("total_volume")[0]) / 1000 * 0.1
        expected = float(refresh.substrate("drug_1").min()) / (1 + weight) / (1 + dead_weight) ** 4
        assert final.substrate("drug_1").min() == pytest.approx(expected, rel=2e-6)
        resumed = tmp_path / "resumed"
        assert execute(model, resumed, "--resume", checkpoint) == state
        np.testing.assert_array_equal(final.fields(), Snapshot(resumed / "final.json").fields())
    assert final.cell_column("secretion_rates")[0, 3] == 10


@pytest.mark.gpu
def test_antigen_and_competing_car_t_cells(tmp_path):
    model = treatment_model(tmp_path, "9,15,15,tumor,1,0\n11,15,15,tumor,1,1\n"
                                       "14,15,15,t_cell,,\n15,15,15,t_cell,,\n")
    output = tmp_path / "out"
    execute(model, output, "--snapshot-format", "legacy")
    assert read_column(output, "dead") == (0, 1, 0, 0)
    assert not any(graph(output).values())


@pytest.mark.gpu
def test_overextended_spring_breaks_before_killing(tmp_path):
    model = treatment_model(tmp_path, "11,15,15,tumor,1,1\n14,15,15,t_cell,,\n")
    config = read_model(model)
    config["extensions"]["glioblastoma"]["break_distance"] = "2"
    write_model(config, model)
    output = tmp_path / "out"
    execute(model, output, "--snapshot-format", "legacy")
    assert read_column(output, "dead") == (0, 0)
    assert graph(output) == {0: {1}, 1: {0}}


@pytest.mark.gpu
def test_docking_before_and_after_a_kill(tmp_path, pytestconfig):
    # All three actors attach to tumor 0. Both longer springs break before
    # the second step. Actor 2 redocks before 3 kills, then 4 finds tumor 1.
    model = treatment_model(
        tmp_path,
        "10,15,15,tumor,1,1\n18,15,15,tumor,1,1\n"
        "14,15,15,t_cell,,\n11,15,15,t_cell,,\n15,15,15,t_cell,,\n",
    )
    config = read_model(model)
    config["extensions"]["glioblastoma"]["break_distance"] = "2"
    write_model(config, model)
    output = tmp_path / "out"
    execute(model, output, "--snapshot-format", "legacy", memcheck=pytestconfig.getoption("--memcheck"))
    assert read_column(output, "dead") == (1, 0, 0, 0, 0)
    assert graph(output) == {0: {2}, 1: {4}, 2: {0}, 3: set(), 4: {1}}


@pytest.mark.gpu
def test_simultaneous_spring_capacity_errors(tmp_path):
    rows = "".join(
        f"{x},15,15,tumor,1,1\n{x + 1},15,15,t_cell,,\n{x + 2},15,15,t_cell,,\n"
        for x in (10, 40)
    )
    model = treatment_model(tmp_path, rows, time="0.01")
    config = read_model(model)
    config["options"]["gpu_spring_degree"] = "1"
    write_model(config, model)
    error = execute(model, tmp_path / "out", "--snapshots", "off", success=False)
    assert "spring degree capacity exhausted" in error


@pytest.mark.gpu
def test_attachment_survives_restart(tmp_path):
    model = treatment_model(tmp_path, "11,15,15,tumor,1,1\n14,15,15,t_cell,,\n",
                             time="0.19", kill_rate="0")
    checkpoint = tmp_path / "state.pc"
    first, resumed = (tmp_path / x for x in ("first", "resumed"))
    common = ("--snapshot-format", "legacy")
    state = execute(model, first, *common, "--checkpoint", checkpoint, "--checkpoint-interval", "0.1")
    assert execute(model, resumed, *common, "--resume", checkpoint) == state
    assert graph(first) == graph(resumed) == {0: {1}, 1: {0}}


@pytest.mark.gpu(peers=True)
def test_peer_treatment(tmp_path, pytestconfig):
    # With 512 rows on two GPUs the second actor and the tumor are peers.
    # Both actors must be linked in slot order, regardless of proposal order.
    background = "".join(f"{32 + i % 24},{32 + i // 24},49,macrophage,,\n" for i in range(509))
    model = treatment_model(
        tmp_path,
        "11,15,15,tumor,1,1\n14,15,15,t_cell,,\n" + background + "15,15,15,t_cell,,\n",
    )
    result = compare(model, pytestconfig.getoption("--gpus"), capacity=512)
    attached = contact_sets(result / "output00000001_spring_attached_cells_graph.txt")
    assert attached[0] == {1, 511}
    assert sum(read_column(result, "dead")) == 1
    assert not any(graph(result).values())


@pytest.mark.gpu
@pytest.mark.parametrize("oxygen,dead", [("10", False), ("0.1", True)])
def test_compiled_extension_writes_late_secretion_and_independent_necrosis(tmp_path, oxygen, dead):
    model = treatment_model(tmp_path, "10,10,10,tumor,1,1\n", time="0.11", oxygen=oxygen)
    settings = read_model(model)
    fields = settings["microenvironment_setup"]["substrates"]
    stimulant = named(fields, "tumor_molecule")
    fields.remove(stimulant)
    for i in range(8 - len(fields)):
        fields.append(dict(name=f"inert{i}", units="mM", initial_condition=0,
                           physical_parameter_set=dict(diffusion_coefficient=0, decay_rate=0)))
    fields.append(stimulant)
    settings["extensions"]["glioblastoma"]["tumor"]["stimulant_secretion"] = "3.25"
    write_model(settings, model)
    output = tmp_path / "out"
    execute(model, output, "--snapshot-format", "compact")
    result = Snapshot(output / "final.json")
    assert result.substrates[8].name == "tumor_molecule"
    assert bool(result.cell_column("dead")[0]) == dead
    if not dead:
        assert result.cell_column("secretion_rates")[0, 8] == 3.25
        assert result.cell_column("death_rates")[0, 1] == 0
