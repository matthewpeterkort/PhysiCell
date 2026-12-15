"""Compare complete observations of a single simulation on one and several GPUs."""

import filecmp
import json
import os
import re
import struct
import subprocess

import pytest
from resident_cases import (
    ROOT,
    configure,
    contact_sets,
    load_mat,
    named,
    read_column,
    read_manifest,
    read_model,
    write_model,
)
from storage_cases import check_regrowth


def launch(
    model, devices, destination, layout="legacy", *, capacity=None, host_slots=0, host_columns=False,
    checkpoint=None, resume=None, snapshots=None,
):
    env = dict(os.environ, PHYSICELL_REPORT_PHASE_TIMES="1", PHYSICELL_REPORT_STATE="1")
    command = [
        str(ROOT / "project_gpu"),
        str(model),
        "--gpus",
        str(devices),
        "--run-dir",
        str(destination),
        "--snapshot-format",
        layout,
    ]
    if checkpoint is not None:
        command.extend(("--checkpoint", checkpoint, "--checkpoint-interval", "0.15"))
    if resume is not None:
        command.extend(("--resume", resume))
    if capacity is not None:
        command.extend(("--capacity", str(capacity)))
    if host_slots:
        command.extend(("--host-volume-slots", str(host_slots)))
    if host_columns:
        command.extend(("--host-columns", "on"))
    if snapshots is not None:
        command.extend(("--snapshots", snapshots))
    return subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)


def compare(model, devices, layout="legacy", *, capacity=None, distributed=False, host_slots=0):
    one, many = (model.with_suffix(f".{layout}.{n}") for n in (1, devices))
    for count, destination in ((1, one), (devices, many)):
        result = launch(
            model,
            count,
            destination,
            layout,
            capacity=capacity,
            host_slots=host_slots if count > 1 else 0,
            host_columns=count > 1 and layout == "compact",
        )
        if result.returncode:
            raise AssertionError(result.stdout + result.stderr)
    records = re.findall(r"CUDA device (\d+) blocks (\d+) mapped bytes (\d+)", result.stderr)
    assert len(records) == devices and len({r[0] for r in records}) == devices, result.stderr
    assert all(int(blocks) > 0 for _, blocks, _ in records), records
    if layout == "compact":
        assert re.search(r"CUDA cell columns host_bytes [1-9]\d*", result.stderr), result.stderr
    if distributed:
        assert all(int(size) > 0 for _, _, size in records), records
    names = {p.name for p in one.iterdir()}
    assert names == {p.name for p in many.iterdir()}
    assert {"initial.json", "final.json", "run.json"} <= names
    for name in sorted(names - {"run.json"}):
        assert filecmp.cmp(one / name, many / name, shallow=False), (model, name)
    summaries = [json.loads((directory / "run.json").read_text()) for directory in (one, many)]
    for summary in summaries:
        summary.pop("simulation_wall_seconds")
    assert summaries[0] == summaries[1]
    print(
        f"{model.stem} {layout}: {len(names) - 1} identical files, {devices} GPUs, "
        f"{summaries[0]['cell_count']} cells",
        flush=True,
    )
    return many


def boundary_case(directory, case):
    model, _ = configure(directory, case)
    config = read_model(model)
    # Put the two competing actors on opposite sides of the dense row split.
    # The target straddles the middle of the diffusion and mechanics grids.
    for axis in "xyz":
        config["domain"][axis + "_max"] = "120"
        config["domain"][axis + "_min"] = "0"
        config["domain"]["d" + axis] = "2"
    if case == "springs":
        for definition in config["cell_definitions"]:
            definition["phenotype"]["mechanics"]["detachment_rate"] = "0"
    positions = config["initial_conditions"]["cell_positions"]
    positions.update(folder=str(directory), filename=case + ".csv")
    rows = ["x,y,z,type"]
    for i in range(512):
        x, y, z = i % 8, i // 8 % 8, i // 64
        rows.append(f"{7 * x + 2},{7 * y + 2},{14 * z + 11},macrophage")
    rows[1] = "90,90,59.9,tumor"
    rows[257] = "90,90,60.1,t_cell"
    rows[512] = "90,90,60.3,tumor"
    if case == "crossing":
        # Repulsion drives one pair upward and another downward through z=60.
        config["overall"]["max_time"] = "0.11"
        rows[1], rows[256] = "90,70,59.99,tumor", "90,70,59.5,tumor"
        rows[257], rows[512] = "90,108,60.01,tumor", "90,108,60.5,tumor"
    (directory / positions["filename"]).write_text("\n".join(rows) + "\n")
    write_model(config, model)
    return model


def check_diffusion(directory, devices, *, fixed_faces=False):
    model, _ = configure(directory, "transport-order")
    config = read_model(model)
    # Keep the field over the distributed threshold. With two A100s
    # plane three crosses the 10 MiB stripe boundary halfway along Z.
    nx = 64 * ((devices + 1) // 2)
    for axis, width in zip("xyz", (2 * nx, 128, 256)):
        config["domain"][axis + "_max"] = str(width)
        config["domain"]["d" + axis] = "2"
    config["overall"]["max_time"] = "0.01"
    solute = config["microenvironment_setup"]["substrates"][2]
    solute["physical_parameter_set"].update(diffusion_coefficient="100", decay_rate="0")
    if fixed_faces:
        solute["Dirichlet_options"] = [
            {"ID": "zmin", "enabled": "true", "value": "0.25"},
            {"ID": "zmax", "enabled": "true", "value": "0.5"},
        ]
    tumor = named(config["cell_definitions"], "tumor")["phenotype"]
    named(tumor["secretion"], solute["name"]).update(secretion_rate="100", secretion_target="2")
    (directory / "transport-order.csv").write_text("x,y,z,type\n65,65,127,tumor\n")
    write_model(config, model)
    output = compare(model, devices, distributed=True)
    with (output / "final_microenvironment0.mat").open("rb") as field:
        mode, width, count, imaginary, length = struct.unpack("<5i", field.read(20))
        itemsize, scalar = (4, "f") if mode == 10 else (8, "d") if mode == 0 else (0, "?")
        assert itemsize and imaginary == 0 and (width, count) == (9, nx * 64 * 128)

        def value(z):
            voxel = (z * 64 + 32) * nx + 32
            field.seek(20 + length + itemsize * (voxel * width + 6))
            return struct.unpack("<" + scalar, field.read(itemsize))[0]

        assert value(63) > value(64) > value(65) > 0
        if fixed_faces:
            assert (value(0), value(127)) == (0.25, 0.5)


@pytest.mark.gpu(peers=True)
def test_peer_fixed_field(tmp_path, pytestconfig):
    check_diffusion(tmp_path, pytestconfig.getoption("--gpus"), fixed_faces=True)


@pytest.mark.gpu(peers=True)
def test_peer_scheduled_insertion(tmp_path, pytestconfig):
    devices = pytestconfig.getoption("--gpus")
    # The initial empty prefix grows past the first GPU's share. Transport
    # immediately reads and indexes the new rows on the peer devices.
    capacity = 131_072 * devices
    rows = 131_080
    cfg = read_model(ROOT / "tests/fixtures/growing/model.yaml")
    cell_type = cfg["cell_definitions"][0]["name"]
    dose = tmp_path / "dose.csv"
    with dose.open("w") as stream:
        stream.write("x,y,z,type\n")
        for i in range(rows):
            stream.write(f"{5 + 10 * (i % 52)},{5 + 10 * (i // 52 % 52)},{5 + 10 * (i // 2704)},{cell_type}\n")
    for axis in "xyz":
        cfg["domain"][f"{axis}_min"] = "0"
        cfg["domain"][f"{axis}_max"] = "600"
    cfg["initial_conditions"]["cell_positions"]["enabled"] = "false"
    cfg["user_parameters"]["number_of_cells"]["value"] = "0"
    cfg["overall"].update(max_time="0.04", dt_diffusion="0.01")
    cfg["cell_insertions"] = [{"time": "0.02", "positions": str(dose)}]
    model = tmp_path / "distributed-dose.yaml"
    write_model(cfg, model)
    states = []
    for n in (1, devices):
        result = launch(model, n, tmp_path / f"dose-{n}", capacity=capacity, snapshots="off")
        assert result.returncode == 0, result.stdout + result.stderr
        assert f"CUDA cell pages count {rows} " in result.stderr
        states.append(next(line for line in result.stderr.splitlines() if line.startswith("CUDA state ")))
    assert states[0] == states[1] and f"live {rows} dead 0 outside 0 " in states[1], states
    work = re.findall(r"CUDA device (\d+) blocks (\d+) mapped bytes (\d+)", result.stderr)
    assert len(work) == devices and sum(int(blocks) > 0 for _, blocks, _ in work) >= 2, work

    # Exercise insertion into live linked bins and compare all saved frames.
    model = boundary_case(tmp_path, "springs")
    cfg = read_model(model)
    cfg["overall"].update(max_time="0.21", dt_mechanics="0.1")
    cfg["save"]["full_data"].update(interval="0.05", enable="true")
    linked = tmp_path / "linked-dose.csv"
    linked.write_text("x,y,z,type\n90,90,61,t_cell\n96,90,61,tumor\n")
    cfg["cell_insertions"] = [{"time": "0.16", "positions": str(linked)}]
    write_model(cfg, model)
    expected = compare(model, devices, capacity=768)
    state = tmp_path / "dose.pc"
    original = launch(model, devices, tmp_path / "source-dose", capacity=768, checkpoint=state)
    assert original.returncode == 0, original.stderr
    resumed_path = tmp_path / "resumed-dose"
    resumed = launch(model, devices, resumed_path, capacity=768, resume=state)
    assert resumed.returncode == 0, resumed.stderr
    for frame in expected.glob("final*"):
        assert filecmp.cmp(frame, resumed_path / frame.name, shallow=False), frame.name


@pytest.mark.gpu(peers=True)
@pytest.mark.parametrize("case", ["springs", "attack"])
def test_peer_restart(tmp_path, pytestconfig, case):
    devices = pytestconfig.getoption("--gpus")
    model = boundary_case(tmp_path, case)
    cfg = read_model(model)
    cfg["overall"].update(max_time="0.25", dt_mechanics="0.1")
    cfg["save"]["full_data"].update(enable="true", interval="0.05")
    write_model(cfg, model)
    state = tmp_path / "state.pc"
    source, restored = tmp_path / "original", tmp_path / "restored"
    initial = launch(model, devices, source, "compact", capacity=768, checkpoint=state)
    assert initial.returncode == 0, initial.stderr
    resumed = launch(model, devices, restored, "compact", capacity=768, resume=state)
    assert resumed.returncode == 0, resumed.stderr
    if case == "attack":
        assert 256 in read_column(source, "attack_target")
    for label in ("output00000004", "final"):
        frames = list(source.glob(f"{label}*"))
        assert frames
        for frame in frames:
            assert filecmp.cmp(frame, restored / frame.name, shallow=False), frame.name


@pytest.mark.gpu(peers=True)
def test_peer_equivalence(tmp_path, pytestconfig):
    devices = pytestconfig.getoption("--gpus")
    directory = tmp_path
    check_diffusion(directory, devices)
    check_regrowth(directory, devices)
    for case in ("ingest", "springs", "division", "removal", "crossing"):
        model = boundary_case(directory, case)
        # Slot 256 is the first host-backed row. Ingestion, compaction
        # and division must update the corresponding volume components.
        output = compare(model, devices, capacity=768, host_slots=512)
        ids = read_column(output, "ID")
        assert len(ids) == len(set(ids))
        if case == "ingest":
            assert len(ids) == 511 and 256 not in ids
            by_id = dict(zip(ids, read_column(output, "sample")))
            assert by_id[0] == 3 and by_id[511] == 1
        if case == "springs":
            links = contact_sets(output / "final_spring_attached_cells_graph.txt")
            assert any(a < 256 <= b for a in links for b in links[a])
        if case == "division":
            assert len(ids) == 514 and max(ids) == 513
            exhausted = launch(model, devices, directory / "full", capacity=512)
            assert exhausted.returncode and "capacity exhausted" in exhausted.stderr
        if case == "removal":
            assert len(ids) == 510 and 0 not in ids and 511 not in ids
        if case == "crossing":
            cells = read_manifest(output, "final")["cells"]
            z = named(cells["columns"], "position")["index"] + 2
            width, _, values = load_mat(output / cells["file"])
            positions = dict(zip(ids, values[z::width]))
            assert positions[0] > 60 > positions[256], (positions[0], positions[256])
    model = directory / "spatial.yaml"
    config = read_model(ROOT / "tests/fixtures/fixed-90m.yaml")
    for axis, length in zip("xyz", (990, 420, 450)):
        config["domain"][axis + "_max"] = str(length)
    # Each GPU needs at least one 2 MiB page even with the 40-byte FP32 core.
    config["user_parameters"]["number_of_cells"]["value"] = str(24_001 * devices)
    config["save"]["full_data"].update(enable="true", interval="0.10")
    config["overall"]["max_time"] = "0.21"
    write_model(config, model)
    compare(model, devices, "compact", distributed=True)
    oversized = launch(model, devices, directory / "oversized", capacity=2**31)
    assert oversized.returncode and "MAT v4 snapshots require" in oversized.stderr, oversized
    invalid = launch(
        model,
        devices,
        directory / "invalid-host",
        capacity=100_000 * devices,
        host_slots=100_000 * devices + 1,
    )
    assert invalid.returncode and "Host volume slots" in invalid.stderr, invalid
    config["save"]["full_data"]["enable"] = "false"
    config["user_parameters"]["number_of_cells"]["value"] = str(100_001 * devices)
    for axis in "xyz":
        config["domain"][axis + "_max"] = "1200"
    write_model(config, model)
    # An unaligned split and a partial final batch on every GPU.
    count = 300_003 * devices
    observations = []
    for slots in (0, count - 7, count):
        trial = launch(model, devices, directory / f"volumes-{slots}", capacity=count, host_slots=slots)
        assert trial.returncode == 0, trial.stderr
        width = int(re.search(r"CUDA precision fp(32|64)", trial.stderr)[1]) // 8
        assert f"host_slots {slots} host_bytes {4 * width * slots}" in trial.stderr
        observations.append(
            next(line for line in trial.stderr.splitlines() if line.startswith("CUDA state "))
        )
    assert len(set(observations)) == 1, observations

    # Above the peer sort threshold, compare the partitioned path with
    # one stable radix sort. The uneven population ends in a partial warp.
    config["user_parameters"]["number_of_cells"]["value"] = str(350_001 * devices)
    for axis in "xyz":
        config["domain"][axis + "_max"] = "2460"
    config["overall"]["max_time"] = "0.055"
    write_model(config, model)
    states = []
    for n in (1, devices):
        trial = launch(model, n, directory / f"partition-{n}", capacity=1_050_003 * devices)
        assert trial.returncode == 0, trial.stderr
        state = next(line for line in trial.stderr.splitlines() if line.startswith("CUDA state "))
        assert f"live {1_050_003 * devices} dead 0 " in state, state
        states.append(state)
    assert states[0] == states[1], states
    # Reserve twice the initial population. Exercise both the occupied
    # and spare GPU stripes, including daughters across that boundary.
    config["cell_definitions"][0]["phenotype"]["cycle"]["phase_transition_rates"][0].update(
        value="1000", fixed_duration="true"
    )
    write_model(config, model)
    states = []
    for n in (1, devices):
        trial = launch(model, n, directory / f"growth-{n}", capacity=2_100_006 * devices)
        assert trial.returncode == 0, trial.stderr
        state = next(line for line in trial.stderr.splitlines() if line.startswith("CUDA state "))
        assert f"live {1_400_004 * devices} dead 0 " in state, state
        states.append(state)
    assert states[0] == states[1], states
    for count in ("0", "-1", "2x", "999999"):
        bad = launch(model, count, directory / ("bad" + count))
        assert bad.returncode and ("--gpus" in bad.stderr or "visible" in bad.stderr), bad
