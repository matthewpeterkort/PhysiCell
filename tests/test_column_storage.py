"""Exercise a burst of births across GPU pages and the host volume boundary."""

import filecmp
import json
import os
import re
import subprocess

import pytest
from test_resident_model import ROOT, configure, named, read_model, write_model

pytestmark = pytest.mark.gpu


def simulate(
    model,
    directory,
    capacity,
    host_slots=0,
    *,
    snapshots=False,
    host_columns=False,
    memcheck=False,
    devices=1,
):
    env = dict(os.environ, PHYSICELL_REPORT_PHASE_TIMES="1", PHYSICELL_REPORT_STATE="1")
    command = [
        str(ROOT / "project_gpu"),
        str(model),
        "--gpus",
        str(devices),
        "--capacity",
        str(capacity),
        "--run-dir",
        str(directory),
        "--snapshots",
        "on" if snapshots else "off",
        "--host-columns",
        "on" if host_columns else "off",
    ]
    if host_slots:
        command.extend(("--host-volume-slots", str(host_slots)))
    if memcheck:
        command = ["compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "91", *command]
    result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
    if memcheck:
        assert "ERROR SUMMARY: 0 errors" in result.stderr + result.stdout, result.stderr + result.stdout
    return result


def check_imports(directory, *, memcheck=False):
    """Snapshot capture must not affect imported positions or later random draws."""
    for case in ("seed-v1", "seed-v2", "positions"):
        model, _ = configure(directory, "seed-v1" if case == "positions" else case)
        if case == "positions":
            config = read_model(model)
            config["user_parameters"]["number_of_cells"]["value"] = "0"
            config["initial_conditions"]["cell_positions"]["filename"] = "positions.csv"
            (directory / "positions.csv").write_text("x,y,z,type\n1,2,3,tumor\n72,5,0,t_cell\n")
            write_model(config, model)
        states = []
        for save in (True, False):
            target = directory / f"imports-{case}-{save}"
            result = simulate(model, target, 64, snapshots=save, memcheck=memcheck)
            assert result.returncode == 0, result.stderr
            states.append(next(line for line in result.stderr.splitlines() if line.startswith("CUDA state ")))
        assert states[0] == states[1], states
        if case == "positions":
            assert "live 2 dead 0 outside 1 " in states[0], states
    print("Imported state matched with and without orientation capture, including distributed parameters.")


def check_rate_columns(directory, *, memcheck=False):
    """Two mutable rates keep separate GPU and host placement across births."""
    config = read_model(ROOT / "tests/fixtures/fixed-90m.yaml")
    for axis in "xyz":
        config["domain"][axis + "_max"] = "240"
    config["user_parameters"]["number_of_cells"]["value"] = "0"
    config["overall"]["max_time"] = "0.02"
    config["initial_conditions"]["cell_positions"].update(
        enabled="true", folder=str(directory), filename="rates.csv"
    )
    named(config["cell_definitions"], "tumor")["phenotype"]["cycle"]["phase_transition_rates"][0]["value"] = (
        "100"
    )
    (directory / "rates.csv").write_text(
        "x,y,z,type,anti_tumoral_factor secretion,apoptosis\n"
        "40,40,40,tumor,1.25,0\n"
        "120,120,120,t_cell,2.5,0.000001\n"
    )
    path = directory / "rates.yaml"
    write_model(config, path)
    states = []
    capacity = 500_003
    for host in (False, True):
        result = simulate(path, directory / f"rates-{host}", capacity, host_columns=host, memcheck=memcheck)
        assert result.returncode == 0, result.stderr
        assert "rate_columns 2" in result.stderr, result.stderr
        host_bytes = int(re.search(r"CUDA cell columns host_bytes (\d+)", result.stderr)[1])
        assert host_bytes == (8 * capacity if host else 0), result.stderr
        states.append(next(line for line in result.stderr.splitlines() if line.startswith("CUDA state ")))
    assert states[0] == states[1] and "live 3 dead 0" in states[0], states


def check_growth(directory, *, memcheck=False):
    model = directory / "burst.yaml"
    config = read_model(ROOT / "tests/fixtures/fixed-90m.yaml")
    config["overall"]["max_time"] = "0.01"
    for axis in "xyz":
        config["domain"][axis + "_max"] = "1500"
    per_type = 100_001
    config["user_parameters"]["number_of_cells"]["value"] = str(per_type)
    for definition in config["cell_definitions"]:
        transition = definition["phenotype"]["cycle"]["phase_transition_rates"][0]
        transition["value"] = "100"
    write_model(config, model)
    initial = per_type * len(config["cell_definitions"])
    final = initial * 2
    observations = []
    for slots in (0, initial - 5, final):
        result = simulate(model, directory / f"tail-{slots}", final, slots, memcheck=memcheck)
        assert result.returncode == 0, result.stderr
        backing = re.search(r"backed_rows (\d+) paged_bytes (\d+) reserved_bytes (\d+)", result.stderr)
        assert backing, result.stderr
        rows, physical, reserved = map(int, backing.groups())
        # Devices without VMM use the ordinary fully backed allocation.
        if rows or memcheck:
            assert initial <= rows < final and 0 < physical < reserved, backing[0]
        state = next(line for line in result.stderr.splitlines() if line.startswith("CUDA state "))
        assert f"live {final} " in state and "nonfinite 0 " in state, state
        observations.append(state)
    assert len(set(observations)) == 1, observations
    overflow = simulate(model, directory / "overflow", final - 1, memcheck=memcheck)
    assert overflow.returncode == 1 and "capacity exhausted" in overflow.stderr, overflow.stderr
    print(f"Matched {final} cells across device pages and two host splits. Overflow rejected.")


def compare_frames(reference, target):
    names = {p.name for p in reference.iterdir()} - {"run.json"}
    assert "final.json" in names and names == {p.name for p in target.iterdir()} - {"run.json"}
    for name in names:
        assert filecmp.cmp(reference / name, target / name, shallow=False), name


def check_motility(directory, *, memcheck=False):
    """Check mixed motility across the host volume boundary."""
    config = read_model(ROOT / "tests/fixtures/fixed-90m.yaml")
    for axis in "xyz":
        config["domain"][axis + "_max"] = "600"
    config["user_parameters"]["number_of_cells"]["value"] = "23334"
    config["overall"]["max_time"] = "0.21"
    for index, definition in enumerate(config["cell_definitions"]):
        options = definition["phenotype"]["motility"]["options"]
        options["enabled"] = "false" if index == 1 else "true"
    model = directory / "directions.yaml"
    write_model(config, model)
    device, split = directory / "device", directory / "split"
    for slots, target in ((0, device), (1, split)):
        result = simulate(model, target, 70_002, slots, snapshots=True, memcheck=memcheck)
        assert result.returncode == 0, result.stderr
    compare_frames(device, split)
    print("Mixed motility snapshots matched across volume placements")


def check_compaction(directory, mode, divide, empty, *, memcheck=False):
    """Remove both ends of the array, then sort and move the surviving rows."""
    model = directory / f"compact-{mode}.yaml"
    config = read_model(ROOT / "tests/fixtures/fixed-90m.yaml")
    config["overall"]["max_time"] = "0.06"
    if divide:
        config["options"]["gpu_mechanics_bin_width"] = "30"
    for axis in "xyz":
        config["domain"][axis + "_max"] = "360"
    block = 1_537
    config["user_parameters"]["number_of_cells"]["value"] = str(block)
    for definition in config["cell_definitions"]:
        phenotype = definition["phenotype"]
        if definition["name"] == "t_cell":
            phase = phenotype["cycle"]["phase_transition_rates"][0]
            phase.update(value="100" if divide else "0.001", fixed_duration="true")
            if not empty:
                continue
        apoptosis = named(phenotype["death"], "apoptosis")
        apoptosis["death_rate"] = "100"
        apoptosis.pop("phase_transition_rates", None)
        apoptosis["phase_durations"] = [{"index": "0", "fixed_duration": "true", "value": "0.05"}]
    write_model(config, model)

    expected = 0 if empty else block * (2 if divide else 1)
    states = []
    save = not empty
    for capacity in (block * 5, 400_003):
        paged = capacity == 400_003
        target = directory / f"{mode}-{capacity}"
        result = simulate(
            model,
            target,
            capacity,
            capacity - block - 3 if paged else 0,
            snapshots=save,
            host_columns=paged,
            memcheck=memcheck,
        )
        assert result.returncode == 0, result.stderr
        state = next(line for line in result.stderr.splitlines() if line.startswith("CUDA state "))
        assert f"live {expected} dead 0 " in state and "nonfinite 0 " in state, state
        assert "mechanics_steps 2 phenotype_steps 1" in state, state
        states.append(state)
        if not paged:
            reference = target
        elif save:
            compare_frames(reference, target)
    assert states[0] == states[1], states
    print(f"{mode} compaction matched {expected} survivors with and without spare pages")


def regrowth_model(directory):
    """Remove two types while the contact graph still refers to the larger population."""
    block = 70_001
    model = directory / "regrowth.yaml"
    config = read_model(ROOT / "tests/fixtures/fixed-90m.yaml")
    config["overall"].update(max_time="1.11", dt_mechanics="0.3")
    config["save"]["full_data"].update(enable="true", interval="0.20")
    for axis in "xyz":
        config["domain"][axis + "_max"] = "1500"
    for definition in config["cell_definitions"]:
        phenotype = definition["phenotype"]
        if definition["name"] == "t_cell":
            rate = phenotype["cycle"]["phase_transition_rates"][0]
            rate.update(value=str(1 / 0.6), fixed_duration="true")
        else:
            apoptosis = named(phenotype["death"], "apoptosis")
            apoptosis["death_rate"] = "100"
            apoptosis.pop("phase_transition_rates", None)
            apoptosis["phase_durations"] = [{"index": "0", "fixed_duration": "true", "value": "0.15"}]
    # Leave room for daughter placement and interleave survivors with vacancies.
    path = directory / "regrowth.csv"
    config["user_parameters"]["number_of_cells"]["value"] = "0"
    config["initial_conditions"]["cell_positions"].update(
        enabled="true", folder=str(directory), filename=path.name
    )
    with path.open("w") as stream:
        stream.write("x,y,z,type\n")
        for i in range(3 * block):
            name = ("tumor", "t_cell", "macrophage")[i % 3]
            stream.write(f"{200 + i % 60 * 16},{200 + i // 60 % 60 * 16},{200 + i // 3600 * 16},{name}\n")
    write_model(config, model)
    return model, block


def check_regrowth(directory, devices=1, *, memcheck=False):
    model, block = regrowth_model(directory)
    reference = directory / "resident"
    for mapped, target in ((False, reference), (True, directory / "mapped")):
        result = simulate(
            model,
            target,
            7 * block,
            snapshots=True,
            host_columns=mapped,
            memcheck=memcheck,
            devices=devices if mapped else 1,
        )
        assert result.returncode == 0, result.stderr
        assert f"CUDA state live {4 * block} dead 0 outside 0 " in result.stderr, result.stderr
        counts = [
            json.loads((target / name).read_bytes())["cells"]["count"]
            for name in ("initial.json", "output00000001.json", "output00000003.json", "final.json")
        ]
        assert counts == [3 * block, block, 2 * block, 4 * block], counts
        if "CUDA cell pages peak_rows" in result.stderr:
            changes = [
                tuple(map(int, row))
                for row in re.findall(
                    r"CUDA cell pages count (\d+) retained (\d+) backed_rows (\d+) mapped_bytes (\d+) released_bytes (\d+)",
                    result.stderr,
                )
            ]
            assert all(backed >= max(active, retained) for active, retained, backed, *_ in changes)
            assert any(active == block and released for active, _, _, _, released in changes), result.stderr
            assert changes[-1][3] > min(row[3] for row in changes), changes
        else:
            assert not memcheck and devices == 1, result.stderr
        if mapped:
            compare_frames(reference, target)
    print(f"Regrowth matched after removing {2 * block} cells and reusing the released rows.")


@pytest.mark.parametrize(
    "exercise", [check_imports, check_rate_columns, check_growth, check_regrowth, check_motility]
)
def test_columns(tmp_path, pytestconfig, exercise):
    exercise(tmp_path, memcheck=pytestconfig.getoption("--memcheck"))


@pytest.mark.parametrize(
    ("mode", "divide", "empty"),
    [
        ("spatial", False, False),
        ("division", True, False),
        ("empty", False, True),
    ],
)
def test_compaction(tmp_path, pytestconfig, mode, divide, empty):
    check_compaction(tmp_path, mode, divide, empty, memcheck=pytestconfig.getoption("--memcheck"))
