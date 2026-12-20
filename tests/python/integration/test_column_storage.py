"""Exercise a burst of births across GPU pages and the host volume boundary."""

import re

import pytest
from physicell import Snapshot
from resident_cases import ROOT, configure, named, read_model, write_model
from storage_cases import check_regrowth, compare_frames, simulate

pytestmark = pytest.mark.gpu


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


def check_custom_imports(directory, *, memcheck=False):
    """Sparse scalar overrides must preserve type defaults and adjacent vector data."""
    model, _ = configure(directory, "custom")
    config = read_model(model)
    config["initial_conditions"]["cell_positions"].update(folder=str(directory), filename="custom.csv")
    for definition in config["cell_definitions"]:
        definition["custom_data"]["pair"] = {"value": "3,4", "conserved": "false", "units": "none"}
    (directory / "custom.csv").write_text(
        "x,y,z,type,custom:sample,custom 0\n"
        "10,10,0,tumor,,\n"
        "40,10,0,t_cell,2.5,skip\n"
        "10,40,0,tumor,4,7\n"
        "40,40,0,t_cell\n"
    )
    for distributed, expected in [(False, [1, 2.5, 7, 0]), (True, [5, 2.5, 5, 0])]:
        if distributed:
            named(config["cell_definitions"], "tumor")["initial_parameter_distributions"] = {
                "enabled": "true",
                "distributions": [
                    {"type": "Uniform", "check_base": "false", "behavior": "custom:sample", "min": "5", "max": "5"}
                ],
            }
        write_model(config, model)
        target = directory / f"custom-{distributed}"
        result = simulate(model, target, 64, snapshots=True, memcheck=memcheck)
        assert result.returncode == 0, result.stderr
        for name in ("initial", "final"):
            frame = Snapshot(target / f"{name}.json")
            assert frame.cell_column("sample").tolist() == expected
            assert frame.cell_column("pair").tolist() == [[3, 4]] * 4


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
        width = int(re.search(r"CUDA precision fp(32|64)", result.stderr)[1]) // 8
        assert host_bytes == (width * capacity if host else 0), result.stderr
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


@pytest.mark.parametrize(
    "exercise", [check_imports, check_custom_imports, check_rate_columns, check_growth, check_regrowth, check_motility]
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
