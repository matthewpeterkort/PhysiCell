"""Exercise a burst of births across GPU pages and the host volume boundary."""
import argparse
import filecmp
import os
import re
import subprocess
import tempfile
from pathlib import Path

from test_resident_model import ROOT, named, read_model, write_model


def simulate(model, directory, capacity, host_slots=0, *, snapshots=False, host_columns=False, memcheck=False):
    env = dict(os.environ, PHYSICELL_GPU_CELL_CAPACITY=str(capacity),
               PHYSICELL_REPORT_PHASE_TIMES="1", PHYSICELL_REPORT_STATE="1")
    env.pop("PHYSICELL_GPU_MECHANICS_WORK", None)
    command = [str(ROOT / "project_gpu"), str(model), "--gpus", "1", "--run-dir", str(directory),
               "--snapshots", "on" if snapshots else "off", "--host-columns", "on" if host_columns else "off"]
    if host_slots:
        command.extend(("--host-volume-slots", str(host_slots)))
    if memcheck:
        command = ["compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "91", *command]
    result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
    if memcheck:
        assert "ERROR SUMMARY: 0 errors" in result.stderr + result.stdout, result.stderr + result.stdout
    return result


def check_growth(directory, *, memcheck=False):
    model = directory / "burst.yaml"
    config = read_model(ROOT / "config/scale_a100_90m.yaml")
    config["overall"]["max_time"] = "0.01"
    config["options"]["gpu_mechanics_work"] = "spatial"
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
    """Keep a motile type on either side of an omitted type in the slot order."""
    config = read_model(ROOT / "config/scale_a100_90m.yaml")
    for axis in "xyz":
        config["domain"][axis + "_max"] = "600"
    config["user_parameters"]["number_of_cells"]["value"] = "23334"
    config["overall"]["max_time"] = "0.21"
    for index, definition in enumerate(config["cell_definitions"]):
        options = definition["phenotype"]["motility"]["options"]
        options["enabled"] = "false" if index == 1 else "true"
    model = directory / "directions.yaml"
    write_model(config, model)
    compact, dense = directory / "omitted", directory / "dense"
    # A host volume split forces a separate record for every slot.
    for slots, target, omitted in ((0, compact, 23_334), (1, dense, 0)):
        result = simulate(model, target, 70_002, slots, snapshots=True, memcheck=memcheck)
        assert result.returncode == 0, result.stderr
        assert f"CUDA motility omitted {omitted} rows" in result.stderr, result.stderr
    compare_frames(dense, compact)
    print("Dense and sparse motility snapshots matched")


def check_compaction(directory, mode, divide, empty, *, memcheck=False):
    """Remove both ends of the array, then sort and move the surviving rows."""
    model = directory / f"compact-{mode}.yaml"
    config = read_model(ROOT / "config/scale_a100_90m.yaml")
    config["overall"]["max_time"] = "0.06"
    config["options"]["gpu_mechanics_work"] = mode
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
    save = mode != "slab"
    for capacity in (block * 5, 400_003):
        paged = capacity == 400_003
        target = directory / f"{mode}-{capacity}"
        result = simulate(model, target, capacity, capacity - block - 3 if paged else 0,
                          snapshots=save, host_columns=paged, memcheck=memcheck)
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memcheck", action="store_true", help="Run every case under Compute Sanitizer")
    memcheck = parser.parse_args().memcheck
    with tempfile.TemporaryDirectory(prefix="physicell-columns-") as temporary:
        directory = Path(temporary)
        check_growth(directory, memcheck=memcheck)
        check_motility(directory, memcheck=memcheck)
        check_compaction(directory, "spatial", divide=False, empty=False, memcheck=memcheck)
        check_compaction(directory, "dense", divide=True, empty=False, memcheck=memcheck)
        check_compaction(directory, "slab", divide=False, empty=True, memcheck=memcheck)
