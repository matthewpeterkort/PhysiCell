"""Snapshot comparisons and page reclamation scenarios shared by GPU suites."""

import filecmp
import json
import os
import re
import subprocess

from resident_cases import ROOT, named, read_model, write_model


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


def compare_frames(reference, target):
    names = {p.name for p in reference.iterdir()} - {"run.json"}
    assert "final.json" in names and names == {p.name for p in target.iterdir()} - {"run.json"}
    for name in names:
        assert filecmp.cmp(reference / name, target / name, shallow=False), name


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
