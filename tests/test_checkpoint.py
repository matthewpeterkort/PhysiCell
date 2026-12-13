"""Restart a resident run in a fresh process and compare every subsequent frame."""

import json
import os
import subprocess

import pytest
from resident_cases import ROOT, configure, read_model, write_model
from storage_cases import regrowth_model

pytestmark = pytest.mark.gpu


def execute(model, destination, *flags, success=True, memcheck=False):
    command = [ROOT / "project_gpu", model, "--run-dir", destination, *flags]
    if memcheck:
        command = ["compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "91", *command]
    result = subprocess.run(
        command,
        cwd=ROOT,
        env=dict(os.environ, PHYSICELL_REPORT_STATE="1"),
        capture_output=True,
        text=True,
        timeout=120,
    )
    if memcheck:
        assert "ERROR SUMMARY: 0 errors" in result.stderr + result.stdout, result.stderr + result.stdout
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
