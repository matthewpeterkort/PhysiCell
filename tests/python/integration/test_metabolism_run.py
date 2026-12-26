"""Check field and cell mass balances through the compiled simulator."""

import pytest
from physicell import Snapshot
from resident_cases import ROOT, launch, read_model, write_model

DT = 0.25


def write_oxygen_switch(directory):
    model = read_model(ROOT / "examples/metabolism/model.yaml")
    model["domain"] = {axis: [-20, 20] for axis in "xyz"}
    model["domain"]["spacing"] = 40
    model["overall"].update(max_time=0.75, dt_diffusion=DT, dt_phenotype=DT, dt_mechanics=DT)
    model["save"]["full_data"]["interval"] = DT

    substrates = model["substrates"]
    substrates["glucose"]["initial_condition"] = 0.5
    substrates["oxygen"].update(
        initial_condition=0.02, faces={"xmin": {"enabled": True, "value": 0.02}},
    )
    substrates["lactate"] = dict(units="mM", initial_condition=0, diffusion_coefficient=0, decay_rate=0)
    model["boundary_schedule"] = [{"time": 0.5, "substrate": "oxygen", "concentration": 0.2, "face": "xmin"}]
    phenotype = next(iter(model["cells"].values()))
    phenotype["adaptation"] = {"oxygen": "oxygen", "threshold": 0.05, "induction_time": 0.25, "recovery_time": 0.25}
    del phenotype["metabolism"]["uptake"]["oxygen"]
    phenotype["metabolism"]["glycolysis"] = {
        "glucose": "glucose", "lactate": "lactate", "lactate_per_glucose": 0.5, "hypoxic_lactate_per_glucose": 1.5,
    }
    (directory / "cells.csv").write_text("x,y,z,type\n0,0,0,hct116\n")
    model["initial"] = {"enabled": True, "filename": str(directory / "cells.csv")}
    model["initial"]["random_per_type"] = 0
    path = directory / "oxygen-switch.yaml"
    write_model(model, path)
    return path


@pytest.mark.gpu
def test_oxygen_switch_closes_glucose_and_lactate_budgets(tmp_path):
    model = write_oxygen_switch(tmp_path)
    output = tmp_path / "out"
    result = launch(ROOT / "project_gpu", model, "--run-dir", output, "--snapshots", "on",
                    "--snapshot-format", "compact", "--capacity", "8", timeout=60)
    assert result.returncode == 0, result.stderr + result.stdout

    initial = Snapshot(output / "initial.json")
    frames = [Snapshot(path) for path in sorted(output.glob("output*.json"))]
    assert [frame.simulation_time for frame in frames] == [0.25, 0.5, 0.75, 1.0]
    assert [frame.substrate("oxygen").item() for frame in frames] == pytest.approx([0.02, 0.02, 0.2, 0.2])

    # A cubic micron of a 1 mM solution contains 0.001 fmol.
    volume_scale = initial.mesh.voxel_volume / 1000
    assert volume_scale == pytest.approx(64)
    assert initial.cell_count == 1
    prior = initial
    memory = []
    yields = []
    for frame in frames:
        assert frame.cell_count == 1
        assert frame.cell_column("ID").item() == prior.cell_column("ID").item()
        glucose_loss = (prior.substrate("glucose").item() - frame.substrate("glucose").item()) * volume_scale
        lactate_gain = (frame.substrate("lactate").item() - prior.substrate("lactate").item()) * volume_scale
        uptake = frame.cell_column("metabolic_uptake_glucose").item()
        release = frame.cell_column("metabolic_release_lactate").item()
        assert uptake > 0
        assert release > 0
        assert glucose_loss == pytest.approx(DT * uptake, abs=5e-6)
        assert lactate_gain == pytest.approx(DT * release, abs=5e-6)
        memory.append(frame.cell_column("hypoxia_memory").item())
        yields.append(release / uptake)
        assert yields[-1] == pytest.approx(0.5 + prior.cell_column("hypoxia_memory").item())
        prior = frame
    assert 0 < memory[0] < memory[1]
    assert 0 < memory[3] < memory[2] < memory[1]
    assert yields[0] == pytest.approx(0.5)
    assert yields[0] < yields[1] <= 1.5
    assert yields[-1] < max(yields)
