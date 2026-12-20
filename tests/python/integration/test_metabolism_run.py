"""Check field and cell mass balances through the compiled simulator."""

import numpy as np
import pytest
from physicell import Snapshot
from resident_cases import ROOT, launch, named, read_model, write_model

DT = 0.25


def write_oxygen_switch(directory):
    model = read_model(ROOT / "examples/metabolism/model.yaml")
    model["domain"].update({
        f"{axis}_{bound}": value
        for axis in "xyz"
        for bound, value in (("min", -20), ("max", 20))
    })
    model["domain"].update(dx=40, dy=40, dz=40, use_2D=False)
    model["overall"].update(max_time=0.75, dt_diffusion=DT, dt_phenotype=DT, dt_mechanics=DT)
    model["save"]["full_data"]["interval"] = DT

    substrates = model["microenvironment_setup"]["substrates"]
    named(substrates, "glucose")["initial_condition"] = 0.5
    named(substrates, "oxygen").update(
        initial_condition=0.02, Dirichlet_options=[{"ID": "xmin", "enabled": True, "value": 0.02}],
    )
    substrates.append({
        "name": "lactate", "units": "mM", "initial_condition": 0,
        "physical_parameter_set": {"diffusion_coefficient": 0, "decay_rate": 0},
    })
    model["boundary_schedule"] = [{"time": 0.5, "substrate": "oxygen", "concentration": 0.2, "face": "xmin"}]
    phenotype = model["cell_definitions"][0]["phenotype"]
    phenotype["adaptation"] = {"oxygen": "oxygen", "threshold": 0.05, "induction_time": 0.25, "recovery_time": 0.25}
    phenotype["metabolism"]["uptake"] = [
        entry for entry in phenotype["metabolism"]["uptake"] if entry["substrate"] == "glucose"
    ]
    phenotype["metabolism"]["glycolysis"] = {
        "glucose": "glucose", "lactate": "lactate", "lactate_per_glucose": 0.5, "hypoxic_lactate_per_glucose": 1.5,
    }
    (directory / "cells.csv").write_text("x,y,z,type\n0,0,0,HCT116\n")
    model["initial_conditions"] = {
        "cell_positions": {"type": "csv", "enabled": True, "folder": str(directory), "filename": "cells.csv"},
    }
    model["user_parameters"]["number_of_cells"]["value"] = 0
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
        prior = frame
    assert 0 < memory[0] < memory[1]
    assert 0 < memory[3] < memory[2] < memory[1]
    assert yields[0] == pytest.approx(0.5)
    assert yields[0] < yields[1] <= 1.5
    assert yields[-1] < max(yields)


@pytest.mark.gpu
@pytest.mark.parametrize("checkpoint_time", (0.5, 0.625))
def test_well_dosing_refresh_and_washout_survive_restart(tmp_path, checkpoint_time):
    model = read_model(ROOT / "tests/fixtures/growing/model.yaml")
    model["domain"].update(x_min=-20, x_max=20, y_min=-20, y_max=20, dz=12, use_2D=True)
    model["overall"].update(max_time=0.75, dt_diffusion=0.125, dt_phenotype=0.125, dt_mechanics=0.125)
    model["save"]["full_data"].update(interval=0.125, enable=True)
    model["initial_conditions"]["cell_positions"]["enabled"] = False

    substrates = model["microenvironment_setup"]["substrates"]
    substrates[0].update(
        name="compound", units="uM", initial_condition=0,
        physical_parameter_set={"diffusion_coefficient": 0, "decay_rate": 0},
    )
    substrates.append({
        "name": "tracer", "units": "uM", "initial_condition": 1,
        "physical_parameter_set": {"diffusion_coefficient": 0, "decay_rate": 0},
    })
    model["cell_definitions"][0]["phenotype"].pop("secretion")
    model["medium_schedule"] = [
        {"time": 0.125, "substrate": "compound", "fraction": 1, "concentration": 2},
        {"time": 0.5, "substrate": "compound", "fraction": 0.25, "concentration": 10},
        {"time": 0.75, "substrate": "compound", "fraction": 1, "concentration": 0},
    ]
    path = tmp_path / "well.yaml"
    write_model(model, path)

    def run(destination, *flags):
        result = launch(ROOT / "project_gpu", path, "--run-dir", destination, "--snapshots", "on",
                        "--snapshot-format", "compact", "--capacity", "8", *flags, timeout=120)
        assert result.returncode == 0, result.stderr + result.stdout
        return [Snapshot(manifest) for manifest in sorted(destination.glob("output*.json"))]

    checkpoint = tmp_path / "restart.pc"
    reference = tmp_path / "reference"
    frames = run(reference, "--checkpoint", checkpoint, "--checkpoint-interval", str(checkpoint_time))
    assert checkpoint.is_file()
    assert [frame.simulation_time for frame in frames] == [step / 8 for step in range(1, 8)]

    initial = Snapshot(reference / "initial.json")
    assert initial.cell_count == 0
    voxel_volume = initial.mesh.voxel_volume
    assert voxel_volume == 4800
    for frame, concentration in zip([initial, *frames], [0, 0, 2, 2, 2, 4, 4, 0], strict=True):
        assert frame.cell_count == 0
        compound = frame.substrate("compound")
        np.testing.assert_array_equal(compound, np.full(4, concentration))
        np.testing.assert_array_equal(frame.substrate("tracer"), np.ones(4))
        assert compound.sum() * voxel_volume * 1e-6 == pytest.approx(concentration * 0.0192)

    resumed = run(tmp_path / "resumed", "--resume", checkpoint)
    expected = [frame for frame in frames if frame.simulation_time > checkpoint_time]
    assert [frame.simulation_time for frame in resumed] == [frame.simulation_time for frame in expected]
    for actual, prior in zip(resumed, expected, strict=True):
        np.testing.assert_array_equal(actual.substrate("compound"), prior.substrate("compound"))
