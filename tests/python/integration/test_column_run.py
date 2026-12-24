"""A layer-resolved liquid with planar cells and an independent soluble reference."""

from dataclasses import replace

import numpy as np
import pytest
from physicell import LiquidEvent, Model, Snapshot, SurfaceGas, WellFluid
from resident_cases import ROOT, launch, read_model, write_model
from resident_well import simulate, values
from well_cases import experiment_model

pytestmark = pytest.mark.gpu
SOURCE = ROOT / "tests/fixtures/wells/experiment.yaml#column"


def configured(folder, *, sink=20, layers=8, dt=0.1, transfer=0, diffusivity=30000, end=4, events=()):
    model = experiment_model("column")
    fields = model.settings["microenvironment_setup"]["substrates"]
    fields[0]["physical_parameter_set"]["diffusion_coefficient"] = diffusivity
    model.settings["overall"].update(dt_diffusion=dt, max_time=end - dt / 2)
    model.settings["save"]["full_data"]["interval"] = 1
    cell = model.get_cell_type("sensor")
    uptake = cell.phenotype.metabolism
    cell.configure(metabolism=replace(uptake, membrane=(replace(uptake.membrane[0], kin=100 * sink),)))
    gas = SurfaceGas(substrate="oxygen", equilibrium_mM=2, velocity_um_per_min=transfer)
    liquid = WellFluid(initial_ml=2e-5, layers=layers, events=tuple(events), surface_gases=(gas,))
    model = Model(settings=model.settings, well_fluid=liquid, input_root=ROOT)
    model.validate()
    path = folder.with_suffix(".yaml")
    path.write_text(model.to_yaml())
    return path


def reference(layers, dt, end, diffusion, transfer, sink, depth=2000):
    """Dense implicit linear solve independent of the line-sweep implementation."""
    dz = depth / layers
    gradient = np.diff(np.eye(layers), axis=0)
    matrix = np.eye(layers) + gradient.T @ gradient * (diffusion * dt / dz**2)
    result = np.ones(layers)
    top, uptake = 0., 0.
    for _ in range(round(end / dt)):
        entered = (2 - result[-1]) * -np.expm1(-dt * transfer / dz)
        result[-1] += entered
        top += entered * dz * 10
        result = np.linalg.solve(matrix, result)
        result[0] /= 1 + sink * dt / dz
        uptake += sink * dt * result[0] * 10
    return result, top, uptake


@pytest.mark.parametrize("layers,diffusion,transfer,sink", [
    (8, 30000, 0, 0), (8, 30000, 0, 20), (8, 30000, 100, 20),
    (8, 0, 100, 0), (8, 3000000, 0, 2), (1, 30000, 100, 2),
])
def test_distinct_top_and_bottom_fluxes(tmp_path, layers, diffusion, transfer, sink):
    folder = tmp_path / "well"
    path = configured(folder, diffusivity=diffusion, transfer=transfer, sink=sink, layers=layers)
    final = simulate(path, folder)
    concentrations, top, uptake = reference(layers, 0.1, 4, diffusion, transfer, sink)
    assert final.mesh.voxel_volume == pytest.approx(2e7 / layers)
    assert final.cell_column("position")[0, 2] == 0
    np.testing.assert_allclose(final.substrate("oxygen"), concentrations, rtol=2e-5)
    amounts = final.well_material_fmol()
    gas = final.metadata["well_fluid"]["gas_net_fmol"]["oxygen"]
    assert gas == pytest.approx(top, abs=0.02)
    assert amounts["intracellular"]["membrane_oxygen"] == pytest.approx(uptake, abs=0.02)
    assert amounts["field"]["oxygen"] + amounts["intracellular"]["membrane_oxygen"] == pytest.approx(
        20000 + gas, abs=0.05)


def test_layered_sampling_and_refill_commit_gas_once_across_restart(tmp_path):
    event = LiquidEvent(time=3, withdraw_ml=5e-6, evaporate_ml=5e-6, add_ml=0, fresh_mM={})
    refill = LiquidEvent(time=4, withdraw_ml=0, evaporate_ml=0, add_ml=1e-5, fresh_mM={"oxygen": 0.25})
    for n, events in enumerate(((), (event,), (event, refill))):
        output = tmp_path / f"case{n}"
        path = configured(output, transfer=100, events=events, end=5)
        save = tmp_path / "state.pc"
        final = simulate(path, output, "--checkpoint", save, "--checkpoint-interval", "4")
        pre = Snapshot(output / "output00000003.json")
        replay = simulate(path, tmp_path / f"replay{n}", "--resume", save)
        np.testing.assert_array_equal(final.fields(), replay.fields())
        np.testing.assert_array_equal(final.cells(), replay.cells())
        assert final.metadata["well_fluid"] == replay.metadata["well_fluid"]
        captured = final.metadata["well_fluid"]
        depth = 1000 if n == 1 else 2000
        assert captured["depth_um"] == pytest.approx(depth)
        assert final.mesh.coordinates[2][0] == pytest.approx(depth / 16)
        amount = final.well_material_fmol()
        removed = pre.well_material_fmol()["field"]["oxygen"] / 4 if n else 0
        added = refill.fresh_mM["oxygen"] * refill.add_ml * 1e9 if n == 2 else 0
        assert amount["field"]["oxygen"] + amount["intracellular"]["membrane_oxygen"] + removed == pytest.approx(
            20000 + added + captured["gas_net_fmol"]["oxygen"], abs=0.1)


def test_settling_moves_the_consumer_between_layers_with_no_horizontal_movement(tmp_path):
    model = read_model(SOURCE)
    model["overall"].update(max_time=1.5, dt_diffusion=1)
    model["save"]["full_data"]["interval"] = 1
    model["well_fluid"].update(layers=4)
    model["microenvironment_setup"]["substrates"][0]["physical_parameter_set"]["diffusion_coefficient"] = 0
    cell = model["cell_definitions"][0]["phenotype"]
    cell["plate_attachment"].update(initial_gap_um=1500, initially_attached=False, settling_um_per_min=750,
                                    attachment_per_min=1000)
    path = tmp_path / "settling.yaml"
    write_model(model, path)
    final = simulate(path, tmp_path / "out")
    first = Snapshot(tmp_path / "out/output00000001.json")
    assert values(first, "plate_gap_um") == [750]
    assert first.substrate("oxygen")[1] < 1 and first.substrate("oxygen")[0] == 1
    assert final.substrate("oxygen")[0] < 1 and final.substrate("oxygen")[1] == first.substrate("oxygen")[1]
    assert final.substrate("oxygen")[2:].tolist() == [1, 1]


@pytest.mark.parametrize("invalid", ("zero", "negative", "duplicate", "unknown"))
def test_invalid_boundaries(tmp_path, invalid):
    settings = read_model(SOURCE)
    fluid = settings["well_fluid"]
    gas, = fluid["surface_gases"]
    if invalid == "zero":
        fluid["layers"] = 0
    elif invalid == "negative":
        gas["velocity_um_per_min"] = -1
    elif invalid == "duplicate":
        fluid["surface_gases"].append(dict(gas))
    else:
        gas["substrate"] = "unknown"
    with pytest.raises(ValueError):
        Model(settings=settings).validate()
    path = tmp_path / "invalid.yaml"
    write_model(settings, path)
    result = launch(ROOT / "project_gpu", "--validate", path)
    assert result.returncode and "well_fluid" in result.stdout + result.stderr


def test_oxidative_atp_follows_available_bottom_oxygen_at_matching_exposure(tmp_path):
    settings = read_model(SOURCE)
    settings["overall"].update(max_time=0.5, dt_diffusion=1)
    settings["save"]["full_data"]["interval"] = 1
    fields = settings["microenvironment_setup"]["substrates"]
    fields[0].update(initial_condition=0)
    fields += [dict(name=name, units="mM", initial_condition=0,
                    physical_parameter_set=dict(diffusion_coefficient=0, decay_rate=0)) for name in ("glucose", "lactate")]
    settings["cell_definitions"][0]["phenotype"]["metabolism"] = dict(
        uptake=[dict(substrate=name, max_rate=0.2, half_saturation=0.001) for name in ("oxygen", "glucose")],
        glycolysis=dict(glucose="glucose", lactate="lactate", lactate_per_glucose=1),
        atp=dict(oxygen="oxygen", lactate="lactate", p_to_o2=5, atp_linked_fraction=0.8, leak_fraction=0.2,
                 leak_weight=0, glycolytic_atp_per_lactate=1))
    gradient = np.diff(np.eye(4), axis=0)
    supplied = np.zeros(4)
    supplied[-1] = -np.expm1(-100 / 500)
    bottom = np.linalg.solve(np.eye(4) + 30000 * gradient.T @ gradient / 500**2, supplied)[0]
    measured = {}
    for label, layers, velocity, oxygen in [("depth", 4, 100, 0), ("mixed", 1, 100, 0),
                                            ("matched", 1, 0, float(bottom)), ("closed", 4, 0, 0)]:
        settings["well_fluid"]["layers"] = layers
        settings["well_fluid"]["surface_gases"][0]["velocity_um_per_min"] = velocity
        fields[0]["initial_condition"] = oxygen
        path = tmp_path / f"{label}.yaml"
        write_model(settings, path)
        frame = simulate(path, tmp_path / label)
        uptake = values(frame, "metabolic_uptake_oxygen")[0]
        measured[label] = values(frame, "atp_total")[0]
        assert measured[label] == pytest.approx(4 * uptake)
        assert values(frame, "atp_glycolytic")[0] == 0
        assert frame.well_material_fmol()["field"]["oxygen"] + uptake == pytest.approx(
            frame.metadata["well_fluid"]["gas_net_fmol"]["oxygen"] + oxygen * 2e4, rel=3e-6)
    assert measured["mixed"] > measured["depth"] > measured["closed"] == 0
    assert measured["depth"] == pytest.approx(measured["matched"], rel=2e-5)
    assert measured["depth"] == pytest.approx(0.8 * bottom / (0.001 + bottom), rel=2e-5)
