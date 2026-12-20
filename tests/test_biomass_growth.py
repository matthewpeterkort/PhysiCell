"""Independent and native biosynthesis-to-cycle biomass-gate checks."""

import math
from pathlib import Path

import numpy as np
import pytest
from physicell import (
    BiomassStoichiometry,
    Biosynthesis,
    GrowthControl,
    MaintenanceDemand,
    Metabolism,
    MichaelisMenten,
    MinimumBiomass,
    Model,
    Snapshot,
)
from resident_cases import ROOT, launch, read_model, write_model

from examples.metabolism.biomass_growth import (
    biomass_cycle_entry_rate,
    response_activation,
)


def test_biomass_gate_limits_and_combined_factors():
    zero = biomass_cycle_entry_rate(10.0, 0.0, 0.5)
    assert zero.cycle_entry_rate == 0.0 and zero.biomass_activation == 0.0
    half = biomass_cycle_entry_rate(10.0, 0.5, 0.5)
    assert half.biomass_activation == pytest.approx(0.5)
    assert half.cycle_entry_rate == pytest.approx(5.0)
    above = biomass_cycle_entry_rate(10.0, 2.0, 0.5)
    below = biomass_cycle_entry_rate(10.0, 0.25, 0.5)
    assert below.cycle_entry_rate < half.cycle_entry_rate < above.cycle_entry_rate
    powered = biomass_cycle_entry_rate(10.0, 1.0, 1.0, power=2.0)
    assert powered.biomass_activation == pytest.approx(0.5)
    combined = biomass_cycle_entry_rate(
        10.0, 0.5, 0.5, nutrient_activation=0.4, crowding_activation=0.25)
    assert combined.cycle_entry_rate == pytest.approx(10.0 * 0.4 * 0.75 * 0.5)
    assert response_activation(0.0, 1.0) == 0.0
    assert response_activation(1.0, 1.0) == pytest.approx(0.5)


@pytest.mark.parametrize("kwargs", [
    {"entry_rate": -1.0}, {"biomass_production": -0.1},
    {"half_response": 0.0}, {"power": 0.0},
    {"nutrient_activation": 1.1}, {"crowding_activation": -0.1},
    {"half_response": math.nan},
])
def test_invalid_biomass_gate_inputs(kwargs):
    args = dict(entry_rate=1.0, biomass_production=1.0, half_response=1.0)
    args.update(kwargs)
    with pytest.raises(ValueError):
        biomass_cycle_entry_rate(**args)


def test_typed_biomass_growth_gate_round_trip_and_validation(tmp_path):
    model = Model.from_yaml(Path(__file__).resolve().parents[1] / "examples/metabolism/model.yaml")
    tumor = model.get_cell_type("HCT116")
    uptake = [MichaelisMenten(substrate="glucose", max_rate=4.272, half_saturation=0.092)]
    synthesis = Biosynthesis(
        stoichiometry=[BiomassStoichiometry(substrate="glucose", coefficient=1.0)],
        maintenance=[MaintenanceDemand(substrate="glucose", rate=0.02)],
        requested_biomass_rate=1.0,
    )
    growth = GrowthControl(biomass=MinimumBiomass(half_response=0.5, power=2.0))
    tumor.configure(metabolism=Metabolism(uptake=uptake, biosynthesis=synthesis), growth=growth)
    path = tmp_path / "biomass_growth.yaml"
    path.write_text(model.to_yaml())
    loaded = Model.from_yaml(path).get_cell_type("HCT116").phenotype
    assert loaded.growth == growth
    assert loaded.growth.biomass.half_response == 0.5
    with pytest.raises(ValueError, match="half_response"):
        MinimumBiomass(half_response=0)
    with pytest.raises(ValueError, match="power"):
        MinimumBiomass(half_response=1, power=-1)


EXAMPLE = ROOT / "examples/metabolism/model.yaml"


def biomass_growth_model(*, biomass_gate=True, half_response=0.5, glucose=1.0, max_time=0.0):
    model = read_model(EXAMPLE)
    model["overall"].update(max_time=max_time, dt_diffusion=0.25, dt_phenotype=0.25, dt_mechanics=0.25)
    model["save"]["full_data"]["interval"] = 0.25
    fields = model["microenvironment_setup"]["substrates"]
    fields.clear()
    fields.append({"name": "glucose", "units": "mM", "initial_condition": glucose,
                   "physical_parameter_set": {"diffusion_coefficient": 0, "decay_rate": 0}})
    cell = model["cell_definitions"][0]
    cell["phenotype"]["cycle"] = {
        "code": 5, "phase_transition_rates": [
            {"start_index": 0, "end_index": 0, "fixed_duration": False, "value": 100}]}
    cell["phenotype"]["metabolism"] = {
        "uptake": [{"substrate": "glucose", "max_rate": 4.272, "half_saturation": 0.092}],
        "biosynthesis": {
            "stoichiometry": [{"substrate": "glucose", "coefficient": 1.0}],
            "maintenance": [],
            "requested_biomass_rate": 1.0,
        },
    }
    if biomass_gate:
        cell["phenotype"]["growth"] = {
            "biomass": {"half_response": half_response, "power": 1.0}}
    else:
        cell["phenotype"].pop("growth", None)
    return model


def simulate_biomass_growth(model, root, *flags):
    root.mkdir(parents=True)
    path = root / "model.yaml"
    write_model(model, path)
    frames = root / "frames"
    result = launch(ROOT / "project_gpu", path, "--run-dir", frames,
                    "--snapshots", "on", "--snapshot-format", "compact", *flags, timeout=120)
    assert result.returncode == 0, result.stderr + result.stdout
    return Snapshot(frames / "final.json")


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for biomass growth run")
def test_native_biomass_gate_controls_division_and_requires_biosynthesis(tmp_path):
    enabled = simulate_biomass_growth(biomass_growth_model(), tmp_path / "enabled")
    assert enabled.cell_count == 2
    starved = simulate_biomass_growth(biomass_growth_model(glucose=0.0), tmp_path / "starved")
    assert starved.cell_count == 1
    high_half = simulate_biomass_growth(
        biomass_growth_model(half_response=1e9), tmp_path / "high-half")
    assert high_half.cell_count == 1
    plain = simulate_biomass_growth(
        biomass_growth_model(biomass_gate=False, glucose=0.0), tmp_path / "off")
    assert plain.cell_count == 2
    assert np.all(plain.cell_column("biomass_produced") == 0)
    missing = biomass_growth_model()
    missing["cell_definitions"][0]["phenotype"]["metabolism"].pop("biosynthesis")
    with pytest.raises(AssertionError, match="requires biosynthesis"):
        simulate_biomass_growth(missing, tmp_path / "missing")


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for biomass growth run")
def test_native_biomass_gate_restart_preserves_division_trajectory(tmp_path):
    checkpoint = tmp_path / "growth.pc"
    original = simulate_biomass_growth(
        biomass_growth_model(max_time=0.5), tmp_path / "original",
        "--capacity", "16", "--checkpoint", checkpoint, "--checkpoint-interval", "0.1")
    resumed = simulate_biomass_growth(
        biomass_growth_model(max_time=0.5), tmp_path / "resumed",
        "--capacity", "16", "--resume", checkpoint)
    assert original.cell_count > 2
    np.testing.assert_array_equal(original.cells(), resumed.cells())
    np.testing.assert_array_equal(original.fields(), resumed.fields())
    for name in ("biomass_produced", "biomass_maintenance_satisfied"):
        np.testing.assert_array_equal(original.cell_column(name), resumed.cell_column(name))
