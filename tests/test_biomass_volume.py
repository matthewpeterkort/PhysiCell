"""Independent and native biomass-to-volume growth coupling checks."""

from pathlib import Path

import numpy as np
import pytest
from physicell import (
    BiomassStoichiometry,
    Biosynthesis,
    MaintenanceDemand,
    Metabolism,
    MichaelisMenten,
    Model,
    Snapshot,
)
from resident_cases import ROOT, launch, read_model, write_model

from examples.metabolism.biomass_volume import (
    apply_biomass_volume,
    biomass_volume_increment,
)


def initial_volume():
    total = 1200.0
    nuclear = 400.0
    cytoplasmic = total - nuclear
    fluid_fraction = 0.7
    fluid = fluid_fraction * total
    nuclear_fluid = (nuclear / total) * fluid
    cyto_fluid = fluid - nuclear_fluid
    cyto_solid = cytoplasmic - cyto_fluid
    return total, fluid, nuclear, cytoplasmic, cyto_fluid, cyto_solid


def test_increment_conservation_and_fluid_fraction():
    total, fluid, nuclear, cyto, cyto_fluid, cyto_solid = initial_volume()
    increment = biomass_volume_increment(2.0, 50.0, 0.25)
    assert increment == pytest.approx(25.0)
    result = apply_biomass_volume(total, fluid, nuclear, cyto, cyto_fluid, cyto_solid, increment)
    assert result.total_volume == pytest.approx(total + increment)
    assert result.nuclear_volume == pytest.approx(nuclear)
    assert result.cytoplasmic_volume == pytest.approx(cyto + increment)
    assert result.fluid_fraction == pytest.approx(fluid / total)
    assert result.nuclear_volume + result.cytoplasmic_volume == pytest.approx(result.total_volume)
    assert result.cytoplasmic_fluid + result.cytoplasmic_solid == pytest.approx(result.cytoplasmic_volume)
    assert result.radius == pytest.approx((result.total_volume / 4.188790204786391) ** (1 / 3))
    assert result.surface_area == pytest.approx(3 * result.total_volume / result.radius)
    unchanged = apply_biomass_volume(total, fluid, nuclear, cyto, cyto_fluid, cyto_solid, 0.0)
    assert unchanged.total_volume == pytest.approx(total)
    assert unchanged.fluid_fraction == pytest.approx(fluid / total)
    with pytest.raises(ValueError, match="volume_per_biomass"):
        biomass_volume_increment(1.0, 0.0, 0.25)
    with pytest.raises(ValueError, match="increment"):
        apply_biomass_volume(total, fluid, nuclear, cyto, cyto_fluid, cyto_solid, -1.0)


def test_typed_biosynthesis_volume_coefficient_round_trip(tmp_path):
    model = Model.from_yaml(Path(__file__).resolve().parents[1] / "examples/metabolism/model.yaml")
    tumor = model.get_cell_type("HCT116")
    uptake = [MichaelisMenten(substrate="glucose", max_rate=4.272, half_saturation=0.092)]
    synthesis = Biosynthesis(
        stoichiometry=[BiomassStoichiometry(substrate="glucose", coefficient=1.0)],
        maintenance=[MaintenanceDemand(substrate="glucose", rate=0.02)],
        requested_biomass_rate=1.0,
        volume_per_biomass_fmol=50.0,
    )
    tumor.configure(metabolism=Metabolism(uptake=uptake, biosynthesis=synthesis))
    path = tmp_path / "biomass_volume.yaml"
    path.write_text(model.to_yaml())
    loaded = Model.from_yaml(path).get_cell_type("HCT116").phenotype.metabolism
    assert loaded.biosynthesis == synthesis
    assert loaded.biosynthesis.volume_per_biomass_fmol == 50.0
    with pytest.raises(ValueError, match="volume_per_biomass_fmol"):
        Biosynthesis(
            stoichiometry=[BiomassStoichiometry(substrate="glucose", coefficient=1.0)],
            maintenance=[], requested_biomass_rate=1.0, volume_per_biomass_fmol=0.0)


EXAMPLE = ROOT / "examples/metabolism/model.yaml"


def biomass_volume_model(*, enabled=True, volume_per_biomass=50.0, max_time=0.0,
                         cycle_rate=0.0):
    model = read_model(EXAMPLE)
    model["overall"].update(max_time=max_time, dt_diffusion=0.25, dt_phenotype=0.25, dt_mechanics=0.25)
    model["save"]["full_data"]["interval"] = 0.25
    fields = model["microenvironment_setup"]["substrates"]
    fields.clear()
    fields.append({"name": "glucose", "units": "mM", "initial_condition": 1.0,
                   "physical_parameter_set": {"diffusion_coefficient": 0, "decay_rate": 0}})
    cell = model["cell_definitions"][0]
    cell["phenotype"]["cycle"] = {
        "code": 5, "phase_transition_rates": [
            {"start_index": 0, "end_index": 0, "fixed_duration": False, "value": cycle_rate}]}
    cell["phenotype"]["volume"] = {
        "total": 1200.0, "nuclear": 400.0, "fluid_fraction": 0.7,
        "fluid_change_rate": 0.0, "cytoplasmic_biomass_change_rate": 0.0,
        "nuclear_biomass_change_rate": 0.0, "calcification_rate": 0.0,
    }
    biosynthesis = {
        "stoichiometry": [{"substrate": "glucose", "coefficient": 1.0}],
        "maintenance": [],
        "requested_biomass_rate": 1.0,
    }
    if enabled:
        biosynthesis["volume_per_biomass_fmol"] = volume_per_biomass
    cell["phenotype"]["metabolism"] = {
        "uptake": [{"substrate": "glucose", "max_rate": 4.272, "half_saturation": 0.092}],
        "biosynthesis": biosynthesis,
    }
    return model


def simulate_biomass_volume(model, root, *flags):
    root.mkdir(parents=True)
    path = root / "model.yaml"
    write_model(model, path)
    frames = root / "frames"
    result = launch(ROOT / "project_gpu", path, "--run-dir", frames,
                    "--snapshots", "on", "--snapshot-format", "compact", *flags, timeout=120)
    assert result.returncode == 0, result.stderr + result.stdout
    initial = Snapshot(frames / "initial.json") if (frames / "initial.json").is_file() else None
    return initial, Snapshot(frames / "final.json")


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for biomass volume run")
def test_native_biomass_volume_matches_reference_and_feature_off(tmp_path):
    initial, final = simulate_biomass_volume(biomass_volume_model(), tmp_path / "enabled")
    total = float(initial.cell_column("total_volume")[0])
    fluid_fraction = float(initial.cell_column("fluid_fraction")[0])
    nuclear = float(initial.cell_column("nuclear_volume")[0])
    cyto = float(initial.cell_column("cytoplasmic_volume")[0])
    fluid = fluid_fraction * total
    nuclear_fluid = (nuclear / total) * fluid
    cyto_fluid = fluid - nuclear_fluid
    cyto_solid = cyto - cyto_fluid
    biomass = float(final.cell_column("biomass_produced")[0])
    increment = biomass_volume_increment(biomass, 50.0, 0.25)
    expected = apply_biomass_volume(
        total, fluid, nuclear, cyto, cyto_fluid, cyto_solid, increment)
    assert float(final.cell_column("total_volume")[0]) == pytest.approx(
        expected.total_volume, abs=1e-4)
    assert float(final.cell_column("nuclear_volume")[0]) == pytest.approx(
        expected.nuclear_volume, abs=1e-4)
    assert float(final.cell_column("cytoplasmic_volume")[0]) == pytest.approx(
        expected.cytoplasmic_volume, abs=1e-4)
    assert float(final.cell_column("fluid_fraction")[0]) == pytest.approx(
        expected.fluid_fraction, abs=2e-6)
    assert float(final.cell_column("radius")[0]) == pytest.approx(expected.radius, abs=2e-5)
    original_total, original_final = simulate_biomass_volume(
        biomass_volume_model(enabled=False), tmp_path / "off")
    assert float(original_final.cell_column("total_volume")[0]) == pytest.approx(
        float(original_total.cell_column("total_volume")[0]), abs=1e-5)
    assert float(original_final.cell_column("biomass_produced")[0]) == pytest.approx(
        biomass, abs=1e-5)
    model = biomass_volume_model()
    model["cell_definitions"][0]["phenotype"]["metabolism"]["biosynthesis"][
        "volume_per_biomass_fmol"] = 0.0
    with pytest.raises(AssertionError, match="volume_per_biomass_fmol"):
        simulate_biomass_volume(model, tmp_path / "bad")


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for biomass volume run")
def test_native_biomass_volume_division_splits_enlarged_volume(tmp_path):
    initial, final = simulate_biomass_volume(
        biomass_volume_model(cycle_rate=100.0), tmp_path / "division", "--capacity", "8")
    assert final.cell_count == 2
    start_total = float(initial.cell_column("total_volume")[0])
    increment = biomass_volume_increment(1.0, 50.0, 0.25)
    totals = final.cell_column("total_volume")
    np.testing.assert_allclose(totals, (start_total + increment) / 2.0, rtol=0, atol=1e-4)
    np.testing.assert_allclose(final.cell_column("fluid_fraction"), 0.7, rtol=0, atol=2e-6)
    assert float(np.sum(final.cell_column("nuclear_volume"))) == pytest.approx(
        float(initial.cell_column("nuclear_volume")[0]), abs=1e-4)


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for biomass volume run")
def test_native_biomass_volume_restart_preserves_volume_state(tmp_path):
    checkpoint = tmp_path / "volume.pc"
    model = biomass_volume_model(max_time=0.5)
    original, final_original = simulate_biomass_volume(
        model, tmp_path / "original",
        "--capacity", "8", "--checkpoint", checkpoint, "--checkpoint-interval", "0.1")
    resumed_initial, final_resumed = simulate_biomass_volume(
        model, tmp_path / "resumed",
        "--capacity", "8", "--resume", checkpoint)
    for name in ("total_volume", "nuclear_volume", "cytoplasmic_volume",
                 "fluid_fraction", "radius", "biomass_produced"):
        np.testing.assert_array_equal(final_original.cell_column(name),
                                      final_resumed.cell_column(name))
    np.testing.assert_array_equal(final_original.fields(), final_resumed.fields())
    assert float(final_original.cell_column("total_volume")[0]) > float(
        original.cell_column("total_volume")[0])
