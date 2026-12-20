"""Independent fatty-acid uptake, storage and oxidation reference checks."""

import math

import numpy as np
import pytest
from physicell import (
    MembraneExchange,
    Metabolism,
    MichaelisMenten,
    Model,
    Oxidation,
    Snapshot,
)
from resident_cases import ROOT, launch, read_model, write_model

from examples.metabolism.fatty_acid_exchange import (
    fatty_acid_step,
    oxygen_coupled_fatty_acid_step,
)
from examples.metabolism.transport_step import membrane_step

EXAMPLE = ROOT / "examples/metabolism/model.yaml"


def base_kwargs(**overrides):
    kwargs = dict(cell_volume_um3=2494.0, medium_volume_um3=20000.0,
                  kin=83.4, kout=41.7, oxidation_max=2.0, oxidation_km=1.0,
                  product_yield=0.5, oxygen_per_fatty_acid=2.0, dt=0.25)
    kwargs.update(overrides)
    return kwargs


def test_storage_without_oxidation_conserves_fatty_acid_and_reverses():
    stored = fatty_acid_step(5.0, 0.0, **base_kwargs(oxidation_max=0.0))
    assert stored.net_uptake_fmol_per_min > 0
    assert stored.oxidation_fmol_per_min == 0.0
    assert stored.product_release_fmol_per_min == 0.0
    assert stored.oxygen_demand_fmol_per_min == 0.0
    initial = 5.0 * 20000.0 / 1000.0
    assert initial == pytest.approx(stored.external_mM * 20000.0 / 1000.0 + stored.internal_amount_fmol,
                                    rel=1e-7, abs=1e-8)
    released = fatty_acid_step(0.0, 5.0 * 2494.0 * 1e-3,
                               **base_kwargs(oxidation_max=0.0))
    assert released.net_uptake_fmol_per_min < 0
    assert released.external_mM > 0
    assert released.internal_amount_fmol < 5.0 * 2494.0 * 1e-3


def test_oxidation_product_and_oxygen_stoichiometry_and_budget():
    step = fatty_acid_step(5.0, 0.0, **base_kwargs(oxidation_max=2.0))
    assert step.oxidation_fmol_per_min > 0
    assert step.product_release_fmol_per_min == pytest.approx(
        step.oxidation_fmol_per_min * 0.5)
    assert step.oxygen_demand_fmol_per_min == pytest.approx(
        step.oxidation_fmol_per_min * 2.0)
    initial = 5.0 * 20000.0 / 1000.0
    final_external = step.external_mM * 20000.0 / 1000.0
    oxidized = step.oxidation_fmol_per_min * 0.25
    assert initial == pytest.approx(final_external + step.internal_amount_fmol + oxidized,
                                    rel=1e-7, abs=1e-8)
    storage_only = fatty_acid_step(5.0, 0.0, **base_kwargs(oxidation_max=0.0))
    assert step.internal_amount_fmol < storage_only.internal_amount_fmol


def test_membrane_equilibrium_and_directions_without_consumption():
    volume = 1000.0
    per = 1000.0 / 20000.0
    external, xs, fluxes, consumed = membrane_step(
        1.0, [1.0 * volume * 1e-3], [volume], kin=83.4, kout=83.4,
        uptake_max=[0.0], half_saturation=1.0, dt=0.25,
        concentration_per_fmol=per)
    assert external == pytest.approx(1.0, abs=1e-5)
    assert xs[0] == pytest.approx(1.0, abs=1e-5)
    assert fluxes[0] == pytest.approx(0.0, abs=1e-5)
    assert consumed[0] == 0.0
    _, _, inward, _ = membrane_step(
        5.0, [0.0], [volume], kin=83.4, kout=41.7, uptake_max=[1.0],
        half_saturation=1.0, dt=0.25, concentration_per_fmol=per)
    _, _, outward, _ = membrane_step(
        0.0, [10.0 * volume * 1e-3], [volume], kin=83.4, kout=41.7,
        uptake_max=[1.0], half_saturation=1.0, dt=0.25,
        concentration_per_fmol=per)
    assert inward[0] > 0
    assert outward[0] < 0


@pytest.mark.parametrize("name,value", [
    ("kin", 0), ("kout", -1), ("oxidation_max", math.nan),
    ("oxidation_km", 0), ("product_yield", -1),
    ("oxygen_per_fatty_acid", math.inf), ("cell_volume_um3", 0),
    ("medium_volume_um3", 0), ("dt", 0)])
def test_invalid_fatty_acid_inputs_are_rejected(name, value):
    kwargs = base_kwargs(**{name: value})
    with pytest.raises(ValueError):
        fatty_acid_step(1.0, 0.0, **kwargs)


def fatty_acid_model(external, internal):
    model = read_model(EXAMPLE)
    model["overall"].update(max_time=0, dt_diffusion=0.25, dt_phenotype=0.25, dt_mechanics=0.25)
    model["save"]["full_data"]["interval"] = 0.25
    fields = model["microenvironment_setup"]["substrates"]
    fields.append(dict(fields[0], name="palmitate", initial_condition=external))
    fields.append(dict(fields[0], name="lipid_product", initial_condition=0))
    cell = model["cell_definitions"][0]
    cell["phenotype"]["metabolism"] = {
        "uptake": [{"substrate": "palmitate", "max_rate": 2.0, "half_saturation": 1.0}],
        "membrane": [{"substrate": "palmitate", "kin": 83.4, "kout": 41.7,
                      "initial_concentration": internal}],
        "conversions": [{"substrate": "palmitate", "product": "lipid_product",
                         "yield_per_uptake": 0.5}],
    }
    return model


def simulate_fatty_acid(model, root):
    root.mkdir(parents=True)
    path = root / "model.yaml"
    write_model(model, path)
    frames = root / "frames"
    result = launch(ROOT / "project_gpu", path, "--run-dir", frames,
                    "--snapshots", "on", "--snapshot-format", "compact", timeout=120)
    assert result.returncode == 0, result.stderr + result.stdout
    return Snapshot(frames / "final.json")


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for fatty-acid run")
@pytest.mark.parametrize(("external", "internal", "sign"), [(5.0, 0.0, 1), (0.0, 5.0, -1)])
def test_native_fatty_acid_membrane_storage_and_conversion_match_reference(
        tmp_path, external, internal, sign):
    final = simulate_fatty_acid(fatty_acid_model(external, internal), tmp_path / "run")
    volume = float(final.cell_column("total_volume")[0])
    medium = float(final.mesh.voxel_volume)
    per = 1000.0 / medium
    step = fatty_acid_step(
        external, internal * volume * 1e-3, cell_volume_um3=volume, medium_volume_um3=medium,
        kin=83.4, kout=41.7, oxidation_max=2.0, oxidation_km=1.0,
        product_yield=0.5, oxygen_per_fatty_acid=2.0, dt=0.25)
    net = float(final.cell_column("metabolic_uptake_palmitate")[0])
    oxidized = float(final.cell_column("metabolic_consumption_palmitate")[0])
    product = float(final.cell_column("metabolic_release_lipid_product")[0])
    assert net == pytest.approx(step.net_uptake_fmol_per_min, abs=1e-5)
    assert np.sign(net) == sign
    assert oxidized == pytest.approx(step.oxidation_fmol_per_min, abs=1e-5)
    assert product == pytest.approx(step.product_release_fmol_per_min, abs=1e-5)
    assert step.oxygen_demand_fmol_per_min == pytest.approx(2.0 * step.oxidation_fmol_per_min)
    assert float(final.substrate("palmitate")[0]) == pytest.approx(step.external_mM, abs=1e-5)
    assert float(final.substrate("lipid_product")[0]) == pytest.approx(
        step.product_release_fmol_per_min * 0.25 * per, abs=1e-7)
    assert float(final.cell_column("intracellular_palmitate")[0]) == pytest.approx(
        step.internal_amount_fmol / (volume * 1e-3), abs=1e-5)
    initial = external * medium / 1000.0 + internal * volume * 1e-3
    final_fatty_acid = float(final.substrate("palmitate")[0]) * medium / 1000.0
    final_internal = float(final.cell_column("intracellular_palmitate")[0]) * volume * 1e-3
    oxidized_equiv = oxidized * 0.25
    assert initial == pytest.approx(final_fatty_acid + final_internal + oxidized_equiv,
                                    rel=1e-7, abs=1e-5)


def oxygen_kwargs(**overrides):
    kwargs = dict(cell_volume_um3=2494.0, medium_volume_um3=20000.0,
                  kin=83.4, kout=41.7, oxidation_max=2.0, oxidation_km=1.0,
                  product_yield=0.5, oxygen_per_fatty_acid=23.0, dt=0.25)
    kwargs.update(overrides)
    return kwargs


def test_oxygen_coupled_step_stores_when_oxygen_is_absent():
    step = oxygen_coupled_fatty_acid_step(
        5.0, 0.0, 0.0, 0.0, **oxygen_kwargs())
    assert step.oxidation_fmol_per_min == 0.0
    assert step.oxygen_used_fmol_per_min == 0.0
    assert step.product_release_fmol_per_min == 0.0
    assert step.oxygen_mM == 0.0
    assert step.internal_amount_fmol > 0
    initial = 5.0 * 20000.0 / 1000.0
    assert initial == pytest.approx(
        step.external_mM * 20000.0 / 1000.0 + step.internal_amount_fmol,
        rel=1e-7, abs=1e-8)


def test_oxygen_coupled_step_oxygen_limit_closes_fa_and_o2_budgets():
    initial_internal = 5.0 * 2494.0 * 1e-3
    step = oxygen_coupled_fatty_acid_step(
        0.0, 0.01, initial_internal, 0.0, **oxygen_kwargs(oxygen_per_fatty_acid=2.0))
    oxygen_amount = 0.01 * 20000.0 / 1000.0
    assert step.oxidation_fmol_per_min * 0.25 == pytest.approx(oxygen_amount / 2.0, rel=1e-7)
    assert step.oxygen_mM == pytest.approx(0.0, abs=1e-12)
    assert step.oxygen_used_fmol_per_min == pytest.approx(
        2.0 * step.oxidation_fmol_per_min)
    assert step.product_release_fmol_per_min == pytest.approx(
        0.5 * step.oxidation_fmol_per_min)
    oxidized = step.oxidation_fmol_per_min * 0.25
    assert initial_internal == pytest.approx(
        step.external_mM * 20000.0 / 1000.0 + step.internal_amount_fmol + oxidized,
        rel=1e-7, abs=1e-8)


def test_oxygen_coupled_step_intracellular_pool_limit_leaves_oxygen():
    initial_internal = 0.0005
    step = oxygen_coupled_fatty_acid_step(
        0.0, 0.2, initial_internal, 0.0,
        **oxygen_kwargs(oxidation_km=1e-5, oxygen_per_fatty_acid=2.0))
    assert step.oxygen_mM > 0.0
    assert step.product_mM > 0.0
    oxidized = step.oxidation_fmol_per_min * 0.25
    assert initial_internal == pytest.approx(
        step.external_mM * 20000.0 / 1000.0 + step.internal_amount_fmol + oxidized,
        rel=1e-7, abs=1e-8)


def test_oxygen_coupled_step_budgets_and_invalid_inputs():
    step = oxygen_coupled_fatty_acid_step(
        2.0, 0.2, 5.0 * 2494.0 * 1e-3, 0.0, **oxygen_kwargs(oxygen_per_fatty_acid=2.0))
    assert step.external_mM >= 0
    assert step.oxygen_mM >= 0
    assert step.product_mM >= 0
    assert step.product_mM == pytest.approx(step.product_release_fmol_per_min * 0.25 * 1000.0 / 20000.0)
    with pytest.raises(ValueError):
        oxygen_coupled_fatty_acid_step(1.0, 0.1, 0.0, 0.0,
                                       **oxygen_kwargs(oxygen_per_fatty_acid=0.0))
    with pytest.raises(ValueError):
        oxygen_coupled_fatty_acid_step(-1.0, 0.1, 0.0, 0.0, **oxygen_kwargs())
    with pytest.raises(ValueError):
        oxygen_coupled_fatty_acid_step(1.0, -0.1, 0.0, 0.0, **oxygen_kwargs())


def test_typed_oxidation_round_trip_and_validation(tmp_path):
    base = Model.from_yaml(EXAMPLE)
    tumor = base.get_cell_type("HCT116")
    synthesis = Oxidation(substrate="palmitate", oxygen="oxygen", product="lipid_product",
                          oxygen_per_substrate=2.0, product_per_substrate=0.5)
    with pytest.raises(ValueError, match="membrane exchange"):
        Metabolism(
            uptake=[MichaelisMenten(substrate="palmitate", max_rate=2.0, half_saturation=1.0)],
            oxidation=synthesis)
    metabolism = Metabolism(
        uptake=[MichaelisMenten(substrate="palmitate", max_rate=2.0, half_saturation=1.0)],
        membrane=[MembraneExchange(substrate="palmitate", kin=83.4, kout=41.7,
                                   initial_concentration=5.0)],
        oxidation=synthesis,
    )
    tumor.configure(metabolism=metabolism)
    path = tmp_path / "oxidation.yaml"
    path.write_text(base.to_yaml())
    loaded = Model.from_yaml(path).get_cell_type("HCT116").phenotype.metabolism
    assert loaded.oxidation == synthesis
    with pytest.raises(TypeError, match="Oxidation"):
        Metabolism(uptake=metabolism.uptake, membrane=metabolism.membrane, oxidation={})
    with pytest.raises(ValueError, match="different"):
        Oxidation(substrate="palmitate", oxygen="oxygen", product="oxygen",
                  oxygen_per_substrate=1, product_per_substrate=1)
    with pytest.raises(ValueError, match="oxygen_per_substrate"):
        Oxidation(substrate="palmitate", oxygen="oxygen", product="lipid_product",
                  oxygen_per_substrate=0, product_per_substrate=1)


def oxidation_model(external, oxygen, internal):
    model = read_model(EXAMPLE)
    model["overall"].update(max_time=0, dt_diffusion=0.25, dt_phenotype=0.25, dt_mechanics=0.25)
    model["save"]["full_data"]["interval"] = 0.25
    fields = model["microenvironment_setup"]["substrates"]
    fields[1]["initial_condition"] = oxygen
    fields.append(dict(fields[0], name="palmitate", initial_condition=external))
    fields.append(dict(fields[0], name="lipid_product", initial_condition=0))
    cell = model["cell_definitions"][0]
    cell["phenotype"]["metabolism"] = {
        "uptake": [{"substrate": "palmitate", "max_rate": 2.0, "half_saturation": 1.0}],
        "membrane": [{"substrate": "palmitate", "kin": 83.4, "kout": 41.7,
                      "initial_concentration": internal}],
        "oxidation": {"substrate": "palmitate", "oxygen": "oxygen", "product": "lipid_product",
                      "oxygen_per_substrate": 2.0, "product_per_substrate": 0.5},
    }
    return model


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for oxidation run")
@pytest.mark.parametrize("oxygen", [0.2, 0.01])
def test_native_oxygen_coupled_oxidation_matches_reference(tmp_path, oxygen):
    final = simulate_fatty_acid(oxidation_model(2.0, oxygen, 5.0), tmp_path / "run")
    volume = float(final.cell_column("total_volume")[0])
    medium = float(final.mesh.voxel_volume)
    step = oxygen_coupled_fatty_acid_step(
        2.0, oxygen, 5.0 * volume * 1e-3, 0.0,
        cell_volume_um3=volume, medium_volume_um3=medium,
        kin=83.4, kout=41.7, oxidation_max=2.0, oxidation_km=1.0,
        product_yield=0.5, oxygen_per_fatty_acid=2.0, dt=0.25)
    assert float(final.cell_column("metabolic_uptake_palmitate")[0]) == pytest.approx(
        step.net_uptake_fmol_per_min, abs=1e-5)
    assert float(final.cell_column("metabolic_consumption_palmitate")[0]) == pytest.approx(
        step.oxidation_fmol_per_min, abs=1e-5)
    assert float(final.cell_column("metabolic_release_lipid_product")[0]) == pytest.approx(
        step.product_release_fmol_per_min, abs=1e-5)
    assert float(final.substrate("palmitate")[0]) == pytest.approx(step.external_mM, abs=1e-5)
    assert float(final.substrate("oxygen")[0]) == pytest.approx(step.oxygen_mM, abs=1e-5)
    assert float(final.substrate("lipid_product")[0]) == pytest.approx(step.product_mM, abs=1e-7)
    assert float(final.cell_column("intracellular_palmitate")[0]) == pytest.approx(
        step.internal_amount_fmol / (volume * 1e-3), abs=5e-6)
    initial_fatty_acid = 2.0 * medium / 1000.0 + 5.0 * volume * 1e-3
    final_fa = float(final.substrate("palmitate")[0]) * medium / 1000.0
    final_internal = float(final.cell_column("intracellular_palmitate")[0]) * volume * 1e-3
    oxidized = step.oxidation_fmol_per_min * 0.25
    assert initial_fatty_acid == pytest.approx(final_fa + final_internal + oxidized,
                                                 rel=1e-7, abs=1e-4)
    assert initial_fatty_acid > 0
    assert step.oxygen_used_fmol_per_min * 0.25 == pytest.approx(
        (oxygen * medium / 1000.0 - step.oxygen_mM * medium / 1000.0), rel=1e-6, abs=1e-7)
