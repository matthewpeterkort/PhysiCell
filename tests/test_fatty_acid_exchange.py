"""Independent fatty-acid uptake, storage and oxidation reference checks."""

import math

import pytest
from metabolism_checks.fatty_acid_exchange import (
    fatty_acid_step,
    oxygen_coupled_fatty_acid_step,
)
from metabolism_checks.transport_step import membrane_step
from physicell import (
    MembraneExchange,
    Metabolism,
    MichaelisMenten,
    Model,
    Oxidation,
)
from resident_cases import ROOT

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
