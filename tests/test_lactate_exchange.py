"""Independent reversible lactate exchange and oxidation reference checks."""

import math

import pytest
from metabolism_checks.lactate_exchange import lactate_step, membrane_step


def test_membrane_equilibrium_and_direction():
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

    # Higher outside drives net import; higher inside drives net export.
    _, _, inward, _ = membrane_step(
        5.0, [0.0], [volume], kin=83.4, kout=41.7, uptake_max=[1.0],
        half_saturation=1.0, dt=0.25, concentration_per_fmol=per)
    _, _, outward, _ = membrane_step(
        0.0, [10.0 * volume * 1e-3], [volume], kin=83.4, kout=41.7,
        uptake_max=[1.0], half_saturation=1.0, dt=0.25,
        concentration_per_fmol=per)
    assert inward[0] > 0
    assert outward[0] < 0


def test_lactate_step_conserves_transport_and_oxidation_budget():
    kwargs = dict(cell_volume_um3=2494.0, medium_volume_um3=20000.0,
                  kin=83.4, kout=41.7, uptake_max=2.0, half_saturation=1.0,
                  oxidation_yield=0.5, dt=0.25)
    initial_external = 5.0
    initial_internal = 0.0
    step = lactate_step(initial_external, initial_internal, **kwargs)
    initial_lactate = initial_external * 20000.0 / 1000.0
    final_external = step.external_mM * 20000.0 / 1000.0
    oxidized_lactate_equiv = step.oxidized_release_fmol_per_min * kwargs["dt"] / kwargs["oxidation_yield"]
    assert step.net_uptake_fmol_per_min > 0
    assert step.consumption_fmol_per_min > 0
    assert initial_lactate == pytest.approx(
        final_external + step.internal_amount_fmol + oxidized_lactate_equiv, abs=1e-8)
    assert step.oxidized_release_fmol_per_min == pytest.approx(
        0.5 * step.consumption_fmol_per_min)


def test_lactate_export_and_glycolytic_release_add_without_hidden_sink():
    kwargs = dict(cell_volume_um3=2494.0, medium_volume_um3=20000.0,
                  kin=83.4, kout=41.7, uptake_max=2.0, half_saturation=1.0,
                  oxidation_yield=0.5, dt=0.25)
    step = lactate_step(0.0, 5.0 * 2494.0 * 1e-3, glycolytic_release_fmol_per_min=1.0, **kwargs)
    assert step.net_uptake_fmol_per_min < 0  # net membrane export
    assert step.external_mM > 0
    assert step.consumption_fmol_per_min > 0
    initial_lactate = 5.0 * 2494.0 * 1e-3
    release = 1.0 * kwargs["dt"]
    oxidized_equiv = step.oxidized_release_fmol_per_min * kwargs["dt"] / kwargs["oxidation_yield"]
    final_external = step.external_mM * 20000.0 / 1000.0
    assert initial_lactate + release == pytest.approx(
        final_external + step.internal_amount_fmol + oxidized_equiv, abs=1e-8)


@pytest.mark.parametrize("name,value", [
    ("kin", 0), ("kout", -1), ("uptake", math.nan), ("volume", 0)])
def test_invalid_lactate_inputs_are_rejected(name, value):
    kwargs = dict(cell_volume_um3=2494.0, medium_volume_um3=20000.0,
                  kin=83.4, kout=41.7, uptake_max=2.0, half_saturation=1.0,
                  oxidation_yield=0.5, dt=0.25)
    if name in {"kin", "kout"}:
        kwargs[name] = value
    elif name == "uptake":
        kwargs["uptake_max"] = value
    else:
        kwargs["cell_volume_um3"] = value
    with pytest.raises(ValueError):
        lactate_step(1.0, 0.0, **kwargs)
