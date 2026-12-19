"""Checks for well-mixed assay volume and sampling bookkeeping."""

import pytest

from examples.metabolism.assay_volume import (
    amount_to_concentration,
    blondeel_excess_for_water_loss,
    blondeel_storage_bound,
    blondeel_volume_bound,
    concentration_to_amount,
    evaporation_concentration,
    mao_serial_sampling_bounds,
    partial_refresh,
    remove_sample,
    replace_sample,
)


def test_amount_concentration_conversion_and_sampling():
    assert concentration_to_amount(0.1, 200.0) == pytest.approx(20.0)
    assert amount_to_concentration(20.0, 200.0) == pytest.approx(0.1)
    amount, volume = remove_sample(20.0, 200.0, 5.0)
    assert amount == pytest.approx(19.5)
    assert volume == pytest.approx(195.0)
    assert amount / volume == pytest.approx(0.1)
    replaced, volume = replace_sample(20.0, 200.0, 5.0, 0.0)
    assert replaced == pytest.approx(19.5)
    assert volume == pytest.approx(200.0)
    assert replaced / volume == pytest.approx(0.0975)


def test_partial_refresh_and_evaporation():
    amount, volume = partial_refresh(100.0, 200.0, 0.5, 0.0)
    assert amount == pytest.approx(50.0)
    assert volume == pytest.approx(200.0)
    assert evaporation_concentration(20.0, 200.0, 160.0) == pytest.approx(0.125)


def test_mao_sampling_bounds_do_not_explain_low_supply_residual():
    bounds = mao_serial_sampling_bounds()
    assert bounds["remove_only_final_concentration_mM"] == pytest.approx(0.1)
    assert bounds["replace_zero_final_concentration_mM"] == pytest.approx(0.09269, abs=1e-4)
    assert bounds["max_zero_fresh_fractional_change"] == pytest.approx(-0.0731, abs=1e-4)
    assert "cannot explain" in bounds["note"]


def test_blondeel_water_loss_bound_and_sensitivity():
    bound = blondeel_volume_bound()
    assert bound["required_water_loss_fraction_days4_11"] == pytest.approx(0.20387, abs=1e-4)
    assert bound["required_volume_loss_uL_from_200"] == pytest.approx(40.77, abs=0.05)
    assert bound["required_mean_daily_volume_loss_fraction"] == pytest.approx(0.029124, abs=1e-5)
    assert bound["required_mean_daily_volume_loss_uL_from_200"] == pytest.approx(5.825, abs=0.02)
    assert bound["required_proportional_daily_loss_fraction"] == pytest.approx(0.032045, abs=1e-5)
    assert bound["required_first_day_proportional_volume_loss_uL_from_200"] == pytest.approx(6.409, abs=0.02)
    assert bound["fixed_volume_excess_lactate_nmol"] == pytest.approx(1950.0)
    assert bound["excess_lactate_nmol_at_required_loss"] == pytest.approx(0.0)
    fixed = blondeel_excess_for_water_loss(0.0)
    assert fixed["excess_lactate_nmol"] == pytest.approx(1950.0)
    closed = blondeel_excess_for_water_loss(bound["required_water_loss_fraction_days4_11"])
    assert closed["excess_lactate_nmol"] == pytest.approx(0.0, abs=1e-6)


def test_blondeel_storage_bound_is_implausibly_large_at_typical_size():
    bound = blondeel_storage_bound(500.0)
    assert bound["spheroid_volume_nL"] == pytest.approx(65.45, abs=0.1)
    assert bound["glucose_equiv_nmol"] == pytest.approx(975.0)
    assert bound["required_storage_mM_per_spheroid_volume"] == pytest.approx(14897.0, rel=1e-3)
    assert bound["glucose_equiv_mass_ug"] == pytest.approx(175.5, abs=0.2)
    assert bound["mass_fraction_of_spheroid"] == pytest.approx(2.68, abs=0.02)
    larger = blondeel_storage_bound(1000.0)
    assert larger["required_storage_mM_per_spheroid_volume"] == pytest.approx(1862.0, rel=1e-3)
    assert larger["mass_fraction_of_spheroid"] == pytest.approx(0.335, abs=0.01)
