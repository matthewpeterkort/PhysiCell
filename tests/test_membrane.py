"""Checks for the optional HCT116 membrane-exchange example."""

import pytest

scipy = pytest.importorskip("scipy")

from examples.metabolism.membrane import (  # noqa: E402
    HELD_OUT_POINT,
    MEASURED_4H_MM,
    direct_remaining,
    fit_membrane,
    membrane_remaining,
)


def test_s8_exchange_uses_surface_scaled_mass_transfer_coefficients():
    from examples.metabolism.membrane import (
        CELL_VOLUME_UM3,
        membrane_flux,
        membrane_remaining,
        membrane_remaining_s8,
    )

    kin = 83.4
    kout = 41.7
    expected = 1e-3 * CELL_VOLUME_UM3 ** (2.0 / 3.0) * (kin * 0.5 - kout * 0.25)
    assert membrane_flux(0.5, 0.25, kin, kout) == pytest.approx(expected, rel=1e-12)
    rate = 7.8493
    converted = rate * CELL_VOLUME_UM3 ** (1.0 / 3.0)
    assert membrane_remaining(0.5, 5.4, 0.092, rate) == pytest.approx(
        membrane_remaining_s8(0.5, 5.4, 0.092, converted, converted), rel=1e-10)


def test_direct_curve_matches_documented_four_hour_check():
    assert direct_remaining(0.10) == pytest.approx(0.00037, abs=1e-5)
    assert direct_remaining(0.50) == pytest.approx(0.06798, abs=1e-5)
    assert direct_remaining(1.32) == pytest.approx(0.75571, abs=1e-5)


def test_membrane_fit_reduces_but_does_not_resolve_low_supply_residual():
    maximum, membrane_rate, cost = fit_membrane()
    assert cost < 1e-12
    assert maximum == pytest.approx(5.33225, rel=1e-4)
    assert membrane_rate == pytest.approx(7.8493, rel=1e-3)
    prediction = membrane_remaining(HELD_OUT_POINT, maximum, 0.092, membrane_rate)
    assert prediction == pytest.approx(0.04026, rel=1e-3)
    assert prediction < MEASURED_4H_MM[HELD_OUT_POINT]


def test_layered_s1_geometry_protocol_and_conservation():
    from examples.metabolism.mao_2018_layered import (
        LAYER_COUNT,
        LAYER_VOLUME_PL,
        WELL_DEPTH_UM,
        WELL_VOLUME_UL,
        layered_remaining,
    )

    assert LAYER_COUNT == 40
    assert LAYER_VOLUME_PL == pytest.approx(5e6, rel=1e-9)
    assert LAYER_VOLUME_PL / 1e6 == pytest.approx(5.0, rel=1e-9)
    assert WELL_DEPTH_UM == pytest.approx(6560.0)
    assert LAYER_VOLUME_PL * LAYER_COUNT / 1e6 == pytest.approx(WELL_VOLUME_UL)
    assert layered_remaining(1.0, maximum=0.0) == pytest.approx(1.0, abs=1e-6)


def test_layered_reproduces_high_endpoints_but_not_low_supply():
    from examples.metabolism.mao_2018_layered import (
        LOW_SUPPLY_4H_MM,
        LOW_SUPPLY_4H_SD_MM,
        MONOLAYER_KM_MM,
        MONOLAYER_MAX,
        fit_layered,
        layered_remaining,
    )

    assert layered_remaining(0.50, MONOLAYER_MAX, MONOLAYER_KM_MM) == pytest.approx(0.2226, abs=2e-3)
    assert layered_remaining(1.32, MONOLAYER_MAX, MONOLAYER_KM_MM) == pytest.approx(0.7796, abs=2e-3)
    low = layered_remaining(0.10, MONOLAYER_MAX, MONOLAYER_KM_MM)
    assert low == pytest.approx(0.04113, abs=1e-3)
    assert low < LOW_SUPPLY_4H_MM - 3 * LOW_SUPPLY_4H_SD_MM
    fits = fit_layered("bulk")
    assert fits["direct"]["cost"] < 1e-12
    assert fits["direct"]["held_out_prediction"] == pytest.approx(0.04040, abs=1e-3)
    # Replay the original Phoenix forecast independently of optimizer termination.
    frozen = layered_remaining(0.10, 5.1966727837839, MONOLAYER_KM_MM, 152.7473462689985)
    assert frozen == pytest.approx(0.04256, abs=1e-5)
    # Judge a refit by its error on the two calibration endpoints.
    assert fits["membrane"]["cost"] <= 4.919220823204392e-5
    assert fits["membrane"]["held_out_prediction"] < LOW_SUPPLY_4H_MM - 3 * LOW_SUPPLY_4H_SD_MM


def test_top_layer_reading_does_not_match_high_endpoints():
    from examples.metabolism.mao_2018_layered import (
        MONOLAYER_KM_MM,
        MONOLAYER_MAX,
        layered_remaining,
    )

    assert layered_remaining(0.50, MONOLAYER_MAX, MONOLAYER_KM_MM, observable="top") == pytest.approx(
        0.3323, abs=2e-3)
    assert layered_remaining(1.32, MONOLAYER_MAX, MONOLAYER_KM_MM, observable="top") == pytest.approx(
        1.0391, abs=2e-3)
