"""Checks for reversible membrane exchange."""

import pytest

pytest.importorskip("scipy")

from examples.metabolism.membrane import membrane_flux, membrane_remaining_s8  # noqa: E402


def test_s8_exchange_uses_surface_scaled_mass_transfer_coefficients():
    volume = 1200.0
    kin, kout = 83.4, 41.7
    expected = 1e-3 * volume ** (2.0 / 3.0) * (kin * 0.5 - kout * 0.25)
    assert membrane_flux(0.5, 0.25, kin, kout, volume) == pytest.approx(expected, rel=1e-12)
    # With zero consumption the reversible exchange conserves total amount.
    medium = 10.0
    equilibrium = membrane_remaining_s8(
        1.0, 0.0, 0.5, kin, kout,
        volume_um3=volume, medium_fmol_per_mM=medium, time=1e5)
    expected_equilibrium = 1.0 * medium / (medium + volume * 1e-3 * kin / kout)
    assert equilibrium == pytest.approx(expected_equilibrium, rel=1e-4)
