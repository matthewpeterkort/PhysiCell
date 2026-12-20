"""Checks for well-mixed assay volume and sampling bookkeeping."""

import pytest

from examples.metabolism.assay_volume import (
    amount_to_concentration,
    concentration_to_amount,
    evaporation_concentration,
    partial_refresh,
    remove_sample,
    replace_sample,
    serial_sample_series,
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
    series = serial_sample_series(0.1, 200.0, 5.0, 3)
    assert len(series) == 4 and series[-1]["amount_nmol"] == pytest.approx(18.5)


def test_partial_refresh_and_evaporation():
    amount, volume = partial_refresh(100.0, 200.0, 0.5, 0.0)
    assert amount == pytest.approx(50.0)
    assert volume == pytest.approx(200.0)
    assert evaporation_concentration(20.0, 200.0, 160.0) == pytest.approx(0.125)
    with pytest.raises(ValueError, match="removed fraction"):
        partial_refresh(100.0, 200.0, 1.1)
    with pytest.raises(ValueError, match="remaining volume"):
        evaporation_concentration(20.0, 200.0, 0.0)
