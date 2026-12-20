"""Independent extracellular buffer equilibrium checks."""

import math

import pytest
from metabolism_checks.buffer import (
    BICARBONATE_PKA,
    HEPES_PKA,
    buffer_capacity,
    buffer_residual,
    equilibrium_ph,
)

COMPONENTS = (
    {"name": "HEPES", "kind": "closed", "pka": 7.3, "total_mM": 10.0, "co2_mM": 0.0},
    {"name": "CO2", "kind": "open_co2", "pka": 6.15, "total_mM": 0.0, "co2_mM": 1.2},
)
INITIAL_PH = 7.4
WATER_PKW = 13.62


def test_equilibrium_limits_capacity_and_acid_balance():
    assert equilibrium_ph(0.0, initial_ph=INITIAL_PH, water_p_kw=WATER_PKW,
                          components=COMPONENTS) == INITIAL_PH
    values = [equilibrium_ph(acid, initial_ph=INITIAL_PH, water_p_kw=WATER_PKW,
                             components=COMPONENTS) for acid in (0.5, 1.0, 5.0, 20.0)]
    assert all(0.0 < value < INITIAL_PH for value in values)
    assert values == sorted(values, reverse=True)
    for acid, ph in zip((0.5, 1.0, 5.0, 20.0), values):
        assert abs(buffer_residual(ph, acid, initial_ph=INITIAL_PH,
                                   water_p_kw=WATER_PKW, components=COMPONENTS)) < 1e-8
    # Closed HEPES capacity matches a finite difference of the acid balance.
    delta = 1e-5
    closed = [COMPONENTS[0]]
    beta = buffer_capacity(7.4, closed)
    slope = delta / (equilibrium_ph(delta, initial_ph=INITIAL_PH, water_p_kw=WATER_PKW,
                                    components=closed)
                     - equilibrium_ph(2 * delta, initial_ph=INITIAL_PH, water_p_kw=WATER_PKW,
                                      components=closed))
    assert beta == pytest.approx(slope, rel=1e-3)
    ratio = 10.0 ** (HEPES_PKA - 7.4)
    assert beta == pytest.approx(math.log(10) * 10.0 * ratio / (1.0 + ratio) ** 2, rel=1e-12)


def test_open_co2_hco3_equilibrium_and_lactate_independence():
    co2 = {"name": "CO2", "kind": "open_co2", "pka": BICARBONATE_PKA,
           "total_mM": 0.0, "co2_mM": 1.2}
    acid = 3.0
    ph = equilibrium_ph(acid, initial_ph=INITIAL_PH, water_p_kw=WATER_PKW, components=[co2])
    co2_consumed = 1.2 * (10.0 ** (INITIAL_PH - BICARBONATE_PKA)
                          - 10.0 ** (ph - BICARBONATE_PKA))
    h_change = 1000.0 * (10.0 ** (-ph) - 10.0 ** (-INITIAL_PH))
    oh_change = 1000.0 * (10.0 ** (ph - WATER_PKW) - 10.0 ** (INITIAL_PH - WATER_PKW))
    assert co2_consumed + h_change - oh_change == pytest.approx(acid, abs=1e-6)
    # The readout takes acid equivalents explicitly; lactate is not an input.
    assert "lactate" not in equilibrium_ph.__annotations__
    assert equilibrium_ph(acid, initial_ph=INITIAL_PH, water_p_kw=WATER_PKW,
                          components=[co2]) == ph


@pytest.mark.parametrize("acid", [-0.1, math.nan, math.inf, True, "1"])
def test_acid_input_must_be_finite_nonnegative(acid):
    with pytest.raises(ValueError, match="acid_equivalents_mM"):
        equilibrium_ph(acid, initial_ph=INITIAL_PH, water_p_kw=WATER_PKW, components=COMPONENTS)


def test_buffer_validation_rejects_unusable_inputs():
    base = {"name": "HEPES", "kind": "closed", "pka": 7.3, "total_mM": 10.0, "co2_mM": 0.0}
    cases = [
        ([], "At least one"),
        ([base] * 9, "At most eight"),
        ([base, dict(base)], "unique"),
        ([dict(base, total_mM=0)], "Closed buffer"),
        ([dict(base, co2_mM=1)], "Closed buffer"),
        ([dict(base, kind="open_co2", total_mM=0, co2_mM=0)], "Open CO2"),
        ([dict(base, kind="open_co2", total_mM=1, co2_mM=1)], "Open CO2"),
        ([dict(base, kind="buffer")], "Unknown buffer component"),
        ([dict(base, pka=15)], "pka"),
        ([dict(base, name=" ")], "name"),
    ]
    for components, message in cases:
        with pytest.raises(ValueError, match=message):
            equilibrium_ph(1.0, initial_ph=INITIAL_PH, water_p_kw=WATER_PKW,
                           components=components)
    with pytest.raises(ValueError, match="initial_ph"):
        equilibrium_ph(1.0, initial_ph=15, water_p_kw=WATER_PKW, components=[base])
    with pytest.raises(ValueError, match="water_p_kw"):
        equilibrium_ph(1.0, initial_ph=7.4, water_p_kw=0, components=[base])
