"""Synthetic checks for explicit ATP production-rate accounting."""

import pytest

from examples.metabolism.respiration import atp_production_rate, stoichiometric_bound


def test_atp_production_rate_partitions_oxygen_and_glycolysis_explicitly():
    rate = atp_production_rate(
        12.0, 20.0, p_to_o2=5.45, leak_weight=0.1,
        atp_linked_fraction=0.7, leak_fraction=0.2, glycolytic_atp_per_lactate=1.0)
    assert rate["oxygen_atp_linked_fmol_cell_min"] == pytest.approx(8.4)
    assert rate["oxygen_leak_fmol_cell_min"] == pytest.approx(2.4)
    assert rate["oxygen_unassigned_fmol_cell_min"] == pytest.approx(1.2)
    assert rate["atp_oxidative_fmol_cell_min"] == pytest.approx(5.45 * (8.4 + 0.1 * 2.4))
    assert rate["atp_glycolytic_fmol_cell_min"] == pytest.approx(20.0)
    assert rate["atp_total_fmol_cell_min"] == pytest.approx(
        rate["atp_oxidative_fmol_cell_min"] + rate["atp_glycolytic_fmol_cell_min"])
    zero = atp_production_rate(0, 0, p_to_o2=5.45, leak_weight=0.1,
                               atp_linked_fraction=0.7, leak_fraction=0.2,
                               glycolytic_atp_per_lactate=1.0)
    assert zero["atp_total_fmol_cell_min"] == 0
    with pytest.raises(ValueError, match="sum above one"):
        atp_production_rate(1, 1, p_to_o2=5.45, leak_weight=0.1,
                            atp_linked_fraction=0.8, leak_fraction=0.3,
                            glycolytic_atp_per_lactate=1)
    with pytest.raises(ValueError, match="nonnegative"):
        atp_production_rate(-1, 1, p_to_o2=5.45, leak_weight=0.1,
                            atp_linked_fraction=0.7, leak_fraction=0.2,
                            glycolytic_atp_per_lactate=1)


def test_oxygen_budget_uses_caller_inputs():
    budget = stoichiometric_bound(10, 12, 30)
    assert budget["residual_glucose_for_oxidation"] == 4
    assert budget["o2_for_residual_glucose_if_fully_oxidized"] == 24
    assert budget["o2_gap_fmol_cell_h"] == 6
    assert stoichiometric_bound(10, 12, 24)["o2_gap_fmol_cell_h"] == 0
