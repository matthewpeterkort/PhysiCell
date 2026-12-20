"""Check accounting without prescribing exchange rates."""

from examples.metabolism.respiration import stoichiometric_bound


def test_oxygen_budget_uses_caller_inputs():
    budget = stoichiometric_bound(10, 12, 30)
    assert budget["residual_glucose_for_oxidation"] == 4
    assert budget["o2_for_residual_glucose_if_fully_oxidized"] == 24
    assert budget["o2_gap_fmol_cell_h"] == 6
    assert stoichiometric_bound(10, 12, 24)["o2_gap_fmol_cell_h"] == 0
