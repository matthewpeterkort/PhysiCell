"""Joint glucose -> biomass -> volume -> demand -> shared-medium checks."""


import pytest
from metabolism_checks.volume_feedback import (
    FeedbackParameters,
    mass_budget,
    simulate_volume_feedback,
)


def params(**overrides):
    values = dict(requested_biomass_rate=5.0, volume_per_biomass_fmol=500.0)
    values.update(overrides)
    return FeedbackParameters(**values)


def test_reference_return_link_and_budget_without_double_allocation():
    enabled = simulate_volume_feedback(params(), 0.25, 8)
    disabled = simulate_volume_feedback(params(volume_feedback=False), 0.25, 8)
    readout_only = simulate_volume_feedback(params(biosynthesis_enabled=False), 0.25, 8)
    for row in enabled:
        for i in range(2):
            assert row["consumption_fmol_per_cell_min"][i] == pytest.approx(
                row["biomass_produced"][i] * 1.0 + row["unallocated_glucose"][i], abs=1e-12)
    assert enabled[-1]["total_volume_um3"][0] > disabled[-1]["total_volume_um3"][0] + 500.0
    assert enabled[-1]["consumption_fmol_per_cell_min"][0] > disabled[-1]["consumption_fmol_per_cell_min"][0] + 0.05
    assert enabled[-1]["biomass_produced"][0] > disabled[-1]["biomass_produced"][0] + 0.05
    assert enabled[-1]["glucose_mM"] < disabled[-1]["glucose_mM"] - 0.01
    # With volume coupling disabled, biosynthesis is a readout only: glucose,
    # uptake, consumption and pool are identical when it is enabled or absent.
    for left, right in zip(disabled, readout_only):
        assert left["glucose_mM"] == pytest.approx(right["glucose_mM"], abs=1e-12)
        assert left["uptake_fmol_per_cell_min"] == pytest.approx(right["uptake_fmol_per_cell_min"], abs=1e-12)
        assert left["consumption_fmol_per_cell_min"] == pytest.approx(
            right["consumption_fmol_per_cell_min"], abs=1e-12)
        assert left["intracellular_glucose_mM"] == pytest.approx(
            right["intracellular_glucose_mM"], abs=1e-12)
    budget = mass_budget(enabled, params(), 0.25)
    assert abs(budget["mass_residual_fmol"]) < 1e-6
    assert abs(budget["field_exchange_residual_fmol"]) < 1e-6
    assert budget["cumulative_consumption_fmol"] == pytest.approx(
        sum(sum(row["biomass_produced"]) + sum(row["unallocated_glucose"])
            for row in enabled) * 0.25, abs=1e-9)


def test_reference_allocation_includes_maintenance_once():
    parameters = params(maintenance_glucose_rate=0.1, requested_biomass_rate=1.0)
    rows = simulate_volume_feedback(parameters, 0.25, 8)
    for row in rows:
        for i in range(2):
            assert row["consumption_fmol_per_cell_min"][i] == pytest.approx(
                0.1 * row["maintenance_satisfied"][i]
                + row["biomass_produced"][i] * 1.0 + row["unallocated_glucose"][i],
                abs=1e-10)
