"""Conserved stoichiometric biosynthesis demand with maintenance and limits."""

import math

import pytest

from examples.metabolism.biosynthesis import (
    BiomassStoichiometry,
    BiosynthesisModel,
    MaintenanceDemand,
    allocate_biomass,
    budget_residuals,
)


def synthetic_model(requested=5.0):
    return BiosynthesisModel(
        stoichiometry=[
            BiomassStoichiometry(substrate="glucose", coefficient=2.0),
            BiomassStoichiometry(substrate="glutamine", coefficient=1.0),
        ],
        maintenance=[
            MaintenanceDemand(substrate="glucose", rate=0.5),
            MaintenanceDemand(substrate="glutamine", rate=0.2),
        ],
        requested_biomass_rate=requested,
    )


def test_actual_limiting_substrate_and_exact_substrate_budget():
    allocation = allocate_biomass(synthetic_model(), {"glucose": 10.0, "glutamine": 4.7})
    assert allocation.maintenance_satisfied
    assert allocation.maintenance_consumed == {"glucose": 0.5, "glutamine": 0.2}
    assert allocation.biomass_produced == pytest.approx(4.5)
    assert allocation.limiting_substrates == ("glutamine",)
    assert allocation.biomass_consumed == {"glucose": 9.0, "glutamine": 4.5}
    assert allocation.leftover == {"glucose": 0.5, "glutamine": 0.0}
    assert max(map(abs, budget_residuals(allocation).values())) < 1e-12


def test_requested_rate_is_upper_bound_and_excess_is_left_unused():
    allocation = allocate_biomass(synthetic_model(5.0), {"glucose": 20.0, "glutamine": 20.0})
    assert allocation.biomass_produced == pytest.approx(5.0)
    assert allocation.limiting_substrates == ()
    assert allocation.biomass_consumed == {"glucose": 10.0, "glutamine": 5.0}
    assert allocation.leftover == {"glucose": 9.5, "glutamine": 14.8}
    assert max(map(abs, budget_residuals(allocation).values())) < 1e-12


def test_maintenance_priority_and_shortfall_blocks_growth():
    allocation = allocate_biomass(synthetic_model(), {"glucose": 0.3, "glutamine": 4.0})
    assert not allocation.maintenance_satisfied
    assert allocation.maintenance_consumed == {"glucose": 0.3, "glutamine": 0.2}
    assert allocation.maintenance_shortfall == {"glucose": 0.2, "glutamine": 0.0}
    assert allocation.biomass_produced == 0.0
    assert allocation.biomass_consumed == {"glucose": 0.0, "glutamine": 0.0}
    assert allocation.leftover == {"glucose": 0.0, "glutamine": 3.8}
    assert allocation.limiting_substrates == ()
    assert max(map(abs, budget_residuals(allocation).values())) < 1e-12


def test_zero_requested_growth_still_pays_maintenance():
    allocation = allocate_biomass(synthetic_model(0.0), {"glucose": 2.0, "glutamine": 2.0})
    assert allocation.maintenance_satisfied
    assert allocation.biomass_produced == 0.0
    assert allocation.limiting_substrates == ()
    assert allocation.leftover == {"glucose": 1.5, "glutamine": 1.8}
    assert max(map(abs, budget_residuals(allocation).values())) < 1e-12


def test_tied_precursors_are_all_reported_as_limiting():
    model = BiosynthesisModel(
        stoichiometry=[
            BiomassStoichiometry(substrate="glucose", coefficient=1.0),
            BiomassStoichiometry(substrate="glutamine", coefficient=2.0),
        ],
        requested_biomass_rate=10.0,
    )
    allocation = allocate_biomass(model, {"glucose": 3.0, "glutamine": 6.0})
    assert allocation.biomass_produced == pytest.approx(3.0)
    assert allocation.limiting_substrates == ("glucose", "glutamine")
    assert max(map(abs, budget_residuals(allocation).values())) < 1e-12


def test_repeated_closed_well_preserves_total_substrate_budget():
    model = BiosynthesisModel(
        stoichiometry=[
            BiomassStoichiometry(substrate="glucose", coefficient=1.0),
            BiomassStoichiometry(substrate="glutamine", coefficient=0.5),
        ],
        maintenance=[MaintenanceDemand(substrate="glucose", rate=0.1)],
        requested_biomass_rate=2.0,
    )
    pool = {"glucose": 6.0, "glutamine": 2.0}
    initial = dict(pool)
    total_maintenance = {"glucose": 0.0, "glutamine": 0.0}
    total_biomass = {"glucose": 0.0, "glutamine": 0.0}
    total_biomass_produced = 0.0
    for _ in range(5):
        allocation = allocate_biomass(model, pool)
        for name in pool:
            pool[name] -= allocation.maintenance_consumed[name] + allocation.biomass_consumed[name]
            total_maintenance[name] += allocation.maintenance_consumed[name]
            total_biomass[name] += allocation.biomass_consumed[name]
        total_biomass_produced += allocation.biomass_produced
        assert max(map(abs, budget_residuals(allocation).values())) < 1e-12
    assert total_biomass_produced > 0
    assert sum(total_biomass.values()) > 0
    for name in pool:
        assert initial[name] - pool[name] == pytest.approx(
            total_maintenance[name] + total_biomass[name], abs=1e-12)


@pytest.mark.parametrize("coefficient", [0, -1, math.inf, math.nan, True, "1"])
def test_invalid_stoichiometry_coefficients_are_rejected(coefficient):
    with pytest.raises(ValueError, match="coefficient"):
        BiomassStoichiometry(substrate="glucose", coefficient=coefficient)


@pytest.mark.parametrize("rate", [-1, math.inf, math.nan, True, "1"])
def test_invalid_maintenance_rates_are_rejected(rate):
    with pytest.raises(ValueError, match="rate"):
        MaintenanceDemand(substrate="glucose", rate=rate)


def test_model_validation_and_missing_supply_are_rejected():
    component = BiomassStoichiometry(substrate="glucose", coefficient=1.0)
    with pytest.raises(ValueError, match="At least one"):
        BiosynthesisModel(stoichiometry=[])
    with pytest.raises(ValueError, match="unique"):
        BiosynthesisModel(stoichiometry=[component, component])
    with pytest.raises(ValueError, match="unique"):
        BiosynthesisModel(
            stoichiometry=[component],
            maintenance=[MaintenanceDemand(substrate="glucose", rate=0.1),
                         MaintenanceDemand(substrate="glucose", rate=0.2)])
    with pytest.raises(ValueError, match="requested_biomass_rate"):
        BiosynthesisModel(stoichiometry=[component], requested_biomass_rate=-1)
    with pytest.raises(TypeError, match="BiomassStoichiometry"):
        BiosynthesisModel(stoichiometry=[{"substrate": "glucose", "coefficient": 1}])
    with pytest.raises(ValueError, match="substrate name"):
        BiomassStoichiometry(substrate=" ", coefficient=1)
    model = BiosynthesisModel(stoichiometry=[component])
    with pytest.raises(ValueError, match="Missing available"):
        allocate_biomass(model, {})
    with pytest.raises(ValueError, match="available_rates"):
        allocate_biomass(model, {"glucose": -1})
    with pytest.raises(ValueError, match="available_rates"):
        allocate_biomass(model, {"glucose": math.nan})
    with pytest.raises(TypeError, match="mapping"):
        allocate_biomass(model, [("glucose", 1)])
