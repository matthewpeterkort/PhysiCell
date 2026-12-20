"""Conserved carbon-entry network for anaplerosis and stored carbon."""

import math

import pytest
from metabolism_checks.carbon_entry import (
    CarbonNetwork,
    allocate_carbon_entry,
    anaplerosis_storage_network,
    carbon_entry_step,
)
from metabolism_checks.carbon_entry import CarbonReaction as RefReaction
from metabolism_checks.carbon_entry import CarbonSpecies as RefSpecies


def test_network_validates_carbon_balance_and_structure():
    species = {"glucose": RefSpecies("glucose", 6),
               "stored": RefSpecies("stored", 1)}
    with pytest.raises(ValueError, match="conserve carbon"):
        CarbonNetwork(species, [RefReaction("bad", {"glucose": 1}, {"stored": 5})])
    with pytest.raises(ValueError, match="same species"):
        RefReaction("cycle", {"glucose": 1}, {"glucose": 1})
    with pytest.raises(ValueError, match="positive"):
        RefSpecies("bad", 0)
    with pytest.raises(TypeError, match="CarbonSpecies"):
        CarbonNetwork({"glucose": object()}, [RefReaction("x", {"glucose": 1}, {"stored": 6})])


def test_ordered_carbon_entry_cascade_preserves_species_and_carbon_budget():
    network = anaplerosis_storage_network()
    result = allocate_carbon_entry(
        network,
        {"glutamine": 4.0, "glutamate": 1.0, "pyruvate": 3.0, "co2": 2.0, "glucose": 2.0},
        {"glutaminolysis": 3.0, "glutamate_entry": 2.0,
         "pyruvate_carboxylase": 5.0, "carbon_storage": 1.5},
    )
    assert result.reaction_rates == {
        "glutaminolysis": 3.0,
        "glutamate_entry": 2.0,
        "pyruvate_carboxylase": 2.0,
        "carbon_storage": 1.5,
    }
    assert result.leftover["glutamine"] == pytest.approx(1.0)
    assert result.leftover["glutamate"] == pytest.approx(2.0)  # 1 initial + 3 made - 2 used
    assert result.leftover["alpha_ketoglutarate"] == pytest.approx(2.0)
    assert result.leftover["co2"] == pytest.approx(0.0)
    assert result.leftover["oxaloacetate"] == pytest.approx(2.0)
    assert result.leftover["stored_carbon"] == pytest.approx(9.0)
    assert result.initial_carbon_fmol == pytest.approx(result.final_carbon_fmol)
    for name in network.species:
        assert result.leftover[name] == pytest.approx(
            result.produced[name] - result.consumed[name] + ({"glutamine": 4.0, "glutamate": 1.0,
                                                              "pyruvate": 3.0, "co2": 2.0,
                                                              "glucose": 2.0}.get(name, 0.0)))


def test_unmet_request_and_zero_supply_are_explicit():
    network = anaplerosis_storage_network()
    result = allocate_carbon_entry(
        network,
        {"glutamine": 1.0, "pyruvate": 0.5, "co2": 0.0},
        {"glutaminolysis": 2.0, "glutamate_entry": 2.0,
         "pyruvate_carboxylase": 1.0, "carbon_storage": 1.0},
    )
    assert result.reaction_rates["glutaminolysis"] == pytest.approx(1.0)
    assert result.reaction_rates["glutamate_entry"] == pytest.approx(1.0)
    assert result.reaction_rates["pyruvate_carboxylase"] == 0.0
    assert result.reaction_rates["carbon_storage"] == 0.0
    assert result.unmet_request["glutaminolysis"] == pytest.approx(1.0)
    assert result.unmet_request["glutamate_entry"] == pytest.approx(1.0)
    assert result.unmet_request["pyruvate_carboxylase"] == pytest.approx(1.0)
    assert result.unmet_request["carbon_storage"] == pytest.approx(1.0)
    assert result.leftover["pyruvate"] == pytest.approx(0.5)
    assert result.initial_carbon_fmol == pytest.approx(result.final_carbon_fmol)


@pytest.mark.parametrize("value", [-1, math.nan, math.inf, True, "1"])
def test_invalid_rates_are_rejected(value):
    network = anaplerosis_storage_network()
    with pytest.raises(ValueError):
        allocate_carbon_entry(network, {"glutamine": value}, {})
    with pytest.raises(ValueError):
        allocate_carbon_entry(network, {"glutamine": 1.0}, {"glutaminolysis": value})
    with pytest.raises(ValueError, match="Unknown"):
        allocate_carbon_entry(network, {"unknown": 1.0}, {})
    with pytest.raises(ValueError, match="Unknown"):
        allocate_carbon_entry(network, {"glutamine": 1.0}, {"unknown": 1.0})


def test_finite_timestep_pool_step_conserves_carbon_and_caps_by_amount():
    network = anaplerosis_storage_network()
    result = carbon_entry_step(
        network,
        {"glutamine": 1.0, "pyruvate": 0.5, "co2": 0.5, "glucose": 0.25},
        {"glutaminolysis": 10.0, "glutamate_entry": 10.0,
         "pyruvate_carboxylase": 10.0, "carbon_storage": 10.0},
        0.25,
    )
    assert result.reaction_rates["glutaminolysis"] == pytest.approx(4.0)
    assert result.reaction_rates["glutamate_entry"] == pytest.approx(4.0)
    assert result.reaction_rates["pyruvate_carboxylase"] == pytest.approx(2.0)
    assert result.reaction_rates["carbon_storage"] == pytest.approx(1.0)
    assert result.leftover["glutamine"] == pytest.approx(0.0)
    assert result.leftover["glutamate"] == pytest.approx(0.0)
    assert result.leftover["pyruvate"] == pytest.approx(0.0)
    assert result.leftover["co2"] == pytest.approx(0.0)
    assert result.leftover["stored_carbon"] == pytest.approx(1.5)
    assert result.leftover["oxaloacetate"] == pytest.approx(0.5)
    assert result.initial_carbon_fmol == pytest.approx(result.final_carbon_fmol)


@pytest.mark.parametrize("dt", [0, -0.1, math.nan, math.inf, True, "0.1"])
def test_finite_timestep_rejects_invalid_dt(dt):
    with pytest.raises(ValueError, match="dt"):
        carbon_entry_step(anaplerosis_storage_network(), {"glutamine": 1.0}, {"glutaminolysis": 1.0}, dt)
