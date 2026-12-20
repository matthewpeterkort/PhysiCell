"""Conserved carbon-entry network for anaplerosis and stored carbon."""

import math
from pathlib import Path

import numpy as np
import pytest
from physicell import (
    CarbonEntry,
    CarbonReaction,
    CarbonSpecies,
    CarbonTerm,
    MembraneExchange,
    Metabolism,
    MichaelisMenten,
    Model,
    Snapshot,
)
from resident_cases import ROOT, launch, read_model, write_model

from examples.metabolism.carbon_entry import (
    CarbonNetwork,
    allocate_carbon_entry,
    anaplerosis_storage_network,
    carbon_entry_step,
)
from examples.metabolism.carbon_entry import CarbonReaction as RefReaction
from examples.metabolism.carbon_entry import CarbonSpecies as RefSpecies
from examples.metabolism.transport_step import membrane_step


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


def carbon_entry_configuration(requested=1.0):
    return CarbonEntry(
        species=[CarbonSpecies(substrate="glutamine", carbon_atoms=5),
                 CarbonSpecies(substrate="glutamate", carbon_atoms=5),
                 CarbonSpecies(substrate="glucose", carbon_atoms=6),
                 CarbonSpecies(substrate="stored_carbon", carbon_atoms=1)],
        reactions=[
            CarbonReaction(name="glutaminolysis",
                           inputs=[CarbonTerm(substrate="glutamine", coefficient=1)],
                           outputs=[CarbonTerm(substrate="glutamate", coefficient=1)],
                           requested_rate=requested),
            CarbonReaction(name="carbon_storage",
                           inputs=[CarbonTerm(substrate="glucose", coefficient=1)],
                           outputs=[CarbonTerm(substrate="stored_carbon", coefficient=6)],
                           requested_rate=requested),
        ],
    )


def test_typed_carbon_entry_round_trip_and_validation(tmp_path):
    model = Model.from_yaml(Path(__file__).resolve().parents[1] / "examples/metabolism/model.yaml")
    tumor = model.get_cell_type("HCT116")
    uptake = [MichaelisMenten(substrate=name, max_rate=1.0, half_saturation=1.0)
              for name in ("glutamine", "glutamate", "glucose", "stored_carbon")]
    membrane = [MembraneExchange(substrate=name, kin=10.0, kout=10.0, initial_concentration=0.5)
                for name in ("glutamine", "glutamate", "glucose", "stored_carbon")]
    entry = carbon_entry_configuration()
    metabolism = Metabolism(uptake=uptake, membrane=membrane, carbon_entry=entry)
    tumor.configure(metabolism=metabolism)
    path = tmp_path / "carbon_entry.yaml"
    path.write_text(model.to_yaml())
    loaded = Model.from_yaml(path).get_cell_type("HCT116").phenotype.metabolism
    assert loaded.carbon_entry == entry
    assert loaded.carbon_entry.reactions[1].outputs[0].coefficient == 6
    with pytest.raises(TypeError, match="CarbonEntry"):
        Metabolism(uptake=uptake, membrane=membrane, carbon_entry={})
    with pytest.raises(ValueError, match="requires uptake"):
        Metabolism(uptake=uptake[:1], membrane=membrane[:1], carbon_entry=entry)
    with pytest.raises(ValueError, match="membrane exchange"):
        Metabolism(uptake=uptake, carbon_entry=entry)
    with pytest.raises(ValueError, match="conserve carbon"):
        CarbonEntry(
            species=[CarbonSpecies(substrate="glucose", carbon_atoms=6),
                     CarbonSpecies(substrate="stored", carbon_atoms=1)],
            reactions=[CarbonReaction(name="bad", inputs=[CarbonTerm(substrate="glucose", coefficient=1)],
                                      outputs=[CarbonTerm(substrate="stored", coefficient=5)],
                                      requested_rate=1)],
        )
    with pytest.raises(ValueError, match="same species"):
        CarbonReaction(name="cycle", inputs=[CarbonTerm(substrate="glucose", coefficient=1)],
                       outputs=[CarbonTerm(substrate="glucose", coefficient=1)], requested_rate=1)
    with pytest.raises(ValueError, match="carbon_atoms"):
        CarbonSpecies(substrate="glucose", carbon_atoms=0)
    with pytest.raises(ValueError, match="requested_rate"):
        CarbonReaction(name="x", inputs=[CarbonTerm(substrate="glucose", coefficient=1)],
                       outputs=[CarbonTerm(substrate="stored", coefficient=6)], requested_rate=-1)


EXAMPLE = ROOT / "examples/metabolism/model.yaml"
CARBON_SPECIES = (
    ("glutamine", 5, 2.0, 0.5),
    ("glutamate", 5, 0.5, 0.2),
    ("alpha_ketoglutarate", 5, 0.1, 0.1),
    ("glucose", 6, 1.0, 0.8),
    ("stored_carbon", 1, 0.0, 0.0),
)
CARBON_REACTIONS = (
    ("glutaminolysis", {"glutamine": 1.0}, {"glutamate": 1.0}, 2.0),
    ("glutamate_entry", {"glutamate": 1.0}, {"alpha_ketoglutarate": 1.0}, 1.0),
    ("carbon_storage", {"glucose": 1.0}, {"stored_carbon": 6.0}, 1.0),
)


def carbon_entry_model(*, carbon_entry=True, max_time=0):
    model = read_model(EXAMPLE)
    model["overall"].update(max_time=max_time, dt_diffusion=0.25,
                            dt_phenotype=0.25, dt_mechanics=0.25)
    model["save"]["full_data"]["interval"] = 0.25
    fields = model["microenvironment_setup"]["substrates"]
    fields.clear()
    for name, _, external, _ in CARBON_SPECIES:
        fields.append(dict(name=name, units="mM", initial_condition=external,
                           physical_parameter_set={"diffusion_coefficient": 0,
                                                   "decay_rate": 0}))
    cell = model["cell_definitions"][0]
    cell["phenotype"]["metabolism"] = {
        "uptake": [{"substrate": name, "max_rate": 0.2, "half_saturation": 1.0}
                   for name, _, _, _ in CARBON_SPECIES],
        "membrane": [{"substrate": name, "kin": 10.0, "kout": 5.0,
                      "initial_concentration": internal}
                     for name, _, _, internal in CARBON_SPECIES],
    }
    if carbon_entry:
        cell["phenotype"]["metabolism"]["carbon_entry"] = {
            "species": [{"substrate": name, "carbon_atoms": atoms}
                        for name, atoms, _, _ in CARBON_SPECIES],
            "reactions": [
                {"name": name,
                 "inputs": [{"substrate": key, "coefficient": value} for key, value in inputs.items()],
                 "outputs": [{"substrate": key, "coefficient": value} for key, value in outputs.items()],
                 "requested_rate": rate}
                for name, inputs, outputs, rate in CARBON_REACTIONS
            ],
        }
    return model


def simulate_carbon_entry(model, root):
    root.mkdir(parents=True)
    path = root / "model.yaml"
    write_model(model, path)
    frames = root / "frames"
    result = launch(ROOT / "project_gpu", path, "--run-dir", frames,
                    "--snapshots", "on", "--snapshot-format", "compact", timeout=120)
    assert result.returncode == 0, result.stderr + result.stdout
    return Snapshot(frames / "final.json")


def carbon_entry_reference(final):
    volume = float(final.cell_column("total_volume")[0])
    medium = float(final.mesh.voxel_volume)
    per = 1000.0 / medium
    amounts = {}
    for name, _, external, internal in CARBON_SPECIES:
        _, internal_concentration, _, _ = membrane_step(
            external, [internal * volume * 1e-3], [volume],
            kin=10.0, kout=5.0, uptake_max=[0.2], half_saturation=1.0,
            dt=0.25, concentration_per_fmol=per)
        amounts[name] = internal_concentration[0] * volume * 1e-3
    network = CarbonNetwork(
        species={name: RefSpecies(name, atoms) for name, atoms, _, _ in CARBON_SPECIES},
        reactions=tuple(
            RefReaction(name, inputs, outputs) for name, inputs, outputs, _ in CARBON_REACTIONS),
    )
    return carbon_entry_step(network, amounts,
                             {name: rate for name, _, _, rate in CARBON_REACTIONS}, 0.25)


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for carbon-entry run")
def test_native_carbon_entry_matches_reference_and_conserves_carbon(tmp_path):
    final = simulate_carbon_entry(carbon_entry_model(), tmp_path / "run")
    expected = carbon_entry_reference(final)
    volume = float(final.cell_column("total_volume")[0])
    for name, _, _, _ in CARBON_SPECIES:
        assert float(final.cell_column(f"intracellular_{name}")[0]) == pytest.approx(
            expected.leftover[name] / (volume * 1e-3), abs=2e-5)
    initial_carbon = sum(atoms * (internal * volume * 1e-3)
                         for _, atoms, _, internal in CARBON_SPECIES)
    final_carbon = sum(atoms * float(final.cell_column(f"intracellular_{name}")[0]) * volume * 1e-3
                       for name, atoms, _, _ in CARBON_SPECIES)
    # Carbon entry conserves intracellular carbon; membrane exchange changes it separately.
    assert expected.initial_carbon_fmol == pytest.approx(expected.final_carbon_fmol, rel=1e-9)
    assert final_carbon == pytest.approx(expected.final_carbon_fmol, rel=1e-4, abs=1e-4)
    assert initial_carbon > 0


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for carbon-entry run")
def test_native_carbon_entry_feature_off_and_invalid_configuration(tmp_path):
    enabled = simulate_carbon_entry(carbon_entry_model(), tmp_path / "enabled")
    plain = simulate_carbon_entry(carbon_entry_model(carbon_entry=False), tmp_path / "off")
    for name, _, _, _ in CARBON_SPECIES:
        assert float(enabled.cell_column(f"intracellular_{name}")[0]) != pytest.approx(
            float(plain.cell_column(f"intracellular_{name}")[0]), abs=1e-5)
        np.testing.assert_allclose(enabled.substrate(name), plain.substrate(name), atol=1e-6)
    model = carbon_entry_model()
    model["cell_definitions"][0]["phenotype"]["metabolism"]["carbon_entry"]["reactions"][0][
        "outputs"][0]["coefficient"] = 2
    with pytest.raises(AssertionError, match="does not conserve carbon"):
        simulate_carbon_entry(model, tmp_path / "bad")
