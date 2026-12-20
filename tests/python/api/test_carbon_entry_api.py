"""Python model API checks for carbon entry."""

from pathlib import Path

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
)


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
    model = Model.from_yaml(Path(__file__).resolve().parents[3] / "examples/metabolism/model.yaml")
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
