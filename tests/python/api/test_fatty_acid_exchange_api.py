"""Python model API checks for fatty acid exchange."""

import pytest
from physicell import (
    MembraneExchange,
    Metabolism,
    MichaelisMenten,
    Model,
    Oxidation,
)
from resident_cases import ROOT

EXAMPLE = ROOT / "examples/metabolism/model.yaml"


def test_typed_oxidation_round_trip_and_validation(tmp_path):
    base = Model.from_yaml(EXAMPLE)
    tumor = base.get_cell_type("HCT116")
    synthesis = Oxidation(substrate="palmitate", oxygen="oxygen", product="lipid_product",
                          oxygen_per_substrate=2.0, product_per_substrate=0.5)
    with pytest.raises(ValueError, match="membrane exchange"):
        Metabolism(
            uptake=[MichaelisMenten(substrate="palmitate", max_rate=2.0, half_saturation=1.0)],
            oxidation=synthesis)
    metabolism = Metabolism(
        uptake=[MichaelisMenten(substrate="palmitate", max_rate=2.0, half_saturation=1.0)],
        membrane=[MembraneExchange(substrate="palmitate", kin=83.4, kout=41.7,
                                   initial_concentration=5.0)],
        oxidation=synthesis,
    )
    tumor.configure(metabolism=metabolism)
    path = tmp_path / "oxidation.yaml"
    path.write_text(base.to_yaml())
    loaded = Model.from_yaml(path).get_cell_type("HCT116").phenotype.metabolism
    assert loaded.oxidation == synthesis
    with pytest.raises(TypeError, match="Oxidation"):
        Metabolism(uptake=metabolism.uptake, membrane=metabolism.membrane, oxidation={})
    with pytest.raises(ValueError, match="different"):
        Oxidation(substrate="palmitate", oxygen="oxygen", product="oxygen",
                  oxygen_per_substrate=1, product_per_substrate=1)
    with pytest.raises(ValueError, match="oxygen_per_substrate"):
        Oxidation(substrate="palmitate", oxygen="oxygen", product="lipid_product",
                  oxygen_per_substrate=0, product_per_substrate=1)
