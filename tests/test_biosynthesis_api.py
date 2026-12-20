"""Public Python API validation and YAML round-trip for biosynthesis."""


import pytest
from physicell import (
    BiomassStoichiometry,
    Biosynthesis,
    MaintenanceDemand,
    Metabolism,
    MichaelisMenten,
    Model,
)
from resident_cases import ROOT

EXAMPLE = ROOT / "examples/metabolism/model.yaml"


def typed_biosynthesis(requested=1.0, maintenance_rate=0.1):
    return Biosynthesis(
        stoichiometry=[BiomassStoichiometry(substrate="glucose", coefficient=1.0),
                       BiomassStoichiometry(substrate="glutamine", coefficient=0.5)],
        maintenance=[MaintenanceDemand(substrate="glucose", rate=maintenance_rate)],
        requested_biomass_rate=requested,
    )


def test_typed_biosynthesis_round_trip_and_validation(tmp_path):
    uptake = [MichaelisMenten(substrate="glucose", max_rate=4.272, half_saturation=0.092),
              MichaelisMenten(substrate="glutamine", max_rate=2.56, half_saturation=2.0)]
    synthesis = typed_biosynthesis()
    model = Model.from_yaml(EXAMPLE)
    tumor = model.get_cell_type("HCT116")
    tumor.configure(metabolism=Metabolism(uptake=uptake, biosynthesis=synthesis))
    path = tmp_path / "biosynthesis.yaml"
    path.write_text(model.to_yaml())
    loaded = Model.from_yaml(path).get_cell_type("HCT116").phenotype.metabolism
    assert loaded.biosynthesis == synthesis
    assert loaded.biosynthesis.stoichiometry[1].coefficient == 0.5
    assert loaded.biosynthesis.maintenance[0].rate == 0.1
    with pytest.raises(TypeError, match="Biosynthesis"):
        Metabolism(uptake=uptake, biosynthesis={})
    with pytest.raises(ValueError, match="requires uptake"):
        Metabolism(uptake=uptake[:1], biosynthesis=synthesis)
    with pytest.raises(ValueError, match="at least one"):
        Biosynthesis(stoichiometry=[], maintenance=[], requested_biomass_rate=1)
    duplicate = BiomassStoichiometry(substrate="glucose", coefficient=1)
    with pytest.raises(ValueError, match="unique"):
        Biosynthesis(stoichiometry=[duplicate, duplicate], maintenance=[], requested_biomass_rate=1)
    with pytest.raises(ValueError, match="unique"):
        Biosynthesis(stoichiometry=[duplicate],
                     maintenance=[MaintenanceDemand(substrate="glucose", rate=0.1),
                                  MaintenanceDemand(substrate="glucose", rate=0.2)],
                     requested_biomass_rate=1)
    with pytest.raises(ValueError, match="coefficient"):
        BiomassStoichiometry(substrate="glucose", coefficient=0)
    with pytest.raises(ValueError, match="rate"):
        MaintenanceDemand(substrate="glucose", rate=-1)
    with pytest.raises(ValueError, match="requested_biomass_rate"):
        Biosynthesis(stoichiometry=[duplicate], maintenance=[], requested_biomass_rate=-1)
