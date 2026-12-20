"""Python model API checks for biomass growth."""

from pathlib import Path

import pytest
from physicell import (
    BiomassStoichiometry,
    Biosynthesis,
    GrowthControl,
    MaintenanceDemand,
    Metabolism,
    MichaelisMenten,
    MinimumBiomass,
    Model,
)


def test_typed_biomass_growth_gate_round_trip_and_validation(tmp_path):
    model = Model.from_yaml(Path(__file__).resolve().parents[3] / "examples/metabolism/model.yaml")
    tumor = model.get_cell_type("HCT116")
    uptake = [MichaelisMenten(substrate="glucose", max_rate=4.272, half_saturation=0.092)]
    synthesis = Biosynthesis(
        stoichiometry=[BiomassStoichiometry(substrate="glucose", coefficient=1.0)],
        maintenance=[MaintenanceDemand(substrate="glucose", rate=0.02)],
        requested_biomass_rate=1.0,
    )
    growth = GrowthControl(biomass=MinimumBiomass(half_response=0.5, power=2.0))
    tumor.configure(metabolism=Metabolism(uptake=uptake, biosynthesis=synthesis), growth=growth)
    path = tmp_path / "biomass_growth.yaml"
    path.write_text(model.to_yaml())
    loaded = Model.from_yaml(path).get_cell_type("HCT116").phenotype
    assert loaded.growth == growth
    assert loaded.growth.biomass.half_response == 0.5
    with pytest.raises(ValueError, match="half_response"):
        MinimumBiomass(half_response=0)
    with pytest.raises(ValueError, match="power"):
        MinimumBiomass(half_response=1, power=-1)
