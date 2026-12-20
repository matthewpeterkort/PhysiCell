"""Python model API checks for biomass volume."""

from pathlib import Path

import pytest
from physicell import (
    BiomassStoichiometry,
    Biosynthesis,
    MaintenanceDemand,
    Metabolism,
    MichaelisMenten,
    Model,
)


def test_typed_biosynthesis_volume_coefficient_round_trip(tmp_path):
    model = Model.from_yaml(Path(__file__).resolve().parents[3] / "examples/metabolism/model.yaml")
    tumor = model.get_cell_type("HCT116")
    uptake = [MichaelisMenten(substrate="glucose", max_rate=4.272, half_saturation=0.092)]
    synthesis = Biosynthesis(
        stoichiometry=[BiomassStoichiometry(substrate="glucose", coefficient=1.0)],
        maintenance=[MaintenanceDemand(substrate="glucose", rate=0.02)],
        requested_biomass_rate=1.0,
        volume_per_biomass_fmol=50.0,
    )
    tumor.configure(metabolism=Metabolism(uptake=uptake, biosynthesis=synthesis))
    path = tmp_path / "biomass_volume.yaml"
    path.write_text(model.to_yaml())
    loaded = Model.from_yaml(path).get_cell_type("HCT116").phenotype.metabolism
    assert loaded.biosynthesis == synthesis
    assert loaded.biosynthesis.volume_per_biomass_fmol == 50.0
    with pytest.raises(ValueError, match="volume_per_biomass_fmol"):
        Biosynthesis(
            stoichiometry=[BiomassStoichiometry(substrate="glucose", coefficient=1.0)],
            maintenance=[], requested_biomass_rate=1.0, volume_per_biomass_fmol=0.0)
