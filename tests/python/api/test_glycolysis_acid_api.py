"""Python model API checks for glycolysis acid."""

from pathlib import Path

import pytest
from physicell import (
    Conversion,
    Glycolysis,
    Metabolism,
    MichaelisMenten,
    Model,
)


def test_typed_glycolysis_acid_round_trip_and_validation(tmp_path):
    model = Model.from_yaml(Path(__file__).resolve().parents[3] / "examples/metabolism/model.yaml")
    tumor = model.get_cell_type("HCT116")
    uptake = [MichaelisMenten(substrate="glucose", max_rate=4.272, half_saturation=0.092)]
    pathway = Glycolysis(glucose="glucose", lactate="lactate",
                         lactate_per_glucose=1.65, acid="acid", acid_per_lactate=1.0)
    metabolism = Metabolism(uptake=uptake, glycolysis=pathway)
    tumor.configure(metabolism=metabolism)
    path = tmp_path / "glycolysis_acid.yaml"
    path.write_text(model.to_yaml())
    loaded = Model.from_yaml(path).get_cell_type("HCT116").phenotype.metabolism
    assert loaded.glycolysis == pathway
    with pytest.raises(ValueError, match="specified together"):
        Glycolysis(glucose="glucose", lactate="lactate", lactate_per_glucose=1.5, acid="acid")
    with pytest.raises(ValueError, match="specified together"):
        Glycolysis(glucose="glucose", lactate="lactate", lactate_per_glucose=1.5, acid_per_lactate=1.0)
    with pytest.raises(ValueError, match="must differ"):
        Glycolysis(glucose="glucose", lactate="lactate", lactate_per_glucose=1.5,
                   acid="lactate", acid_per_lactate=1.0)
    with pytest.raises(ValueError, match="acid_per_lactate"):
        Glycolysis(glucose="glucose", lactate="lactate", lactate_per_glucose=1.5,
                   acid="acid", acid_per_lactate=0)
    with pytest.raises(ValueError, match="release only once"):
        Metabolism(uptake=uptake, glycolysis=pathway,
                   conversions=[Conversion(substrate="glucose", product="acid", yield_per_uptake=0.8)])
    with pytest.raises(ValueError, match="release only once"):
        Metabolism(uptake=uptake, glycolysis=pathway,
                   conversions=[Conversion(substrate="glucose", product="acid", yield_per_uptake=0.8)])
