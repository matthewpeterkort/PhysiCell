"""Independent and native glycolytic acid-equivalent release checks."""

import math
from pathlib import Path

import pytest
from metabolism_checks.glycolysis_acid import glycolytic_acid_release
from physicell import (
    Conversion,
    Glycolysis,
    Metabolism,
    MichaelisMenten,
    Model,
)


def test_acid_release_follows_explicit_stoichiometry_and_zero_source():
    result = glycolytic_acid_release(2.0, 1.5, 1.0)
    assert result.lactate_fmol_per_min == pytest.approx(3.0)
    assert result.acid_fmol_per_min == pytest.approx(3.0)
    assert result.acid_fmol_per_min == pytest.approx(result.lactate_fmol_per_min * 1.0)
    nonzero = glycolytic_acid_release(2.0, 1.5, 0.8)
    assert nonzero.acid_fmol_per_min == pytest.approx(nonzero.lactate_fmol_per_min * 0.8)
    zero = glycolytic_acid_release(0.0, 1.5, 1.0)
    assert zero.lactate_fmol_per_min == 0.0 and zero.acid_fmol_per_min == 0.0


def test_acid_release_memory_interpolation_and_limits():
    normoxia = glycolytic_acid_release(1.0, 1.65, 1.0, memory=0.0, hypoxic_lactate_per_glucose=1.88)
    hypoxia = glycolytic_acid_release(1.0, 1.65, 1.0, memory=1.0, hypoxic_lactate_per_glucose=1.88)
    middle = glycolytic_acid_release(1.0, 1.65, 1.0, memory=0.5, hypoxic_lactate_per_glucose=1.88)
    assert normoxia.lactate_yield == pytest.approx(1.65)
    assert hypoxia.lactate_yield == pytest.approx(1.88)
    assert middle.lactate_yield == pytest.approx((1.65 + 1.88) / 2)
    assert hypoxia.acid_fmol_per_min == pytest.approx(1.88)
    # Zero acid coefficient is rejected as disabled should omit the acid field.
    with pytest.raises(ValueError, match="positive"):
        glycolytic_acid_release(1.0, 1.5, 0.0)
    for kwargs in (
        {"source_glucose_flux": -1.0},
        {"lactate_per_glucose": 2.1},
        {"hypoxic_lactate_per_glucose": -0.1},
        {"memory": 1.1},
        {"acid_per_lactate": math.nan},
        {"source_glucose_flux": True},
    ):
        args = dict(source_glucose_flux=1.0, lactate_per_glucose=1.5, acid_per_lactate=1.0)
        args.update(kwargs)
        with pytest.raises(ValueError):
            glycolytic_acid_release(**args)


def test_typed_glycolysis_acid_round_trip_and_validation(tmp_path):
    model = Model.from_yaml(Path(__file__).resolve().parents[1] / "examples/metabolism/model.yaml")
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
