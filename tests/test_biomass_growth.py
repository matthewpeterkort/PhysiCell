"""Independent and native biosynthesis-to-cycle biomass-gate checks."""

import math
from pathlib import Path

import pytest
from metabolism_checks.biomass_growth import (
    biomass_cycle_entry_rate,
    response_activation,
)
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


def test_biomass_gate_limits_and_combined_factors():
    zero = biomass_cycle_entry_rate(10.0, 0.0, 0.5)
    assert zero.cycle_entry_rate == 0.0 and zero.biomass_activation == 0.0
    half = biomass_cycle_entry_rate(10.0, 0.5, 0.5)
    assert half.biomass_activation == pytest.approx(0.5)
    assert half.cycle_entry_rate == pytest.approx(5.0)
    above = biomass_cycle_entry_rate(10.0, 2.0, 0.5)
    below = biomass_cycle_entry_rate(10.0, 0.25, 0.5)
    assert below.cycle_entry_rate < half.cycle_entry_rate < above.cycle_entry_rate
    powered = biomass_cycle_entry_rate(10.0, 1.0, 1.0, power=2.0)
    assert powered.biomass_activation == pytest.approx(0.5)
    combined = biomass_cycle_entry_rate(
        10.0, 0.5, 0.5, nutrient_activation=0.4, crowding_activation=0.25)
    assert combined.cycle_entry_rate == pytest.approx(10.0 * 0.4 * 0.75 * 0.5)
    assert response_activation(0.0, 1.0) == 0.0
    assert response_activation(1.0, 1.0) == pytest.approx(0.5)


@pytest.mark.parametrize("kwargs", [
    {"entry_rate": -1.0}, {"biomass_production": -0.1},
    {"half_response": 0.0}, {"power": 0.0},
    {"nutrient_activation": 1.1}, {"crowding_activation": -0.1},
    {"half_response": math.nan},
])
def test_invalid_biomass_gate_inputs(kwargs):
    args = dict(entry_rate=1.0, biomass_production=1.0, half_response=1.0)
    args.update(kwargs)
    with pytest.raises(ValueError):
        biomass_cycle_entry_rate(**args)


def test_typed_biomass_growth_gate_round_trip_and_validation(tmp_path):
    model = Model.from_yaml(Path(__file__).resolve().parents[1] / "examples/metabolism/model.yaml")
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
