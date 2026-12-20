"""Independent and native biomass-to-volume growth coupling checks."""


import pytest
from metabolism_checks.biomass_volume import (
    apply_biomass_volume,
    biomass_volume_increment,
)


def initial_volume():
    total = 1200.0
    nuclear = 400.0
    cytoplasmic = total - nuclear
    fluid_fraction = 0.7
    fluid = fluid_fraction * total
    nuclear_fluid = (nuclear / total) * fluid
    cyto_fluid = fluid - nuclear_fluid
    cyto_solid = cytoplasmic - cyto_fluid
    return total, fluid, nuclear, cytoplasmic, cyto_fluid, cyto_solid


def test_increment_conservation_and_fluid_fraction():
    total, fluid, nuclear, cyto, cyto_fluid, cyto_solid = initial_volume()
    increment = biomass_volume_increment(2.0, 50.0, 0.25)
    assert increment == pytest.approx(25.0)
    result = apply_biomass_volume(total, fluid, nuclear, cyto, cyto_fluid, cyto_solid, increment)
    assert result.total_volume == pytest.approx(total + increment)
    assert result.nuclear_volume == pytest.approx(nuclear)
    assert result.cytoplasmic_volume == pytest.approx(cyto + increment)
    assert result.fluid_fraction == pytest.approx(fluid / total)
    assert result.nuclear_volume + result.cytoplasmic_volume == pytest.approx(result.total_volume)
    assert result.cytoplasmic_fluid + result.cytoplasmic_solid == pytest.approx(result.cytoplasmic_volume)
    assert result.radius == pytest.approx((result.total_volume / 4.188790204786391) ** (1 / 3))
    assert result.surface_area == pytest.approx(3 * result.total_volume / result.radius)
    unchanged = apply_biomass_volume(total, fluid, nuclear, cyto, cyto_fluid, cyto_solid, 0.0)
    assert unchanged.total_volume == pytest.approx(total)
    assert unchanged.fluid_fraction == pytest.approx(fluid / total)
    with pytest.raises(ValueError, match="volume_per_biomass"):
        biomass_volume_increment(1.0, 0.0, 0.25)
    with pytest.raises(ValueError, match="increment"):
        apply_biomass_volume(total, fluid, nuclear, cyto, cyto_fluid, cyto_solid, -1.0)
