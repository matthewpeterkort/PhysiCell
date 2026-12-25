from dataclasses import replace

import pytest
from physicell import ExtracellularChemistry, ExtracellularConversion, SurfaceBinding


def test_surface_binding_round_trip_and_capacity():
    site = SurfaceBinding(name="plate", solute="compound", initial_occupancy=0, capacity_fmol=3,
                          association_per_mM_min=1, dissociation_per_min=0, loss_per_min=0)
    chemistry = ExtracellularChemistry(
        substeps=2, inventories={"compound": {"drug": 1}, "inactive": {"drug": 1}}, adsorption=(site,),
    )
    area = replace(site, capacity_fmol=None, capacity_fmol_per_um2=0.001)
    for binding in (site, area):
        typed = replace(chemistry, adsorption=(binding,))
        assert ExtracellularChemistry.read(typed._settings()) == typed
    with pytest.raises(ValueError, match="capacity"):
        replace(site, capacity_fmol_per_um2=1)
    with pytest.raises(ValueError, match="capacity"):
        replace(site, capacity_fmol=None)
    with pytest.raises(ValueError, match="occupancy"):
        replace(site, initial_occupancy=1.1)
    with pytest.raises(ValueError, match="conserve"):
        replace(chemistry, conversions=(ExtracellularConversion(
            name="doubled", reactant="compound", products={"inactive": 2}, rate_per_min=0.5),))
