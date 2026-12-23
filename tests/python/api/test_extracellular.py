from dataclasses import replace

import pytest
from physicell import ExtracellularConversion, Model, WellFluid
from physicell.extracellular import ExtracellularInventory
from physicell.study_profiles import read_input

from examples.flat_well.protein_study import paired_study
from examples.flat_well.reservoir_study import CONFIG, control, renewal_with_bath


def test_bath_composition_and_explicit_capacity_override():
    m = control(read_input(CONFIG))
    p = WellFluid.read(m.settings["well_fluid"])
    assert WellFluid.read(p._settings()) == p
    site, = p.chemistry.adsorption
    area = replace(site, capacity_fmol=None, capacity_fmol_per_um2=0.001)
    override = replace(p, chemistry=replace(p.chemistry, adsorption=(area,)))
    experiment = Model(settings=m.settings, well_fluid=override)
    assert "capacity_fmol_per_um2" in experiment.to_yaml()
    assert WellFluid.read(m.settings["well_fluid"]).chemistry.adsorption[0].capacity_fmol == 3
    with pytest.raises(ValueError, match="capacity"):
        replace(site, capacity_fmol_per_um2=1)
    with pytest.raises(ValueError, match="occupancy"):
        replace(site, initial_occupancy=1.1)
    with pytest.raises(ValueError, match="conserve"):
        replace(p.chemistry, conversions=(ExtracellularConversion(
            name="doubled", reactant="compound", products={"inactive": 2}, rate_per_min=0.5),))


def test_bound_carrier_and_free_molecule_have_distinct_inventories():
    study = renewal_with_bath(paired_study())
    case = next(study.resolve())
    p = WellFluid.read(case.model.settings["well_fluid"])
    assert p.chemistry == study.protocol.extracellular_chemistry
    assert all(e.fresh_mM["carrier"] == 0.02 and e.fresh_mM["complex"] == 0 for e in p.events)
    inventory = ExtracellularInventory.resolve(p.chemistry, "drug", "drug")
    assert inventory.mobile == {"drug": 1, "complex": 1, "inactive": 1}
    assert inventory.surface == {"plate": 1}
    assert inventory.sinks == {"clearance": 1}
    carrier = ExtracellularInventory.resolve(p.chemistry, "carrier", "site")
    assert carrier.mobile == {"carrier": 1, "complex": 1}
    assert not carrier.surface and not carrier.sinks
