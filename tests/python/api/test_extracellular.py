from dataclasses import replace

import pytest
from physical_fixtures import reservoir_control
from physicell import ExtracellularConversion, Model, WellFluid
from physicell.extracellular import ExtracellularInventory
from renewal_fixtures import paired_study, renewal_with_tracer


def test_bath_composition_and_explicit_capacity_override():
    m = reservoir_control()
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
    p = WellFluid.read(reservoir_control().settings["well_fluid"])
    inventory = ExtracellularInventory.resolve(p.chemistry, "compound", "drug")
    assert inventory.mobile == {"compound": 1, "complex": 1, "inactive": 1}
    assert inventory.surface == {"plate": 1}
    assert inventory.sinks == {"clearance": 1}
    carrier = ExtracellularInventory.resolve(p.chemistry, "carrier", "site")
    assert carrier.mobile == {"carrier": 1, "complex": 1}
    assert not carrier.surface and not carrier.sinks


def test_renewal_adds_tracer_stock_and_consumer():
    study = renewal_with_tracer(study=paired_study())
    assert study.inventories["tracer"] == "tracer"
    assert all(event.fresh_nM["tracer"] == 10000 for event in study.protocol.exchanges)
    profile, = [p for p in study.additional_profiles if p.name == "tracer-conversion"]
    membrane, = [r for r in profile.settings["cell_definitions"][0]["phenotype"]["metabolism"]["membrane"]
                 if r["substrate"] == "tracer"]
    assert membrane["kin"] > 0
