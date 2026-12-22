from dataclasses import replace
from pathlib import Path

import pytest
from physicell import LiquidEvent, Model, WellFluid
from physicell.study import WellStudy

ROOT = Path(__file__).resolve().parents[3] / "examples" / "flat_well"


def test_physical_exchange_resolves_dose_against_remaining_fill_by_name():
    baseline = WellStudy.from_yaml(ROOT / "baseline.yaml")
    sample = LiquidEvent(time=15, withdraw_ml=2e-7, evaporate_ml=1e-7, add_ml=0, fresh_mM={})
    study = replace(baseline, protocol=replace(baseline.protocol, liquid_events=(sample,)))
    for case in study.resolve():
        plan = WellFluid.read(case.model.settings["well_fluid"])
        assert "medium_schedule" not in case.model.settings
        assert plan.initial_ml == case.volume_ml
        withdrawal, treatment = plan.events
        assert withdrawal == sample
        assert treatment.withdraw_ml == treatment.add_ml == pytest.approx((case.volume_ml - 3e-7) / 2)
        assert treatment.fresh_mM["drug"] == case.well.doses_nM["drug"] / 1e6
    with pytest.raises(ValueError, match="distinct"):
        replace(study.protocol, liquid_events=(replace(sample, time=30),))
    with pytest.raises(ValueError, match="withdrawal"):
        replace(plan, events=(replace(sample, withdraw_ml=1),))


def test_closed_volume_round_trip_and_zero_time_sample():
    model = Model.from_yaml(ROOT / "liquid.yaml")
    plan = WellFluid.read(model.settings["well_fluid"])
    sample, refill = plan.events
    returned = replace(sample, time=0, return_sample=True)
    assert returned.remaining(plan.initial_ml) == 1
    assert refill.remaining(sample.remaining(1)) == 1
    typed = Model(settings=model.settings, well_fluid=replace(plan, events=(returned,)))
    typed.validate()
    assert WellFluid.read(typed.settings["well_fluid"]).events == (returned,)
    with pytest.raises(ValueError):
        replace(returned, evaporate_ml=0.01)
    with pytest.raises(ValueError):
        replace(refill, fresh_mM={"tracer": float("nan")})
    with pytest.raises(ValueError):
        replace(sample, add_ml=0.1)
    with pytest.raises(ValueError):
        replace(sample, time=True)
