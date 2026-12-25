from dataclasses import replace

import pytest
from physicell import Domain, LiquidEvent, Model, Substrate, TimeSettings, WellFluid


def test_closed_volume_round_trip_and_zero_time_sample(tmp_path):
    sample = LiquidEvent(time=0, withdraw_ml=1e-7, evaporate_ml=0, add_ml=0,
                         fresh_mM={}, return_sample=True)
    refill = LiquidEvent(time=1, withdraw_ml=1e-7, evaporate_ml=0, add_ml=1e-7,
                         fresh_mM={"tracer": 0})
    plan = WellFluid(initial_ml=8e-7, events=(sample, refill))
    model = Model(domain=Domain(use_2d=True), time=TimeSettings(duration=2),
                  substrates=[Substrate(name="tracer", units="mM")], well_fluid=plan)
    path = tmp_path / "fluid.yaml"
    path.write_text(model.to_yaml())
    settings = Model.from_yaml(path).settings["well_fluid"]
    assert WellFluid.read(settings).events[0].time == 0
    assert WellFluid.read(settings) == plan
    assert sample.remaining(plan.initial_ml) == plan.initial_ml
    with pytest.raises(ValueError, match="distinct"):
        replace(plan, events=(sample, replace(refill, time=0)))
    with pytest.raises(ValueError, match="Return"):
        replace(sample, evaporate_ml=1e-8)


def test_timed_exchange_rejects_overlap():
    part = LiquidEvent(time=0, withdraw_ml=0.1, evaporate_ml=0, add_ml=0, fresh_mM={}, duration_min=2)
    split = WellFluid(initial_ml=1, events=(part,))
    assert [e.time for e in split.operations(0.5)] == [0, 0.5, 1, 1.5]
    with pytest.raises(ValueError, match="Overlapping"):
        list(replace(split, events=(part, replace(part, time=1))).operations(0.5))
    with pytest.raises(ValueError, match="whole"):
        list(split.operations(0.3))
