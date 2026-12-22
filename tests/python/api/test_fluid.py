from dataclasses import replace
from pathlib import Path

import pytest
from physicell import LiquidEvent, MediumTransfer, Model, WellFluid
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


def test_study_resolves_a_layered_well_and_rejects_duplicate_gas_sources():
    from physicell import SurfaceGas
    from physicell.study import GasTransfer
    base = WellStudy.from_yaml(ROOT / "baseline.yaml")
    gas = SurfaceGas(substrate="mitogen", velocity_um_per_min=0, equilibrium_mM=0)
    protocol = replace(base.protocol, mixing="depth_resolved", liquid_layers=4, surface_gases=(gas,))
    for case in replace(base, protocol=protocol).resolve():
        settings = case.model.settings
        assert "medium_schedule" not in settings
        fluid = WellFluid.read(settings["well_fluid"])
        assert fluid.layers == 4 and fluid.surface_gases == (gas,)
        assert len(fluid.events) == 1
    with pytest.raises(ValueError, match="gas boundary"):
        replace(protocol, gas_transfer=(GasTransfer(substrate="mitogen", interval_min=1,
                                                   equilibrium_nM=1, velocity_um_per_min=1),))
    with pytest.raises(ValueError, match="mixing"):
        replace(base.protocol, liquid_layers=4)


def test_conditioned_sample_is_finite_and_has_two_independent_clocks():
    transfer = MediumTransfer(donor_time=30, time=0, volume_ml=0.1, replace_ml=0)
    assert transfer.donor_time == 30
    for invalid in (dict(donor_time=-1), dict(time=True), dict(volume_ml=0), dict(replace_ml=float("inf"))):
        with pytest.raises(ValueError):
            replace(transfer, **invalid)


def test_timed_and_local_exchange_round_trip_and_overlap():
    model = Model.from_yaml(ROOT / "circulation.yaml")
    program = WellFluid.read(model.settings["well_fluid"])
    assert len(program.circulation) == 3
    part = replace(program.events[0], duration_min=2)
    split = replace(program, events=(part,))
    assert WellFluid.read(split._settings()) == split
    assert [e.time for e in split.operations(0.5)] == [0, 0.5, 1, 1.5]
    assert sum(e.add_ml for e in split.operations(0.5)) == part.add_ml
    with pytest.raises(ValueError, match="Overlapping"):
        list(replace(split, events=(part, replace(part, time=1))).operations(0.5))
    with pytest.raises(ValueError, match="whole"):
        list(split.operations(0.3))
    with pytest.raises(ValueError, match="mask"):
        replace(part, addition_mask=(1, -1, 0))
    with pytest.raises(ValueError, match="balance"):
        replace(program, circulation=program.circulation[:-1])
