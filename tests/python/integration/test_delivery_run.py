"""Sampling at a point may remove much more solute than a uniform withdrawal."""

import math
from dataclasses import replace

import numpy as np
import pytest
from physicell import ConditionedMedium, LiquidEvent, LiquidFlow, MediumTransfer, Model, Snapshot, WellFluid
from physicell.fluid import liquid_receipts
from resident_cases import ROOT, launch, read_model, write_model
from resident_well import simulate
from well_cases import experiment_model, experiment_path, run_case

pytestmark = pytest.mark.gpu
MODEL = ROOT / "tests/fixtures/wells/experiment.yaml#delivery"
CLI = ROOT / "project_gpu"


def pulse(at=40):
    return tuple(int(i == at) for i in range(81))


def test_local_transport_resolves_arrival_and_preserves_uniform_control(tmp_path):
    # Independent factorization of backward Euler on the two reflecting lines.
    final = simulate(MODEL, tmp_path / "center")
    one = Snapshot(tmp_path / "center/output00000001.json")
    laplace = np.diff(np.eye(9), axis=0)
    inverse = np.linalg.inv(np.eye(9) + 0.1 * (laplace.T @ laplace))
    projected = inverse[:, 4]
    np.testing.assert_allclose(one.substrate("tracer").reshape(9, 9), 0.1 * np.outer(projected, projected),
                               rtol=3e-6, atol=1e-12)
    assert final.well_material_fmol()["field"]["tracer"] == pytest.approx(100, rel=6e-6)
    np.testing.assert_allclose(final.substrate("marker"), 0.001, rtol=6e-6)
    model = experiment_model("delivery")
    liquid = WellFluid.read(model.settings["well_fluid"])
    edge = replace(liquid.events[0], addition_mask=pulse(37), withdrawal_mask=pulse(37))
    shifted = Model(settings=model.settings, well_fluid=replace(liquid, events=(edge,)))
    end = run_case(tmp_path / "edge", CLI, shifted, 8)
    early = Snapshot(tmp_path / "edge/native/output00000001.json")
    assert early.substrate("tracer").ravel()[37] > one.substrate("tracer").ravel()[37]
    assert end.well_material_fmol()["field"]["tracer"] == pytest.approx(100, rel=6e-6)
    for name, mask in (("uniform", (1,) * 81), ("default", None)):
        standard = replace(edge, addition_mask=mask, withdrawal_mask=mask)
        same = Model(settings=model.settings, well_fluid=replace(liquid, events=(standard,)))
        result = run_case(tmp_path / name, CLI, same, 8)
        np.testing.assert_allclose(result.substrate("tracer"), 0.1 / 81, rtol=6e-6)


def test_timed_delivery_restarts_and_spends_local_sample(tmp_path):
    model = read_model(MODEL)
    for f in model["microenvironment_setup"]["substrates"]:
        f["physical_parameter_set"]["diffusion_coefficient"] = 0
    model["overall"]["max_time"] = 4.5
    p = WellFluid.read(model["well_fluid"])
    inject = replace(p.events[0], duration_min=4, add_ml=4e-7, withdraw_ml=4e-7)
    sample = LiquidEvent(time=4, withdraw_ml=1e-7, evaporate_ml=0, add_ml=1e-7,
                         fresh_mM={"tracer": 0, "marker": 0.001}, withdrawal_mask=pulse(), addition_mask=pulse(37))
    full = Model(settings=model, well_fluid=replace(p, events=(inject, sample)))
    folder = tmp_path / "donor"
    final = run_case(folder, CLI, full, 8, checkpoint=3)
    # At each step replace 10% of the target voxel. Then a fresh dose in
    # voxel 37 displaces 1/11 of the local mixture into the sampled voxel.
    opening = 1 - 0.9**4
    assert final.substrate("tracer").ravel()[40] == pytest.approx(opening * 0.9)
    np.testing.assert_allclose(final.substrate("marker"), 0.001, rtol=1e-6)
    donor = folder / "native"
    stamps = liquid_receipts(donor / "medium_events.csv", full, Snapshot(donor / "initial.json"))
    assert [stamps.withdrawn_fmol[step, "tracer"] for step in range(5)] == pytest.approx([0, 10, 19, 27.1, 34.39])
    stock = ConditionedMedium(full, donor)
    target = Model(settings=model, well_fluid=replace(p, events=()))
    delivered = stock.deliver(target, MediumTransfer(donor_time=4, time=0, volume_ml=1e-7, replace_ml=1e-7))
    recipient = run_case(tmp_path / "recipient", CLI, delivered, 8)
    assert recipient.well_material_fmol()["field"]["tracer"] == pytest.approx(34.39)
    assert stock.available_ml(4) == 0
    replay = run_case(tmp_path / "restart", CLI, full, 8, resume=folder / "state.pc")
    np.testing.assert_array_equal(replay.fields(), final.fields())
    assert replay.metadata["well_fluid"]["events_applied"] == 5


@pytest.mark.parametrize("value", ([1], [0] * 81, [-1] * 81, list(pulse())))
def test_rejects_invalid_or_overdrawn_local_transfer(tmp_path, value):
    data = read_model(MODEL)
    event = data["well_fluid"]["events"][0]
    event.update(withdrawal_mask=value, withdraw_ml=2e-6)
    with pytest.raises(ValueError, match="mask|capacity"):
        Model(settings=data).validate()
    path = tmp_path / "invalid.yaml"
    write_model(data, path)
    bad = launch(CLI, path, "--run-dir", tmp_path / "bad", "--snapshots", "off", "--capacity", "4", timeout=60)
    assert bad.returncode != 0 and ("mask" in bad.stderr or "local liquid" in bad.stderr)


def test_prescribed_flow_reversal_and_convergence(tmp_path):
    source = experiment_path("circulation")
    simulate(source, tmp_path / "forward")
    first = Snapshot(tmp_path / "forward/output00000001.json")
    np.testing.assert_allclose(first.substrate("tracer").ravel(), [0.06, 0.04, 0], atol=1e-8)
    model = experiment_model("circulation")
    p = WellFluid.read(model.settings["well_fluid"])
    reverse = tuple(replace(x, from_voxel=x.to_voxel, to_voxel=x.from_voxel) for x in p.circulation)
    for name, links, expected in (("off", (), [0.1, 0, 0]), ("reverse", reverse, [0.06, 0, 0.04])):
        changed = Model(settings=model.settings, well_fluid=replace(p, circulation=links))
        run_case(tmp_path / name, CLI, changed, 8)
        image = Snapshot(tmp_path / name / "native/output00000001.json")
        np.testing.assert_allclose(image.substrate("tracer").ravel(), expected, atol=1e-8)
    # Continuous directed ring. Material makes Poisson(0.4*t) jumps modulo 3.
    reference = np.zeros(3)
    for j in range(32):
        reference[j % 3] += 0.1 * math.exp(-0.4) * 0.4**j / math.factorial(j)
    errors = []
    for n in (1, 2, 4, 8, 16):
        changed = Model(settings=model.settings)
        changed.settings["overall"].update(dt_diffusion=1 / n, max_time=1 - 0.5 / n)
        f = run_case(tmp_path / f"dt-{n}", CLI, changed, 8)
        values = f.substrate("tracer").ravel()
        assert min(values) >= 0 and sum(values) == pytest.approx(0.1)
        np.testing.assert_allclose(f.substrate("marker"), 0.001)
        errors.append(np.linalg.norm(values - reference))
    assert all(b < 0.55 * a for a, b in zip(errors, errors[1:]))
    fast = tuple(replace(link, flux_um3_per_min=2e6) for link in p.circulation)
    fast_model = Model(settings=model.settings, well_fluid=replace(p, circulation=fast))
    fast_model.settings["overall"]["max_time"] = 0.5
    fast_frame = run_case(tmp_path / "fast", CLI, fast_model, 8)
    np.testing.assert_allclose(fast_frame.substrate("tracer").ravel(), [0, 0, 0.1], atol=1e-8)
    with pytest.raises(ValueError, match="balance"):
        replace(p, circulation=(LiquidFlow(from_voxel=0, to_voxel=1, flux_um3_per_min=1),))
    model.settings["well_fluid"]["circulation"].pop()
    path = tmp_path / "unbalanced.yaml"
    write_model(model.settings, path)
    result = launch(CLI, path, "--run-dir", tmp_path / "bad", "--snapshots", "off", "--capacity", "4", timeout=60)
    assert result.returncode and "balance" in result.stderr
