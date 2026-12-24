"""Tracer sorption, soluble complex and target effects through the native executable."""

from dataclasses import replace

import numpy as np
import pytest
from physical_fixtures import RESERVOIR, reservoir_control, reservoir_history
from physicell import ExtracellularConversion, Model, WellFluid, WellGeometry
from resident_cases import ROOT, launch, read_model, write_model
from resident_well import simulate
from well_cases import experiment_model, frames, run_case

pytestmark = pytest.mark.gpu
SOURCE = RESERVOIR
CLI = ROOT / "project_gpu"


def reference(dt):
    # Independent ODE in fmol, with 1 nL and a full withdrawal at t=4.
    def rates(state):
        free, carrier, complexed, inactive, wall, lost = state
        binding = 50 * free * carrier / 1000 - 0.25 * complexed
        capture = 100 * free * (3 - wall) / 1000 - 0.2 * wall
        return np.array([-binding - capture - 0.05 * free, -binding, binding,
                         0.05 * free - 0.1 * inactive, capture - 0.01 * wall, 0.01 * wall + 0.1 * inactive])

    y = np.array([10., 20., 0., 0., 0., 0.])
    for i in range(round(10 / dt)):
        if i == round(4 / dt):
            y[:4] = 0
        a = dt * rates(y)
        b = dt * rates(y + a / 2)
        c = dt * rates(y + b / 2)
        d = dt * rates(y + c)
        y += (a + 2 * (b + c) + d) / 6
    return y


@pytest.mark.parametrize("localized", [False, True])
def test_small_binding_debits_survive_sampling_and_restart(tmp_path, localized):
    # In 1 nL, each half step binds less than half an FP32 spacing of carrier.
    m = reservoir_control(surface=False, convert=False)
    m.settings["microenvironment_setup"]["substrates"][0]["initial_condition"] = 5e-6
    p = WellFluid.read(m.settings["well_fluid"])
    pair = replace(p.chemistry.binding[0], association_per_mM_min=0.05, dissociation_per_min=0.5)
    wash, = p.events
    sample = replace(wash, time=1, return_sample=True, add_ml=0, fresh_mM={})
    half = replace(wash, withdraw_ml=5e-7, add_ml=5e-7, withdrawal_mask=(1,) if localized else None)
    liquid = replace(p, chemistry=replace(p.chemistry, binding=(pair,)), events=(sample, half, replace(wash, time=8)))
    model = Model(settings=m.settings, well_fluid=liquid)
    folder = tmp_path / "full"
    final = run_case(folder, CLI, model, 8, checkpoint=5.25)
    replay = run_case(tmp_path / "replay", CLI, model, 8, resume=folder / "state.pc")
    assert replay.well_material_fmol() == final.well_material_fmol()

    # Closed form for A + B <-> C starting at any occupancy, in mM.
    def bound(a, b, c):
        total = a + b + 10
        high = (total + np.sqrt(total**2 - 4 * a * b)) / 2
        low = a * b / high
        ratio = (c - low) / (c - high) * np.exp(-0.05 * (high - low) * 4)
        return (low - high * ratio) / (1 - ratio)

    opening, pre, post = (f for f in frames(folder) if f.simulation_time in (0, 4, 8))
    a, b = (float(opening.substrate(k).item()) for k in ("compound", "carrier"))
    first = bound(a, b, 0)
    second = bound(a / 2, b / 2, first / 2)
    for f, fraction, c in ((pre, 1, first), (post, 0.5, second)):
        spacing = float(np.spacing(np.float32(fraction * b)))
        assert f.substrate("carrier").item() == pytest.approx(fraction * b - c, rel=0, abs=spacing)
        assert f.substrate("compound").item() == pytest.approx(fraction * a - c, rel=2e-7)
        assert f.substrate("complex").item() == pytest.approx(c, rel=2e-7, abs=0)
    ledger = final.well_material_fmol()
    assert not any(ledger["field"].values())
    assert ledger["extracellular_extent"]["protein_binding"] == pytest.approx(1000 * (first / 2 + second), rel=2e-7)


def test_bath_reactions_converge_and_restart_after_wash(tmp_path):
    exact = reference(0.01)
    np.testing.assert_allclose(exact, reference(0.005), atol=1e-9)
    errors = []
    for substeps in (1, 4, 16):
        m = reservoir_control(substeps=substeps)
        folder = tmp_path / f"refine-{substeps}"
        if substeps == 4:
            save = tmp_path / "capture.pc"
            final = simulate(SOURCE, folder / "native", "--checkpoint", save, "--checkpoint-interval", "5.25")
            replay = simulate(SOURCE, tmp_path / "restored", "--resume", save)
            np.testing.assert_array_equal(replay.fields(), final.fields())
            assert (folder / "native/final_extracellular.bin").read_bytes() == (
                tmp_path / "restored/final_extracellular.bin").read_bytes()
        else:
            final = run_case(folder, CLI, m, 16)
        history = list(reservoir_history(folder, m, frames))
        assert max(abs(t["residual_fmol"]) for t in history) < 3e-5
        before, after = history[16:18]
        assert before["plate_fmol"] > after["plate_fmol"] > 0
        assert after["withdrawn_fmol"] == pytest.approx(before["mobile_fmol"])
        assert after["free_fmol"] > 0
        last = history[-1]
        result = [last[k + "_fmol"] for k in ("free", "carrier", "complex", "product", "plate", "lost")]
        errors.append(np.linalg.norm(result - exact))
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] < 0.002


def test_only_retained_material_can_reappear_in_a_cell_free_well(tmp_path):
    for label, changes in (("mobile", dict(surface=False)), ("locked", dict(irreversible=True)),
                           ("preloaded", dict(occupied=True)), ("ordinary", {})):
        model = reservoir_control(**changes)
        folder = tmp_path / label
        end = run_case(folder, CLI, model, 8)
        rows = list(reservoir_history(folder, model, frames))
        assert rows[0]["plate_fmol"] == (3 if label == "preloaded" else 0)
        assert rows[0]["mobile_fmol"] + rows[0]["plate_fmol"] == pytest.approx(10)
        assert max(abs(t["residual_fmol"]) for t in rows) < 3e-5
        assert all(0 <= r["plate_fmol"] <= 3 for r in rows)
        assert rows[16]["complex_fmol"] > 0 and rows[17]["complex_fmol"] == 0
        assert (end.substrate("compound").item() > 0) == (label in ("preloaded", "ordinary"))


def test_limited_sites_compete_with_conversion_without_overspending(tmp_path):
    m = experiment_model("reservoir")
    p = WellFluid.read(m.settings["well_fluid"])
    conversion = ExtracellularConversion(name="take", reactant="compound", products={"inactive": 1}, rate_per_min=1e5)
    site = replace(p.chemistry.adsorption[0], capacity_fmol=20, loss_per_min=0,
                   association_per_mM_min=1e7, dissociation_per_min=0)
    m.settings["overall"]["max_time"] = 0.125
    for tag, sites in [("both", (site, replace(site, name="second"))), ("reordered", (replace(site, name="second"), site))]:
        chemistry = replace(p.chemistry, substeps=1, binding=(), conversions=(conversion,), adsorption=sites)
        changed = Model(settings=m.settings, well_fluid=replace(p, chemistry=chemistry, events=()))
        end = run_case(tmp_path / tag, CLI, changed, 8)
        ledger = end.well_material_fmol()
        assert ledger["field"]["compound"] < 1e-6
        assert ledger["field"]["inactive"] == pytest.approx(10 / 3)
        assert ledger["surface_bound"] == pytest.approx({"plate": 10 / 3, "second": 10 / 3})


def test_plate_location_is_stationary_while_complex_diffuses(tmp_path):
    data = read_model(SOURCE)
    data["domain"].update(x_min=0, x_max=300)
    p = WellFluid.read(data["well_fluid"])
    site = replace(p.chemistry.adsorption[0], site_weights=(1, 0, 0), initial_occupancy=1)
    chemistry = replace(p.chemistry, adsorption=(site,))
    program = replace(p, chemistry=chemistry, initial_ml=2e-6, layers=2, events=(),
                      geometry=WellGeometry(shape="measured", depths_um=(50, 150, 0)))
    fields = data["microenvironment_setup"]["substrates"]
    fields[0]["initial_condition"] = 0
    m = Model(settings=data, well_fluid=program)
    run_case(tmp_path / "spatial", CLI, m, 8)
    for f in frames(tmp_path / "spatial"):
        surface = f.extracellular_fmol()["surface_bound"]["plate"]
        np.testing.assert_array_equal(surface[1:], [0, 0])
        assert f.substrate("complex")[2] == f.substrate("complex")[5] == 0
        ledger = f.well_material_fmol()
        liquid = sum(ledger["field"][k] for k in ("compound", "complex", "inactive"))
        assert liquid + surface.sum() + ledger["surface_lost"]["plate"] + ledger["extracellular_extent"]["clearance"] == pytest.approx(3, rel=5e-6)
    assert f.substrate("complex")[4] > 0
    payload = f.path.parent / f.metadata["well_fluid"]["chemistry"]["file"]
    payload.write_bytes(payload.read_bytes()[:-1])
    with pytest.raises(ValueError, match="layout"):
        f.extracellular_fmol()


@pytest.mark.parametrize("kind", ("bad_inventory", "negative", "decay", "unknown", "sites"))
def test_chemistry_validation_matches_native(tmp_path, kind):
    s = read_model(SOURCE)
    chemistry = s["well_fluid"]["chemistry"]
    if kind == "bad_inventory":
        chemistry["inventories"]["complex"]["drug"] = 2
    elif kind == "negative":
        chemistry["binding"][0]["dissociation_per_min"] = -1
    elif kind == "decay":
        s["microenvironment_setup"]["substrates"][0]["physical_parameter_set"]["decay_rate"] = 1
    elif kind == "sites":
        chemistry["adsorption"][0]["site_weights"] = [1, 1]
    else:
        chemistry["conversions"][0]["reactant"] = "absent"
    with pytest.raises(ValueError):
        Model(settings=s).validate()
    path = tmp_path / "bad.yaml"
    write_model(s, path)
    result = launch(CLI, path, "--run-dir", tmp_path / "bad", "--snapshots", "off", "--capacity", "8", timeout=60)
    assert result.returncode != 0 and ("extracellular" in result.stderr.lower() or "site weight" in result.stderr)


def test_only_activated_material_can_reach_dna(tmp_path):
    histories = {}
    for name, changes in (("full", {}), ("closed", dict(uptake=False)), ("inactive", dict(activate=False)),
                          ("unbound", dict(mobile=False, surface=False, convert=False)),
                          ("no_target", dict(inhibit=False)), ("no_analog", dict(incorporate=False))):
        m = reservoir_control(cells=True, **changes)
        folder = tmp_path / name
        run_case(folder, CLI, m, 8)
        rows = list(reservoir_history(folder, m, frames))
        assert max(abs(r["residual_fmol"]) for r in rows) < 3e-5
        histories[name] = rows
    assert histories["closed"][16]["cells_fmol"] == 0 < histories["inactive"][16]["cells_fmol"]
    assert 0 < histories["full"][-1]["dna_analog"] < histories["unbound"][-1]["dna_analog"]
    for name in ("closed", "inactive", "no_analog"):
        assert histories[name][-1]["dna_analog"] == 0
    assert histories["no_analog"][2]["chemical_pool_active"] > 0
    assert histories["inactive"][2]["chemical_pool_active"] == 0
    assert histories["full"][2]["replication_progress"] < histories["no_target"][2]["replication_progress"]
    assert histories["no_target"][2]["replication_progress"] == pytest.approx(histories["closed"][2]["replication_progress"])
