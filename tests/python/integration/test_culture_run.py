"""Physical interventions in the same culture. Check their causes independently of later counts."""

from dataclasses import replace

import numpy as np
import pytest
from physicell import ConditionedMedium, MediumTransfer, Model, Snapshot, WellFluid
from physicell.study_profiles import read_input
from resident_cases import ROOT
from resident_well import simulate

from examples.flat_well import communication_study as signaling
from examples.flat_well import resource_study as resources
from examples.flat_well.assay_case import events, frames, records, run_case

pytestmark = pytest.mark.gpu
CLI = ROOT / "project_gpu"


def test_contact_release_reception_and_stock_transfer(tmp_path):
    rows, ledger = signaling.run(tmp_path / "arms", CLI)
    arm = {v["arm"]: v for v in rows}
    assert arm["open"]["divisions"] == arm["uncoupled"]["divisions"] == arm["conditioned"]["divisions"] == 1
    assert arm["open"]["entry_min"] == arm["uncoupled"]["entry_min"] < arm["conditioned"]["entry_min"]
    assert arm["contact"]["peak_receptor_fmol"] > 0
    assert arm["open"]["peak_kinase_fmol"] > arm["contact"]["peak_kinase_fmol"] > 0
    assert arm["closed"]["final_ligand_fmol"] == arm["blocked"]["peak_receptor_fmol"] == 0
    for name in ("blocked", "contact", "uncoupled"):
        assert arm[name]["final_ligand_fmol"] == pytest.approx(arm["open"]["final_ligand_fmol"])
    assert arm["starved"]["peak_receptor_fmol"] > 0
    assert arm["starved"]["peak_kinase_fmol"] == 0
    for name in ("closed", "blocked", "starved", "contact", "mock"):
        assert arm[name]["entry_min"] is None and not arm[name]["divisions"]
    for name in ("open", "closed", "blocked", "starved", "contact", "uncoupled"):
        trace = records(tmp_path / f"arms/{name}/trace.csv")
        assert max(abs(float(row["ligand_total_fmol"]) - 1) for row in trace) < 2e-6
        assert float(trace[-1]["chemical_pool_precursor"]) < 1e-5
        early = [r for r in trace if float(r["time_min"]) < 10]
        count = int(name in ("contact", "uncoupled"))
        assert max(int(r["footprint_overlaps"]) for r in early) == count
        if name == "uncoupled":
            assert all(not r["membrane_contacts"] for r in early)
        else:
            assert max(float(r["membrane_contacts"]) for r in early) == count
    samples = {(x["arm"], x["well"], x["field"]): x for x in ledger}
    for name in ("conditioned", "mock"):
        assert next(frames(tmp_path / "arms" / name)).cell_count == 1
        for field in ("ligand", "nutrient"):
            assert samples[name, "donor", field]["withdrawn_fmol"] == pytest.approx(
                samples[name, "recipient", field]["added_fmol"], abs=1e-6)
    assert samples["conditioned", "recipient", "nutrient"]["committed_fmol"] == pytest.approx(
        samples["mock", "recipient", "nutrient"]["committed_fmol"])
    donor = tmp_path / "arms/conditioned-donor"
    stock = ConditionedMedium(Model.from_yaml(donor / "model.yaml"), donor / "native")
    target = Model.from_yaml(tmp_path / "arms/conditioned/model.yaml")
    take = MediumTransfer(**read_input(signaling.CONFIG)["transfer"])
    with pytest.raises(ValueError):
        stock.deliver(target, take)
    assert stock.available_ml(take.donor_time) == take.volume_ml
    other = stock.deliver(target, replace(take, time=12))
    assert len(WellFluid.read(other.settings["well_fluid"]).events) == 2
    assert len(WellFluid.read(target.settings["well_fluid"]).events) == 1
    with pytest.raises(ValueError, match="Insufficient"):
        stock.deliver(target, replace(take, time=14))


def test_refeeding_carrier_budget_growth_and_exposure_at_division(tmp_path):
    folder = tmp_path / "refed"
    data = read_input(resources.CONFIG)
    model = resources.consumers(data)
    save = tmp_path / "replay.pc"
    final = simulate(resources.HERE / data["model"], folder / "native", "--checkpoint", save,
                     "--checkpoint-interval", "18")
    history = list(resources.balances(folder, model))
    first = Snapshot(folder / "native/output00000001.json")
    np.testing.assert_allclose(first.cell_column("metabolic_uptake_glucose"), [0.5, 0.5])
    assert history[0]["recharged_fmol"] == pytest.approx(2)
    assert history[0]["maintenance_fmol"] == pytest.approx(2)
    assert history[3]["residue_fmol"] == 0
    assert history[3]["unmet_fmol"] == pytest.approx(6)
    assert history[4]["residue_fmol"] > 0
    changes = events(folder, "cell_fate.csv")
    for cell_id in ("0", "1"):
        times = {row["phase_index"]: float(row["time"]) for row in changes if row["cell_id"] == cell_id
                 and float(row["time"]) <= 12}
        assert times["2"] - times["1"] == 5
    assert history[-1]["volume_growth_um3"] > 0
    assert history[-1]["cells"] == 4
    for row in history:
        for k in row:
            if "_error_" in k:
                assert abs(row[k]) < 0.002, (k, row)
    divisions = [r for r in events(folder, "lineage.csv") if r["event"] == "division"]
    assert {(r["cell_id"], r["daughter_id"]) for r in divisions} == {("0", "2"), ("1", "3")}
    birth = next(f for f in frames(folder) if f.cell_count == 4)
    assert birth.cell_column("extracellular_ph")[0] < 7
    np.testing.assert_allclose(birth.cell_column("extracellular_ph"), birth.cell_column("extracellular_ph")[0])
    resumed = simulate(resources.HERE / data["model"], tmp_path / "again", "--resume", save)
    np.testing.assert_array_equal(final.fields(), resumed.fields())
    for key in ("extracellular_ph", "ID", "chemical_pool_aa", "total_volume", "position", "migration_speed"):
        np.testing.assert_array_equal(resumed.cell_column(key), final.cell_column(key))
    for name, opts in (("scarce", dict(feed=False)), ("translation-off", dict(make_protein=False))):
        starved = run_case(tmp_path / name, CLI, resources.consumers(data, **opts), 16)
        assert starved.cell_count == 2
        assert not events(tmp_path / name, "cell_fate.csv")
        assert sum(starved.cell_column("chemical_pool_active")) == 0


def test_closed_buffer_acid_balance_and_migration(tmp_path):
    data = read_input(resources.CONFIG)
    for enabled in (True, False):
        for strong in (False, True):
            model = resources.consumers(data, stronger=strong, rule=enabled)
            f = run_case(tmp_path / f"case-{enabled}-{strong}", CLI, model, 16)
            ph = float(f.cell_column("extracellular_ph")[0])
            b = model.settings["buffer_model"]
            component, = b["components"]

            def titratable_base(value):
                return (component["total_mM"] / (1 + 10 ** (component["pka"] - value))
                        + 1000 * (10 ** (value - b["water_p_kw"]) - 10 ** -value))

            assert titratable_base(b["initial_ph"]) - titratable_base(ph) == pytest.approx(0.4, abs=2e-5)
            assert f.substrate("acid").item() == pytest.approx(0.4, abs=2e-6)
            if not strong:
                lower = f
            else:
                assert ph > lower.cell_column("extracellular_ph")[0]
                assert (f.cell_column("migration_speed")[0] > lower.cell_column("migration_speed")[0]) == enabled
                assert np.array_equal(f.cell_column("position"), lower.cell_column("position")) != enabled


@pytest.mark.parametrize("drug,program,condition", [
    ("Gemcitabine", "response", "medium"),
    ("Palbociclib", "alternate", "pulse"),
])
def test_coupled_plate_uses_one_executable_and_keeps_measurements_separate(tmp_path, drug, program, condition):
    import subprocess

    from examples.flat_well.culture_study import CONFIG, build, write_native

    # Compress the clock for a software test. Keep both physical replacements.
    (tmp_path / "concentrations.csv").write_text(f"{drug},0,10\n")
    source = tmp_path / "frozen"
    study, _ = build(tmp_path, source, size="pilot", replicate="1", wells=["R1-T2"],
                     drug=drug, program=program, condition=condition)
    protocol = study.protocol
    times = (30, 45)
    study = replace(study, protocol=replace(
        protocol, treatment_min=times[0], end_min=60,
        exchanges=tuple(replace(e, time_min=t) for t, e in zip(times, protocol.exchanges, strict=True)),
        plate_washes=tuple(replace(w, time=t) for t, w in zip(times, protocol.plate_washes, strict=True))),
        observation=replace(study.observation, interval_min=15, daughter_followup=None))
    output = tmp_path / "results"
    study.run(output, executable=CLI, backend="test", revision="test", capacity=128, diagnostic=True,
              checkpoint_interval=45)
    vehicle, exposure = study.resolve()
    wells = [output / case.key for case in (vehicle, exposure)]
    precision = Snapshot(wells[0] / "native/initial.json").cell_column("position").dtype.itemsize * 8
    tolerance = read_input(CONFIG)["tolerances"][f"fp{precision}"]
    for path in wells:
        rows = records(path / "reconciliation.csv")
        phases = records(path / "native_phases.csv")
        assert {row["field"] for row in phases} == {"well", "nw", "ne", "sw", "se"}
        for row in rows:
            for cutoff in (0.8, 1):
                counts = [r for r in phases if r["time_min"] == row["time_min"]
                          and r["field"] == "well" and float(r["threshold"]) == cutoff]
                assert sum(int(r["native_live"]) for r in counts) == int(row["live"])
                assert all(int(r["below"]) + int(r["at_or_above"]) == int(r["valid"]) for r in counts)
        for row in records(path / "bath.csv"):
            supplied = sum(float(row[k]) for k in ("initial_fmol", "added_fmol", "inserted_fmol"))
            assert abs(float(row["residual_fmol"])) <= tolerance["absolute_fmol"] + tolerance["relative"] * supplied
    a, b = wells
    np.testing.assert_array_equal(Snapshot(a / "native/output00000002.json").cells(),
                                  Snapshot(b / "native/output00000002.json").cells())

    def drug_samples(path):
        return [float(x["bottom"]) for x in records(path / "exposure.csv") if x["substrate"] == "drug"]

    assert drug_samples(a) == [0] * 5
    dose = drug_samples(b)
    assert dose[:3] == [0] * 3 and dose[3] > 0
    if condition == "pulse":
        assert dose[4] < dose[3] * 0.1
    else:
        assert dose[4] > dose[3] * 0.9
    assert any(float(x["mean"]) > 0 for x in records(b / "population.csv")
               if x["column"] == "intracellular_drug" and x["phase"] == "all")
    direct = source / "direct.yaml"
    write_native(exposure, direct)
    for name, path, flags in (("portable", direct.name, []), ("resumed", b / "model.yaml",
                                                               ["--resume", b / "native/latest.pc"])):
        folder = tmp_path / name
        result = subprocess.run([CLI, path, "--run-dir", folder, "--capacity", "128", "--snapshots", "on",
                                 "--snapshot-format", "compact", *flags], cwd=source, capture_output=True,
                                text=True, timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr
        final, replay = Snapshot(b / "native/final.json"), Snapshot(folder / "final.json")
        np.testing.assert_array_equal(final.cells(), replay.cells())
        np.testing.assert_array_equal(final.fields(), replay.fields())
        np.testing.assert_array_equal(final.cell_liquid_columns(), replay.cell_liquid_columns())
