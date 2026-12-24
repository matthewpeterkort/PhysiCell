"""Small numerical controls for the AU565 diagnostic tables, independent of the paper data."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from physicell.experiments import StudySet
from physicell.study_profiles import fingerprint
from physicell.well_summary import WellSummary

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def analysis(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/au565"))
    import compare

    return compare


@pytest.fixture(scope="module")
def pilot():
    series = StudySet.from_yaml(ROOT / "examples/flat_well/profiles/pilot/experiment.yaml#au565-gemcitabine-series")
    return series.arm("pilot")


def test_acquisitions_and_reporter_calls(analysis, pilot, tmp_path):
    protocol = json.loads(json.dumps(asdict(pilot.protocol)))
    plan = json.loads(json.dumps(asdict(pilot.observation)))
    plan["sample_times_min"] = [0, 30]
    case = dict(well="R1-T1", replicate="1", volume_ml=protocol["volumes_ml"][0], seed=17,
                plating_input={"resolved_count": protocol["plated_cells"]})
    exchanges = pd.DataFrame(dict(time_min=[1440, 4320], substrate="drug", before_fmol=0, incoming_fmol=0))
    exchanges.to_csv(tmp_path / "exchanges.csv", index=False)
    summary = WellSummary(pilot.observation)
    rows = []
    for elapsed in plan["sample_times_min"]:
        for name in ["well", "sampled", *(f["name"] for f in plan["fields"])]:
            n = 4 if name in ("well", "sampled") else 1
            rows.append(dict(**{**case, "replicate": 1}, field=name, time_min=1440 + elapsed,
                             minutes_since_dosing=elapsed, dose_drug_nM=0, control="R1-T1", available=True,
                             field_count=4, cells_carried=False, phase_source="reporter", relative_population=1,
                             exchange_side="pre_exchange" if elapsed else "post_exchange",
                             count_denominator="visible_nuclei", phase_denominator="classified_nuclei",
                             live_cells=4*n, dead_present=n, visible_nuclei=5*n, classified_nuclei=3*n,
                             phase_sg2_count=2*n, sg2_fraction=2/3))
            summary.classify(1440 + elapsed, name, np.ones(4, bool), np.array([4, 10, 12, 13]),
                             {"valid": np.array([True, True, False, True]), "ratio": np.array([.9, .7, np.nan, 1])})
    rows = pd.DataFrame(rows)

    def check(table):
        return analysis.checked_frames(table, case, protocol, plan, tmp_path)

    sample, fields = check(rows)
    native = pd.DataFrame(summary.classification)
    phases = analysis.sampled_phases(native, fields, plan)
    primary = phases[phases.primary]
    assert len(primary) == len(sample) == 2
    assert primary.native_sg2m_fraction.eq(.75).all()
    assert primary.classified_native_sg2m_fraction.eq(2/3).all()
    assert primary.g1_called_sg2.eq(4).all() and primary.sg2m_called_g1.eq(4).all()
    assert phases[~phases.primary].reporter_sg2_fraction.eq(1/3).all()
    with pytest.raises(ValueError, match="cross-tabulation"):
        analysis.sampled_phases(native[native.phase != "M"], fields, plan)
    with pytest.raises(ValueError, match="schedule"):
        check(rows.drop(index=3))
    with pytest.raises(ValueError, match="schedule"):
        check(pd.concat([rows, rows.iloc[[3]]]))
    for column, value in (("replicate", 2), ("dose_drug_nM", 5), ("seed", 29), ("phase_source", "phase_proxy"),
                          ("time_min", 1471), ("cells_carried", True), ("available", False), ("phase_sg2_count", 3)):
        changed = rows.copy()
        changed.loc[9, column] = value
        with pytest.raises(ValueError, match="identity|schedule|pooled"):
            check(changed)
    exchanges.loc[1, "incoming_fmol"] = 1
    exchanges.to_csv(tmp_path / "exchanges.csv", index=False)
    with pytest.raises(ValueError, match="vehicle exchange"):
        check(rows)


def test_worker_receipt_version_and_inventory(analysis, tmp_path):
    manifest = tmp_path / "study.json"
    manifest.write_text(json.dumps(dict(protocol={}, observation={}, backend="test", binary_sha256="test",
                                        cases=[dict(path="case", replicate="1")])))
    directory = tmp_path / "case"
    directory.mkdir()
    receipt = dict(study_sha256=fingerprint(manifest), performance={"path": "case"}, tables_version=1)
    path = directory / "case.json"
    with pytest.raises(ValueError, match="Missing matched vehicle receipts.*R1-T1"):
        analysis.read_run([tmp_path])
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="lineage inputs"):
        analysis.read_run([tmp_path])
    path.write_text(json.dumps(dict(receipt, tables_version=2)))
    (directory / "lifetimes.csv").touch()
    with pytest.raises(ValueError, match="inventory"):
        analysis.read_run([tmp_path])


def test_vehicle_first_difference_preserves_unmatched_times(analysis):
    observed = pd.DataFrame([dict(replicate=rep, dose_nM=0, minutes_since_dosing=t,
                                  relative_population=1, sg2_fraction=rep/10)
                             for rep in (1, 2, 3) for t in (0, 30, 60, 90)])
    simulated = observed[observed.replicate == 1].copy()
    simulated["native_sg2m_fraction"] = simulated["classified_native_sg2m_fraction"] = .5
    simulated["minutes_since_dosing"] = [0, 31, 60, 90]
    simulated["relative_population"] = [1, 2, 2, 3]
    simulated["sg2_fraction"] = [.4, .4, .4, .4]
    frames = analysis.vehicle_frames(observed, simulated)
    first = frames[frames.replicate == 1]
    assert first.source.tolist() == ["both", "observed_only", "predicted_only", "both", "both"]
    assert first[first.relative_population_first_outside].minutes_since_dosing.tolist() == [60]
    assert first[first.sg2_fraction_first_outside].minutes_since_dosing.tolist() == [0]
    assert not frames[frames.replicate != 1].sg2_fraction_first_outside.any()


def test_native_daughters_and_loss_timing(analysis, tmp_path):
    protocol = dict(plated_cells=3, end_min=60, plate_washes=[dict(time=30)])
    lives = pd.DataFrame([
        (1, 0, None, None, 0, 10, "division", 10, None),
        (2, 0, None, None, 0, 30, "live_removal", None, None),
        (3, 0, None, None, 0, 30, "live_removal", None, None),
        (1, 1, 1, 0, 10, 45, "death", None, 45),
        (4, 1, 1, 0, 10, 60, "right_censored", None, None),
    ], columns="cell_id generation parent_id parent_generation start_min end_min outcome division_min death_min".split())
    lives["s_entry_min"] = np.nan
    lives.to_csv(tmp_path / "lifetimes.csv", index=False)
    census = pd.DataFrame(dict(time_min=[0, 30, 60], live=[3, 3, 1], division=[0, 1, 1],
                               death_onset=[0, 0, 1], live_removal=[0, 1, 2]))
    census.to_csv(tmp_path / "reconciliation.csv", index=False)
    pd.DataFrame([dict(time_min=30, viability="live", discarded=1)]).to_csv(tmp_path / "wash_census.csv", index=False)
    assert len(analysis.native_lifetimes(tmp_path, protocol, 30)) == 5
    census.loc[1, "live"] = 4
    census.to_csv(tmp_path / "reconciliation.csv", index=False)
    with pytest.raises(ValueError, match="at 30 min"):
        analysis.native_lifetimes(tmp_path, protocol, 30)
    lives.loc[4, "parent_id"] = 2
    lives.to_csv(tmp_path / "lifetimes.csv", index=False)
    with pytest.raises(ValueError, match="daughter lineage"):
        analysis.native_lifetimes(tmp_path, protocol, 30)


def test_field_crossings_replay_generations_through_acquisition_gap(analysis, tmp_path):
    lives = pd.DataFrame([
        (1, 0, 0, "division", 40, None, None),
        (1, 1, 40, "right_censored", None, None, None),
        (2, 1, 40, "right_censored", None, None, None),
        (3, 0, 0, "death", None, 45, None),
    ], columns="cell_id generation start_min outcome division_min death_min s_entry_min".split())
    lives = lives.set_index(["cell_id", "generation"])
    tracks = pd.DataFrame(dict(cell_id=[1, 3], generation=0, start_min=30, excluded_reason=None,
                               death_onset_min=[None, 45]))
    tracks.to_csv(tmp_path / "observed_lifetimes_nw.csv", index=False)
    fields = pd.DataFrame(dict(field="nw", available=True, minutes_since_dosing=[0, 90], time_min=[30, 120],
                               visible_nuclei=[2, 1], live_cells=[2, 1], dead_present=0))
    events = pd.DataFrame([(60, 1, 0, "lifetime_end"), (60, 1, 1, "visible"), (60, 2, 1, "visible"),
                           (90, 3, 0, "lifetime_end"), (90, 2, 1, "field_exit")],
                          columns="time_min cell_id generation event".split()).assign(field="nw")

    def replay():
        return list(analysis.field_ledger(tmp_path, dict(well="R1-T1", seed=17), dict(treatment_min=30),
                                          fields, lives))

    with pytest.raises(ValueError, match="120 min"):
        replay()
    events.to_csv(tmp_path / "crossings.csv", index=False)
    initial, last = replay()
    assert initial["visible"] == 2 and last["visible_change"] == -1
    assert last["visible_births"] == 2 and last["dividing_mothers"] == 1
    assert last["corpse_removals"] == last["field_exits"] == last["native_deaths"] == 1
    assert last["divided_from_unknown"] == 1 and last["divided_from_g1"] == 0
    events.loc[4, ["cell_id", "generation"]] = [1, 0]
    events.to_csv(tmp_path / "crossings.csv", index=False)
    with pytest.raises(ValueError, match="Invalid field_exit.*90 min"):
        replay()


def test_population_rejects_shifted_phase_clock(monkeypatch, tmp_path, analysis):
    import reference

    monkeypatch.setattr(reference, "verify", lambda paths, expected: None)
    pd.DataFrame([reference.DOSES], index=["gemcitabine"]).to_csv(tmp_path / "concentrations.csv")
    pd.DataFrame({"time": [0, .5]}).to_csv(tmp_path / "Gemcitabine1_pop.csv", index=False)
    pd.DataFrame({"time": [0, 1]}).to_csv(tmp_path / "Gemcitabine1.csv", index=False)
    with pytest.raises(ValueError, match="acquisition times"):
        reference.population(tmp_path)
