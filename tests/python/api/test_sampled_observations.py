import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import physicell.well_observations as observed
import pytest
from physicell.assay import FieldOfView
from physicell.lineage import Event, ObservedCohort, WellHistory
from physicell.microscopy import Reporter, ReporterRescoring, rescore_reporter_lifetimes
from physicell.plate import PlateWash
from physicell.study import SummaryPlan, WellStudy

EXAMPLE = Path(__file__).resolve().parents[3] / "examples" / "flat_well"


class Frame:
    def __init__(self, columns):
        self.columns = {name: np.asarray(values) for name, values in columns.items()}
        self.cell_count = len(self.columns["ID"])
        self.metadata = {"medium_changes_applied": 0}

    def cell_column(self, name):
        return self.columns[name]


class Bath:
    def __init__(self, study, case, *, commits=None):
        assert commits is None
        self.samples = {}
        self.ledger = []
        self.protein_ledger = []
        self.receipts = []
        self.gas_receipts = []

    def sample(self, frame, time):
        self.samples[time] = {"drug_nM": 0.0}
        return {}


class FieldFrame(Frame):
    def __init__(self, columns, field_values):
        super().__init__(columns)
        self.simulation_time = 0
        self.field_values = field_values
        self.mesh = type("Mesh", (), {
            "bounding_box": (0, 0, -50, 100, 100, 50),
            "coordinates": ((25, 75), (25, 75), (0,)),
        })()
        self.substrates = (type("Substrate", (), {"name": "mitogen", "units": "nM"})(),)

    def substrate(self, name):
        if name != "mitogen":
            raise KeyError(name)
        return np.asarray(self.field_values)


def test_reporter_compartment_amounts_are_converted_before_classification():
    study = WellStudy.from_yaml(EXAMPLE / "study.yaml")
    channel = {
        "nuclear": "nuclear", "ring": "ring",
        "volume_columns": {"nuclear": "nv", "ring": "cv"},
        "calibration": {"ratio": "nuclear/ring", "nuclear_background": 0, "ring_background": 0},
        "threshold": 1, "threshold_bins": {"below": "sg2", "at_or_above": "g1"},
    }
    plan = replace(study.observation, reporter=channel)
    frame = Frame({"ID": [1, 2, 3], "nuclear": [1, 1, 1], "ring": [2, 2, 2],
                   "nv": [500, 2500, 0], "cv": [2000, 2000, 2000]})
    readings = observed._read_channel(frame, plan)
    np.testing.assert_allclose(readings["ratio"], [2, 0.4, np.nan])
    assert readings["valid"].tolist() == [True, True, False]
    with pytest.raises(ValueError, match="volume_columns"):
        replace(plan, reporter={**channel, "volume_columns": {"nuclear": "nv"}})


def test_sampled_reporter_counts_masks_missing_frames_and_field_exit(tmp_path, monkeypatch):
    study = WellStudy.from_yaml(EXAMPLE / "study.yaml")
    plan = replace(study.observation, mode="sampled_fields", fields=(
        FieldOfView(name="F", x=(0, 10), y=(0, 10)),), density=None, sisters=None,
        daughter_followup=None, reporter={"nuclear": "nuclear", "ring": "ring",
            "calibration": {"ratio": "nuclear/ring", "nuclear_background": 0, "ring_background": 0},
            "threshold": 1, "threshold_bins": {"below": "g1", "at_or_above": "sg2"}},
        sample_times_min=(0, 5, 10), baseline_rule="treatment_pre", field_weights={"F": 1},
        count_denominator="visible_nuclei", phase_denominator="classified_nuclei", cell_readouts=())
    study = replace(study, observation=plan)
    case = next(study.resolve())
    monkeypatch.setattr(observed, "BathLedger", Bath)
    t0 = Frame({"ID": [1, 2, 3, 4], "dead": [0, 0, 0, 0],
                "position": [[1, 1, 0], [2, 2, 0], [3, 3, 0], [20, 20, 0]],
                "current_phase": [4, 10, 12, 4], "nuclear": [1, 3, 2, 2], "ring": [2, 2, 0, 2]})
    t1 = Frame({"ID": [1, 2, 3, 4], "dead": [0, 0, 0, 0],
                "position": [[1, 1, 0], [2, 2, 0], [20, 20, 0], [20, 20, 0]],
                "current_phase": [4, 10, 12, 4], "nuclear": [1, 3, 2, 2], "ring": [2, 2, 0, 2]})
    directory = tmp_path / "case"
    (directory / "native").mkdir(parents=True)
    (directory / "native" / "lineage.csv").write_text("event,time,cell_id,daughter_id,phase_index\n")
    predictions = observed.observe_well(study, case, directory, {0: t0, 10: t0, 15: t1})
    with (directory / "channels.csv").open(newline="") as stream:
        channels = list(csv.DictReader(stream))
    assert len(channels) == 12
    assert [float(r["time_min"]) for r in channels] == [0] * 4 + [10] * 4 + [15] * 4
    assert [r["valid"] for r in channels[:4]] == ["True", "True", "False", "True"]
    samples = [row for row in predictions if row["field"] == "sampled"]
    assert [row["available"] for row in samples] == [True, True, False]
    assert samples[0]["visible_nuclei"] == 3
    assert samples[0]["classified_nuclei"] == 2
    assert samples[0]["invalid_readings"] == 1
    assert samples[0]["phase_sg2_count"] == 1
    assert samples[0]["sg2_fraction"] == 0.5
    assert samples[0]["phase_denominator"] == "classified_nuclei"
    assert samples[1]["visible_nuclei"] == 2
    assert samples[1]["relative_population"] == 2 / 3
    assert samples[2]["relative_population"] is None
    with (directory / "observed_lifetimes_F.csv").open(newline="") as stream:
        lifetimes = list(csv.DictReader(stream))
    exited = next(row for row in lifetimes if row["cell_id"] == "3")
    assert exited["end_reason"] == "field_exit"
    assert exited["death_onset_min"] == exited["visible_death_min"] == ""


def test_native_cell_summary_keeps_phases_and_thresholds_independent(tmp_path, monkeypatch):
    study = WellStudy.from_yaml(EXAMPLE / "study.yaml")
    settings = {"columns": ["volume"], "substrates": ["mitogen"], "phases": ["S"], "thresholds": [0.5]}
    reporter = {"nuclear": "nuclear", "ring": "ring",
                "calibration": {"ratio": "nuclear/ring", "nuclear_background": 0, "ring_background": 0},
                "threshold": 1, "threshold_bins": {"below": "g1", "at_or_above": "sg2"}}
    plan = replace(study.observation, density=None, sisters=None, daughter_followup=None, fields=(),
                   cell_readouts=(), reporter=reporter, excluded_ids=(4,), summary=SummaryPlan.read(settings))
    study = replace(study, observation=plan)
    monkeypatch.setattr(observed, "BathLedger", Bath)
    frame = FieldFrame({"ID": [1, 2, 3, 4], "dead": [0, 0, 1, 0], "current_phase": [4, 10, 4, 4],
                        "position": [[10, 10, 0], [90, 90, 0], [90, 90, 0], [90, 90, 0]],
                        "volume": [2, 4, 100, 100], "nuclear": [3, 1, 1, 1], "ring": [4, 0, 1, 1]},
                       [1, 2, 3, 4])
    frame.metadata["cells"] = {"columns": [{"name": "volume", "size": 1, "units": "um3"}]}
    frame.voxel_volumes_um3 = lambda: np.array([2., 1., 1., 1.])
    (tmp_path / "native").mkdir()
    (tmp_path / "native/lineage.csv").write_text("event,time,cell_id,daughter_id,phase_index\n")
    predictions = observed.observe_well(study, next(study.resolve()), tmp_path, {0: frame})
    assert predictions[0]["live_cells"] == 2 and predictions[0]["unclassified"] == 1

    def rows(label):
        with (tmp_path / (label + ".csv")).open() as stream:
            return list(csv.DictReader(stream))

    all_live, s = rows("population")
    assert (all_live["n"], all_live["median"], s["mean"]) == ("2", "3.0", "4.0")
    exposure, = rows("exposure")
    assert float(exposure["bulk"]) == pytest.approx(11 / 5)
    assert exposure["n"] == "2" and float(exposure["mean"]) == 2.5
    phases = {(r["phase"], float(r["threshold"])): r for r in rows("native_phases")}
    assert phases["G1", 1]["below"] == "1" and phases["G1", 0.5]["below"] == "0"
    assert phases["S", 1]["valid"] == "0" and phases["S", 1]["native_live"] == "1"
    with pytest.raises(ValueError, match="scalar"):
        bad = replace(study, observation=replace(plan, summary=SummaryPlan(columns=("unknown",))))
        (tmp_path / "bad/native").mkdir(parents=True)
        (tmp_path / "bad/native/lineage.csv").write_text("time,event,cell_id,daughter_id\n")
        observed.observe_well(bad, next(study.resolve()), tmp_path / "bad", {0: frame})


@pytest.mark.parametrize("setting", [{"columns": "phase"}, {"columns": ["ID"]}, {"thresholds": [float("nan")]},
                                     {"phases": ["unknown"]}, {"substrates": ["O", "O"]}, {"thresholds": [2]}])
def test_invalid_summaries_are_rejected(setting):
    plan = WellStudy.from_yaml(EXAMPLE / "study.yaml").observation
    with pytest.raises(ValueError):
        replace(plan, reporter=None, summary=SummaryPlan.read(setting))


def _cohort_replay():
    mother, excluded, daughter = 2**56 + 1, 2**56 + 2, 2**56 + 3
    events = [Event(1, "division", mother, daughter), Event(3, "phase_change", daughter, 1)]
    history = WellHistory([mother, excluded], [0, 0], events)
    cohort = ObservedCohort("F", excluded_ids=[excluded])
    history.reconcile(0, [mother, excluded], [0, 0])
    cohort.observe(0, [mother, excluded], history)
    history.reconcile(1, [mother, excluded, daughter], [0, 0, 0])
    cohort.observe(1, [mother, excluded, daughter], history)
    history.reconcile(2, [mother, excluded, daughter], [0, 0, 0])
    cohort.observe(2, [mother, excluded], history)
    history.reconcile(3, [mother, excluded, daughter], [0, 0, 0])
    cohort.observe(3, [mother, excluded], history)
    return cohort.finish(3), history


def test_observed_cohort_keeps_generations_exclusions_and_fate_separate():
    rows, history = _cohort_replay()
    assert any(row["cell_id"] == 2**56 + 1 and row["generation"] == 0 and row["end_reason"] == "division"
               for row in rows)
    daughter = next(row for row in rows if row["cell_id"] == 2**56 + 3)
    assert daughter["end_reason"] == "field_exit"
    assert daughter["death_onset_min"] is None
    assert history.life_by_key[2**56 + 3, 1].phase_at(3) == 1
    excluded = next(row for row in rows if row["cell_id"] == 2**56 + 2)
    assert excluded["excluded_reason"] == "excluded_id"
    replay, _ = _cohort_replay()
    assert replay == rows


@pytest.mark.parametrize("discard", [True, False])
def test_post_exchange_field_uses_survivors_for_baseline_and_lineage(tmp_path, monkeypatch, discard):
    study = WellStudy.from_yaml(EXAMPLE / "study.yaml")
    plan = replace(study.observation, mode="sampled_fields", fields=(
        FieldOfView(name="F", x=(0, 10), y=(0, 10)),), sample_times_min=(0, 5),
        exchange_sides={0: "post_exchange"}, density={"pixel_um": 1, "radius_um": 4}, cell_readouts=(), sisters=None,
        daughter_followup=None, reporter=None, baseline_rule="first_frames", baseline_frames=1)
    wash = PlateWash(time=10, remove_suspended=int(discard), remove_unbound=0, remove_attached=0)
    study = replace(study, observation=plan, protocol=replace(study.protocol, plate_washes=(wash,)))
    case = next(study.resolve())

    class CommittedBath(Bath):
        weights = {}

        def sample(self, frame, time):
            if time == 10:
                self.receipts.append(dict(time_min=time, substrate="drug", committed_fmol=0.03,
                                          retained_fmol=0.01, incoming_fmol=0.02))
            return super().sample(frame, time)

    monkeypatch.setattr(observed, "BathLedger", CommittedBath)
    native = tmp_path / "native"
    native.mkdir()
    (native / "lineage.csv").write_text("time,event,cell_id,daughter_id\n" +
                                       ("10,wash_loss,2,\n" if discard else ""))
    (native / "wash_cargo.csv").write_text("time,cell_id,generation,quantity,amount_fmol\n")
    (native / "wash_cells.csv").write_text(
        "time,cell_id,generation,plate_gap_um,plate_attached,dead,discarded\n"
        f"10,2,0,1,0,0,{int(discard)}\n10,1,0,0,1,0,0\n10,3,0,0,1,0,0\n10,4,0,0,1,0,0\n")
    columns = {"ID": [1, 2, 3, 4], "dead": [0]*4, "current_phase": [4, 10, 4, 4],
               "mechanical_radius_um": [1]*4, "nuclear_volume": [4]*4, "pressure": [0]*4,
               "position": [[1, 1, 0], [2, 2, 0], [20, 20, 0], [21, 21, 0]]}
    frames = {t: Frame(columns) for t in (0, 10, 15)}
    if discard:
        frames[15] = Frame({k: v[[0, 2, 3]] for k, v in frames[10].columns.items()})
    for t, frame in frames.items():
        frame.simulation_time = t
    rows = observed.observe_well(study, case, tmp_path, frames)
    counts = [int(row["touching_cells"]) for row in observed.read_rows(tmp_path / "density.csv")
              if row["cell_id"] == "1"]
    assert counts == [1, int(not discard), int(not discard)]
    first, second = [row for row in rows if row["field"] == "sampled"]
    assert first["available"] and first["bath_derived"] and not first["cells_carried"]
    assert first["drug_nM"] == pytest.approx(0.03 / (1000 * case.volume_ml))
    assert first["baseline_count"] == second["population_count"] == 2 - int(discard)
    assert first["sg2_fraction"] == (0 if discard else 0.5)
    assert first["relative_population"] == second["relative_population"] == 1
    assert {row["cell_id"] for row in observed.read_rows(tmp_path / "observed_lifetimes_F.csv")} == (
        {"1"} if discard else {"1", "2"})


def test_post_exchange_sample_is_derived_from_the_matching_receipt():
    study = WellStudy.from_yaml(EXAMPLE / "study.yaml")
    plan = replace(study.observation, mode="sampled_fields", fields=(
        FieldOfView(name="F", x=(0, 10), y=(0, 10)),), sample_times_min=(0,),
        exchange_sides={0: "post_exchange"}, density=None, cell_readouts=())
    study = replace(study, observation=plan)
    case = next(study.resolve())
    rows = observed._select_sampled_rows(study, case, plan, [], [
        {"time_min": 10, "substrate": "drug", "retained_fmol": 0, "incoming_fmol": 0.03},
        {"time_min": 10, "substrate": "mitogen", "retained_fmol": 0, "incoming_fmol": 0.012},
    ])
    field = next(row for row in rows if row["field"] == "F")
    assert field["available"] is False
    assert field["bath_derived"] is True
    assert field["exchange_side"] == "post_exchange"
    assert field["drug_nM"] == 30
    assert field["mitogen_nM"] == 12
    assert field["live_cells"] is None


def test_first_image_after_division_tracks_the_actual_visible_daughter():
    history = WellHistory([5], [False], [Event(1, "division", 5, 6), Event(4, "division", 6, 7)])
    history.reconcile(2, [5, 6], [False, False])
    field = ObservedCohort("A")
    field.observe(2, [6], history)
    history.reconcile(3, [5, 6], [False, False])
    field.observe(3, [], history)
    history.reconcile(5, [5, 6, 7], [False] * 3)
    field.observe(5, [6, 7], history)
    rows = field.finish(5)
    assert len(rows) == 1
    assert rows[0]["cell_id"] == 6
    assert rows[0]["last_visible_min"] == 2
    assert rows[0]["end_min"] == 3
    assert rows[0]["end_reason"] == "field_exit"


def test_sampled_daughters_use_visible_reporter_calls_and_censor_later_true_events(tmp_path, monkeypatch):
    study = WellStudy.from_yaml(EXAMPLE / "study.yaml")
    plan = replace(study.observation, mode="sampled_fields", fields=(
        FieldOfView(name="F", x=(0, 10), y=(0, 10)),), density=None, cell_readouts=(),
        daughter_followup={"latest_birth_min": 5, "age_min": 10}, sample_times_min=(0, 5, 10, 15),
        reporter={"nuclear": "nuclear", "ring": "ring",
                  "calibration": {"ratio": "nuclear/ring", "nuclear_background": 0, "ring_background": 0},
                  "threshold": 1, "threshold_bins": {"below": "sg2", "at_or_above": "g1"}},
        baseline_rule="first_frames", baseline_frames=2)
    study = replace(study, observation=plan, protocol=replace(study.protocol, plated_cells=1, positions=None))
    case = next(study.resolve())
    monkeypatch.setattr(observed, "BathLedger", Bath)
    (tmp_path / "native").mkdir()
    (tmp_path / "native" / "lineage.csv").write_text(
        "event,time,cell_id,daughter_id,phase_index\ndivision,15,1,5,\nphase_change,25,5,,1\n")

    def frame(time):
        born = time >= 15
        return Frame({"ID": [1, 5] if born else [1], "dead": [0, 0] if born else [0],
                      "position": [[1, 1, 0], [20 if time >= 20 else 2, 2, 0]] if born else [[1, 1, 0]],
                      "current_phase": [4, 10 if time == 25 else 4] if born else [4],
                      "nuclear": [1 if time == 25 else 3, 3] if born else [3], "ring": [2, 2] if born else [2]})

    samples = observed.observe_well(study, case, tmp_path, {t: frame(t) for t in (0, 10, 15, 20, 25)})
    pooled = [row for row in samples if row["field"] == "sampled"]
    assert [row["relative_population"] for row in pooled] == [2 / 3, 4 / 3, 2 / 3, 2 / 3]

    def read(name):
        with (tmp_path / name).open() as stream:
            return {r["cell_id"]: r for r in csv.DictReader(stream) if r["generation"] == "1"}

    whole = read("first_daughters.csv")
    sampled = read("observed_first_daughters.csv")
    assert whole["5"]["status"] == "entered_s" and sampled["5"]["status"] == "unknown"
    assert whole["1"]["status"] == "pre_s" and sampled["1"]["status"] == "entered_s"
    tracks = read("observed_lifetimes_F.csv")
    assert tracks["5"]["first_s_bin_min"] == ""
    assert (tracks["1"]["last_g1_min"], tracks["1"]["first_s_bin_min"]) == ("20.0", "25.0")


def test_post_exchange_cell_carry_requires_exact_frame_and_receipt():
    study = WellStudy.from_yaml(EXAMPLE / "study.yaml")
    plan = replace(study.observation, mode="sampled_fields", sample_times_min=(0,),
                   exchange_sides={0: "post_exchange"}, carry_exchange_cells=True)
    case = next(study.resolve())
    frames = [{"time_min": 10, "field": name, "available": True, "population_count": 2, "baseline_count": 2,
               "live_cells": 2, "phase_source": "phase_proxy", "drug_nM": 0} for name in ("well", "central")]
    receipts = [{"time_min": 10, "substrate": "drug", "retained_fmol": 0, "incoming_fmol": 0.03}]
    for before, after, available in ((frames, receipts, True), ([], receipts, False), (frames, [], False)):
        rows = observed._select_sampled_rows(study, case, plan, before, after)
        pooled = next(row for row in rows if row["field"] == "sampled")
        assert pooled["available"] is available
        assert pooled["exchange_side"] == "post_exchange"
        if available:
            assert pooled["cells_carried"] and pooled["bath_derived"]
            assert pooled["drug_nM"] == 30 and pooled["live_cells"] == 2


def _optical_lifetime(cell_id=7, **changes):
    return {"cell_id": str(cell_id), "generation": "1", "start_min": "0", "end_min": "40",
            "outcome": "right_censored", "origin_min": "", "s_entry_min": "4",
            "synthesis_min": "5", "s_exit_min": "35", "commitment_min": "",
            "division_min": "", "death_min": "", "disposal_min": "", **changes}


def _optical_channel(cell_id, time, nuclear, ring):
    return {"cell_id": str(cell_id), "time_min": str(time), "nuclear": str(nuclear), "ring": str(ring)}


def _optical_plan(**changes):
    values = dict(reporter=Reporter(ratio="nuclear/ring", nuclear_background=0, ring_background=0),
                  threshold=0.7, sampling_interval_min=10)
    values.update(changes)
    return ReporterRescoring(**values)


def test_frozen_reporter_channels_rescore_settings_and_keep_native_event_times():
    channels = [_optical_channel(7, 0, 2, 2), _optical_channel(7, 10, 1.5, 2),
                _optical_channel(7, 20, 0.8, 2), _optical_channel(7, 30, 2, 2)]
    base = rescore_reporter_lifetimes([_optical_lifetime()], channels, plan=_optical_plan())[0]
    assert base["optical_crossing_status"] == "interval_censored"
    assert (base["optical_crossing_lower_min"], base["optical_crossing_upper_min"]) == (10, 20)
    assert (base["native_s_entry_min"], base["native_synthesis_min"], base["native_s_exit_min"]) == (4, 5, 35)
    assert base["native_division_min"] is None
    assert (base["optical_minus_native_synthesis_lower_min"],
            base["optical_minus_native_synthesis_upper_min"]) == (5, 15)

    adjusted = rescore_reporter_lifetimes(
        [_optical_lifetime()], channels,
        plan=_optical_plan(reporter=Reporter(ratio="nuclear/ring", nuclear_background=0.9,
                                             ring_background=0.5), threshold=0.75))[0]
    assert adjusted["optical_crossing_status"] == "left_censored"
    assert adjusted["optical_crossing_upper_min"] == 0
    assert (adjusted["native_s_entry_min"], adjusted["native_synthesis_min"],
            adjusted["native_s_exit_min"]) == (4, 5, 35)


def test_reporter_rescoring_counts_missing_frames_and_censoring():
    channels = [_optical_channel(7, 0, 2, 2), _optical_channel(7, 20, 0.5, 2),
                _optical_channel(7, 30, 2, 2)]
    row = rescore_reporter_lifetimes([_optical_lifetime()], channels, plan=_optical_plan())[0]
    assert row["optical_crossing_status"] == "interval_censored"
    assert (row["optical_crossing_lower_min"], row["optical_crossing_upper_min"]) == (0, 20)
    assert row["optical_missing_samples"] == row["optical_missing_between_crossing_frames"] == 1

    lifetimes = [_optical_lifetime(7, end_min="25", outcome="death", death_min="25"),
                 _optical_lifetime(8, end_min="30"), _optical_lifetime(9, end_min="30")]
    channels = [_optical_channel(7, 0, 2, 2), _optical_channel(7, 10, 2, 2),
                _optical_channel(7, 20, 2, 2), _optical_channel(8, 0, 2, 2),
                _optical_channel(8, 10, 2, 2), _optical_channel(8, 20, 2, 2),
                _optical_channel(9, 0, 2, 0)]
    rows = {item["cell_id"]: item for item in rescore_reporter_lifetimes(lifetimes, channels, plan=_optical_plan())}
    assert rows["7"]["optical_crossing_status"] == "competing_event"
    assert rows["7"]["native_death_min"] == 25
    assert rows["8"]["optical_crossing_status"] == "right_censored"
    assert rows["9"]["optical_crossing_status"] == "unobserved"
    assert rows["9"]["optical_invalid_readings"] == 1


def test_reporter_rescoring_accepts_irregular_sampling_and_rejects_ambiguous_settings():
    channels = [_optical_channel(7, 0, 2, 2), _optical_channel(7, 5, 0.5, 2),
                _optical_channel(7, 10, 2, 2)]
    plan = _optical_plan(sampling_interval_min=None, sample_times_min=(0, 5, 10))
    row = rescore_reporter_lifetimes([_optical_lifetime()], channels, plan=plan)[0]
    assert row["optical_crossing_upper_min"] == 5
    with pytest.raises(ValueError, match="interval or explicit"):
        _optical_plan(sample_times_min=(0, 10))
    with pytest.raises(ValueError, match="strictly increasing"):
        _optical_plan(sampling_interval_min=None, sample_times_min=(10, 0))


def test_reporter_rescoring_joins_reused_ids_by_active_lifetime_and_handles_empty_channels():
    lives = [_optical_lifetime(7, generation="0", end_min="10", outcome="division", division_min="10"),
             _optical_lifetime(7, generation="1", start_min="10", end_min="20")]
    channels = [_optical_channel(7, 0, 2, 2), _optical_channel(7, 10, 0.5, 2)]
    rows = rescore_reporter_lifetimes(lives, channels, plan=_optical_plan())
    assert [row["optical_crossing_status"] for row in rows] == ["competing_event", "left_censored"]
    assert [row["native_division_min"] for row in rows] == [10, None]

    unseen = rescore_reporter_lifetimes([_optical_lifetime(8)], [], plan=_optical_plan())[0]
    assert unseen["optical_crossing_status"] == "unobserved"
    assert unseen["optical_valid_samples"] == 0
def test_local_field_observation_uses_each_cell_native_voxel_and_reports_mM(tmp_path, monkeypatch):
    study = WellStudy.from_yaml(EXAMPLE / "study.yaml")
    fields = tuple(FieldOfView(name=name, x=x, y=y) for name, x, y in (
        ("southwest", (0, 50), (0, 50)), ("southeast", (50, 100), (0, 50)),
        ("northwest", (0, 50), (50, 100)), ("northeast", (50, 100), (50, 100))))
    plan = replace(study.observation, fields=fields, density=None, sisters=None, cell_readouts=(),
                   local_field_substrates=("mitogen",))
    study = replace(study, observation=plan)
    case = next(study.resolve())
    monkeypatch.setattr(observed, "BathLedger", Bath)
    frame = FieldFrame({"ID": [11, 12, 13, 14], "dead": [0, 0, 0, 0],
                        "position": [[25, 25, 0], [75, 25, 0], [25, 75, 0], [75, 75, 0]],
                        "current_phase": [4, 4, 10, 10]}, [1, 2, 3, 4])
    (tmp_path / "native").mkdir()
    (tmp_path / "native" / "lineage.csv").write_text("event,time,cell_id,daughter_id,phase_index\n")
    observed.observe_well(study, case, tmp_path, {0: frame})
    with (tmp_path / "local_fields.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [(row["field"], int(row["cell_id"]), float(row["concentration_mM"])) for row in rows] == [
        ("southwest", 11, 1e-6), ("southeast", 12, 2e-6),
        ("northwest", 13, 3e-6), ("northeast", 14, 4e-6)]


def test_spatially_binned_contact_counts_match_pairwise_sphere_contacts():
    positions = np.asarray([[0, 0, 0], [2, 0, 0], [2.5, 0, 0], [6, 0, 0], [-2, 1, 0], [20, 0, 0]])
    radii = np.asarray([1, 1, 0.5, 1.5, 1, 1])
    expected = np.asarray([
        sum(np.dot(positions[i] - positions[j], positions[i] - positions[j]) <= (radii[i] + radii[j]) ** 2
            for j in range(len(radii)) if i != j)
        for i in range(len(radii))
    ])
    np.testing.assert_array_equal(observed.touching_counts(positions, radii), expected)
