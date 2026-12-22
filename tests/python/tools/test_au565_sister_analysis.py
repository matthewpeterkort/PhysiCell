import csv

import pytest

from examples.flat_well import au565_sister_analysis as analysis


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def released_rows(dose, *, cell_offset=0, outcome_a="death", outcome_b="censor", duration=48):
    base = dict(dose_nM=dose, plate="P1", file="F1", lineage="L1", founder=0,
                recorded_daughters=0)
    rows = [dict(base, phase="G1", duration_hours=1, outcome="advance", phase_entry_hours=0,
                 generation=0, recorded_daughters=0, cell_index=cell_offset, parent_index=""),
            dict(base, phase="SG2", duration_hours=1, outcome="advance", phase_entry_hours=1,
                 generation=0, recorded_daughters=2, cell_index=cell_offset, parent_index="")]
    for index, event in ((cell_offset + 1, outcome_a), (cell_offset + 2, outcome_b)):
        rows.append(dict(base, phase="G1", duration_hours=duration, outcome=event, phase_entry_hours=2,
                         generation=1, recorded_daughters=0, cell_index=index, parent_index=cell_offset))
    return rows


def test_released_dose_is_explicit_and_censor_at_cutoff_is_alive(tmp_path):
    path = tmp_path / "intervals.csv"
    rows = released_rows(0) + released_rows(10)
    write_csv(path, ("dose_nM", "plate", "file", "lineage", "founder", "phase", "duration_hours",
                     "outcome", "phase_entry_hours", "generation", "recorded_daughters", "cell_index",
                     "parent_index"), rows)

    data = analysis.read_released(path, dose_nM=10)
    pairing = analysis.pair_daughters(data.daughters, expected_keys=data.expected_pair_keys)

    assert len(pairing.pairs) == 1
    assert [daughter.outcome for daughter in pairing.pairs[0].daughters] == ["dead", "alive_undivided"]
    assert pairing.pairs[0].daughters[0].dose_nM == 10
    assert len(analysis.read_released(path, dose_nM=0).daughters) == 2


def test_released_early_censor_is_unknown_not_alive(tmp_path):
    path = tmp_path / "intervals.csv"
    rows = released_rows(10, outcome_a="censor", outcome_b="censor", duration=12)
    write_csv(path, ("dose_nM", "plate", "file", "lineage", "founder", "phase", "duration_hours",
                     "outcome", "phase_entry_hours", "generation", "recorded_daughters", "cell_index",
                     "parent_index"), rows)

    data = analysis.read_released(path, dose_nM=10)

    assert [daughter.outcome for daughter in data.daughters] == ["unknown", "unknown"]
    assert all(daughter.censor_reason == "early_censor" for daughter in data.daughters)


def test_pair_builder_counts_missing_sisters_and_rejects_birth_mismatch():
    from physicell.lineage import SisterDaughter, pair_daughters

    first = SisterDaughter("x", 10, "P", "F", "family", "m", 0, "a", 1, 20, 2880,
                           "dead", event_times=(("death", 40),))
    incomplete = pair_daughters([first], expected_keys=[first.pair_key, ("x", 10, "P", "F", (),
                                                                           "empty", "z", 0, 1)])
    assert incomplete.missing_sisters == 3
    assert sorted(len(group.daughters) for group in incomplete.incomplete) == [0, 1]

    second = SisterDaughter("x", 10, "P", "F", "family", "m", 0, "b", 1, 21, 2880,
                            "alive_undivided")
    with pytest.raises(ValueError, match="equal birth times"):
        pair_daughters([first, second])


def test_simulation_joins_by_id_and_generation_keeps_cutoff_fates_and_timing(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    write_csv(run / "lifetimes.csv",
              ("cell_id", "generation", "start_min", "parent_id", "parent_generation", "left_censored",
               "founder", "end_min", "outcome", "origin_min", "s_entry_min", "synthesis_min", "s_exit_min",
               "age_at_s_min", "commitment_min", "death_min", "disposal_min", "division_min",
               "death_model_index"),
              [dict(cell_id=0, generation=0, start_min=0, founder=0, end_min=3000,
                    outcome="division", division_min=3000),
               dict(cell_id=1, generation=1, start_min=3000, parent_id=0, parent_generation=0, founder=0,
                    end_min=6000, outcome="division", s_entry_min=3100, synthesis_min=3110, s_exit_min=3500,
                    division_min=6000),
               dict(cell_id=2, generation=1, start_min=3000, parent_id=0, parent_generation=0, founder=0,
                    end_min=5880, outcome="death", s_entry_min=3120, synthesis_min=3125, death_min=5880),
               dict(cell_id=1, generation=2, start_min=6000, parent_id=1, parent_generation=1, founder=0,
                    end_min=6400, outcome="death", death_min=6400)])
    write_csv(run / "first_daughters.csv",
              ("cell_id", "generation", "mother_id", "mother_generation", "birth_min", "age_min", "status"),
              [dict(cell_id=1, generation=1, mother_id=0, mother_generation=0, birth_min=3000, age_min=2880,
                    status="entered_s"),
               dict(cell_id=2, generation=1, mother_id=0, mother_generation=0, birth_min=3000, age_min=2880,
                    status="dead")])
    write_csv(run / "channels.csv", ("cell_id", "time_min", "nuclear", "ring", "ratio"),
              [dict(cell_id=1, time_min=3000, ratio=2), dict(cell_id=1, time_min=3100, ratio=.5),
               dict(cell_id=2, time_min=3000, ratio=.5)])
    (run / "study.json").write_text('{"protocol":{"treatment_min":1440}}', encoding="utf-8")

    data = analysis.read_simulation(run, dose_nM=10, reporter_threshold=1)
    by_id = {daughter.cell_id: daughter for daughter in data.daughters}
    pairing = analysis.pair_daughters(data.daughters)

    assert analysis.outcome_counts(data)["one_died"] == 1
    assert analysis.outcome_counts(data)["different_outcomes"] == 1
    assert by_id["1"].outcome == "alive_undivided"  # Its division occurs after the 48 h cutoff.
    assert by_id["2"].outcome == "dead"  # Death at the cutoff is included.
    assert by_id["1"].birth_min == 1560  # Matching windows use time since treatment, not plating.
    assert by_id["1"].event_time("reporter_crossing") == 1660
    assert by_id["1"].reporter_left_censored is False
    assert by_id["2"].reporter_left_censored is True
    assert len(pairing.pairs) == 1
    path = run / "first_daughters.csv"
    rows = path.read_text().splitlines(keepends=True)
    for missing in (1, 2):
        path.write_text("".join(rows[:-missing]))
        counts = analysis.outcome_counts(analysis.read_simulation(run, dose_nM=10))
        assert counts["expected_pairs"] == 1
        assert counts["scored_pairs"] == 0
        assert counts["missing_sisters"] == missing


def test_matching_shuffle_and_family_bootstrap_are_deterministic():
    from physicell.lineage import SisterDaughter, pair_daughters

    daughters = []
    for family, mother, outcomes in (("A", "m1", ("dead", "dead")),
                                     ("B", "m2", ("dead", "alive_undivided")),
                                     ("C", "m3", ("alive_undivided", "alive_undivided"))):
        for index, outcome in enumerate(outcomes):
            daughters.append(SisterDaughter("released", 10, "P", "F", family, mother, 0,
                                            family + str(index), 1, 100, 2880, outcome))
    pairs = pair_daughters(daughters).pairs
    contrasts = analysis._matching_rows(pairs, 360)
    rows = list(contrasts)
    assert sum(row["scored_pairs"] for row in rows) == 3
    assert sum(row["deaths_observed"] for row in rows) == 3
    first = list(analysis._shuffle_rows(pairs, replicates=8, seed=91, birth_bin_min=360))
    second = list(analysis._shuffle_rows(pairs, replicates=8, seed=91, birth_bin_min=360))
    assert first == second
    boot_a = list(analysis._bootstrap_rows(pairs, replicates=40, seed=11, birth_bin_min=360))
    boot_b = list(analysis._bootstrap_rows(pairs, replicates=40, seed=11, birth_bin_min=360))
    assert boot_a == boot_b
    assert boot_a[0]["founder_families"] == 3


