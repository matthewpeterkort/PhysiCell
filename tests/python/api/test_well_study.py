import csv
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml
from physicell import CellPlate, InlinePositions, MembraneExchange, Model, ReactionRegulator
from physicell.cli import main
from physicell.experiments import StudySet
from physicell.lineage import Event, WellHistory, sister_contrasts
from physicell.microscopy import (
    Reporter,
    aligned_values,
    fiber_counts,
    labeled_forks,
    marker_counts,
    maternal_mean,
    nuclear_coverage,
    project_nuclei,
)
from physicell.study import ObservationPlan, ReplicateInput, WellStudy
from physicell.study_profiles import Profile, canonical, fingerprint, read_input
from physicell.study_scoring import score_study

EXAMPLE = Path(__file__).resolve().parents[3] / "examples" / "flat_well"


def test_paired_experiment_needs_only_one_yaml(tmp_path):
    (tmp_path / "study.yaml").write_bytes((EXAMPLE / "study.yaml").read_bytes())
    study = WellStudy.from_yaml(tmp_path / "study.yaml")
    cases = list(study.resolve())
    assert [case.well.name for case in cases] == ["vehicle", "exposure"]
    assert set(cases[0].inputs) == {"study.yaml"}
    assert cases[0].positions == "inline"
    assert cases[0].plating_sha256 == cases[1].plating_sha256
    plate = cases[0].model.settings["initial_conditions"]["cell_positions"]
    assert plate["cells"] == study.protocol.positions.cells
    assert "filename" not in plate
    chemistry = cases[0].model.get_cell_type("epithelial").phenotype.intracellular_chemistry
    assert "first_phosphate" in {reaction.name for reaction in chemistry.reactions}


def test_au565_dose_series_resolves_matched_wells_at_both_scales():
    series = StudySet.from_yaml(f"{EXAMPLE}/profiles/pilot/experiment.yaml#au565-gemcitabine-series")
    for arm, plated_cells in (("pilot", 64), ("full", 25_000)):
        study = series.arm(arm)
        cases = list(study.resolve())
        assert len(cases) == 24
        assert all(case.plated_cells == plated_cells for case in cases)
        assert len(study.observation.sample_times_min) == 190
        assert 2880 not in study.observation.sample_times_min
        assert 2910 not in study.observation.sample_times_min
        for replicate, seed in (("1", 17), ("2", 29), ("3", 53)):
            matched = [case for case in cases if case.well.replicate == replicate]
            assert [case.well.doses_nM["drug"] for case in matched] == [0, 0.25, 1, 2.5, 5, 10, 30, 100]
            assert {case.seed for case in matched} == {seed}
            assert {case.well.control for case in matched} == {matched[0].well.name}
            assert {case.plating_sha256 for case in matched} == {matched[0].plating_sha256}
        assert study.protocol.end_min == 7200
        assert {case.model.settings["overall"]["max_time"] for case in cases} == {7199.5}


def test_asynchronous_plate_keeps_the_same_cohort_and_scales_copied_dna():
    series = StudySet.from_yaml(f"{EXAMPLE}/profiles/pilot/experiment.yaml#au565-gemcitabine-series")
    opening = series.arm("opening")
    plate = opening.protocol.positions
    assert opening.observation.exchange_sides == {"0": "post_exchange"}
    assert opening.observation.sample_times_min[-1] == 720
    with pytest.raises(ValueError, match="positive"):
        replace(plate, g1_min=0)

    def rows(study):
        small = replace(study, protocol=replace(study.protocol, plated_cells=64))
        case = next(small.resolve())
        data = case.model.settings["initial_conditions"]["cell_positions"]["csv_data"]
        return list(csv.DictReader(data.splitlines()))

    reference = rows(opening)
    altered = rows(series.arm("template-load"))
    assert {int(row["phase_index"]) for row in reference} >= {0, 1, 2}
    for before, after in zip(reference, altered, strict=True):
        for key in ("x", "y", "phase_index", "phase_elapsed", "pool_fmol.p27", "pool_fmol.loaded_MCM"):
            assert before[key] == after[key]
        phase = int(before["phase_index"])
        fraction = float(before["replication_fraction"]) if phase == 1 else int(phase > 1)
        assert float(before["dna_nucleotide_fmol"]) == pytest.approx(fraction * 6e9 * 0.41 / 602214076)
        assert float(after["dna_nucleotide_fmol"]) == pytest.approx(fraction * 11028550000 * 0.41 / 602214076)
        assert float(before["pool_fmol.MCM"]) + float(before["pool_fmol.loaded_MCM"]) == pytest.approx(0.0002)


def test_pilot_named_carrier_override_keeps_the_primary_unchanged():
    suite = StudySet.from_yaml(f"{EXAMPLE}/profiles/pilot/experiment.yaml#carrier-controls")

    def carriers(arm):
        model = next(suite.arm(arm).resolve()).model
        cell = model.get_cell_type("epithelial")
        return next(exchange.carriers for exchange in cell.phenotype.metabolism.membrane
                    if exchange.substrate == "drug")

    primary_only = carriers("primary-only")
    both = carriers("both")
    assert primary_only["primary"] == both["primary"]
    assert primary_only["secondary"].capacity_fmol_per_min == 0
    assert both["secondary"].capacity_fmol_per_min > 0


def test_named_plate_keeps_missing_values_distinct_from_zero(tmp_path):
    plate = CellPlate(cells=[
        {"position_um": [10, 0, 0]},
        {"position_um": [20, 0, 0], "phase_elapsed_min": 0, "pools_fmol": {"dCTP": 0}},
    ], defaults={"cell_type": "epithelial"})
    rows = list(csv.DictReader(plate.csv_text().splitlines()))
    assert [row["phase_elapsed"] for row in rows] == ["", "0"]
    assert [row["pool_fmol.dCTP"] for row in rows] == ["", "0"]
    with pytest.raises(ValueError, match=r"cells\[1\].*Unknown cell field 'positon_um'"):
        CellPlate(cells=[{"positon_um": [0, 0, 0]}], defaults={"cell_type": "epithelial"})
    source = tmp_path / "study.yaml"
    text = (EXAMPLE / "study.yaml").read_text()
    data = yaml.safe_load(text)
    data["protocol"]["positions"] = {"plate": "missing"}
    source.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="Unknown plate"):
        WellStudy.from_yaml(source)
    data["plates"]["invalid"] = {"defaults": {"cell_type": "epithelial"}, "cells": [{"position_um": [1, 2]}]}
    data["records"] = {}
    source.write_text(yaml.safe_dump(data))
    with pytest.raises(SystemExit) as failure:
        main(["validate", str(source), "--all-records"])
    assert "plates.invalid: cells[1]" in str(failure.value)
    assert "position_um requires exactly 3 coordinates" in str(failure.value)
    assert "Unknown plate 'missing'" in str(failure.value)


def test_experiment_environment_clocks_pathways_and_scheduled_plates(tmp_path):
    source = tmp_path / "study.yaml"
    data = yaml.safe_load((EXAMPLE / "study.yaml").read_text())
    data["condition"].setdefault("parameters", {})["pathway_rate"] = {
        "quantity": "Pore assembly rate", "compartment": "mitochondria", "units": "1/min",
        "values": [0.005], "evidence": data["protocol"]["evidence"],
    }
    reaction = next(r for r in data["pathways"]["epithelial"]["mitochondrial-apoptosis"]["reactions"]
                    if r["name"] == "assemble_pore")
    reaction["rate"] = {"parameter": "pathway_rate", "units": "1/min"}
    data["plates"]["late"] = {
        "defaults": {"cell_type": "epithelial"},
        "cells": [{"position_um": [40, 40, 0], "volume_um3": 1600}],
    }
    data["protocol"]["cell_insertions"] = [{"time_min": 15, "positions": {"plate": "late"}}]
    alternative_environment = yaml.safe_load(yaml.safe_dump(data["environment"]))
    alternative_environment["substrates"][0]["physical_parameter_set"]["diffusion_coefficient"] = 10
    data["records"] = {"controls": {
        "study": "study.yaml",
        "arms": {"disabled": {"protocol": {"cell_insertions": []},
                              "environment": alternative_environment,
                              "numerics": {"diffusion_step_min": 0.5},
                              "parameters": {"pathway_rate": [0, "1/min"]}}},
    }}
    source.write_text(yaml.safe_dump(data))

    def settings(study):
        return next(study.resolve()).model.settings

    study = WellStudy.from_yaml(source)
    baseline = settings(study)
    assert [field["name"] for field in baseline["microenvironment_setup"]["substrates"]] == ["mitogen", "drug"]
    assert baseline["overall"]["dt_diffusion"] == 1
    schedule = baseline["cell_insertions"]
    assert schedule == [{
        "time": 15, "cells": tuple(data["plates"]["late"]["cells"]), "defaults": {"cell_type": "epithelial"},
    }]
    control = settings(StudySet.from_yaml(f"{source}#controls").arm("disabled"))
    assert "cell_insertions" not in control
    assert control["overall"]["dt_diffusion"] == 0.5
    assert control["overall"]["dt_mechanics"] == 1
    assert control["microenvironment_setup"]["substrates"][0]["physical_parameter_set"]["diffusion_coefficient"] == 10
    for model, rate in ((baseline, 0.005), (control, 0)):
        network = model["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
        assert next(r["rate"] for r in network["reactions"] if r["name"] == "assemble_pore") == rate

    copy = tmp_path / "resolved-study.yaml"
    study.write_yaml(copy)
    assert settings(WellStudy.from_yaml(copy)) == baseline
    data["pathways"]["unknown"] = data["pathways"]["epithelial"]
    source.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match=r"pathways\.unknown"):
        WellStudy.from_yaml(source)


def test_whole_file_validation_can_check_resolved_models_natively(tmp_path, monkeypatch, capsys):
    from subprocess import CompletedProcess

    source = tmp_path / "study.yaml"
    data = yaml.safe_load((EXAMPLE / "study.yaml").read_text())
    data.pop("records")
    source.write_text(yaml.safe_dump(data))
    executable = tmp_path / "project_gpu"
    executable.touch()
    checked = []

    def native(arguments, *, capture_output, text):
        binary, option, path = arguments
        assert (binary, option) == (executable, "--validate")
        assert capture_output and text
        model = yaml.safe_load(path.read_text())
        cells = model["initial_conditions"]["cell_positions"]["cells"]
        assert len(cells) == 4
        checked.append(path)
        return CompletedProcess(arguments, 0)

    monkeypatch.setattr("physicell.cli.subprocess.run", native)
    main(["validate", str(source), "--all-records", "--executable", str(executable)])
    assert "2 model inputs in Python and native host setup" in capsys.readouterr().out
    assert len(checked) == 2 and all(not path.exists() for path in checked)


def test_shared_inline_profile_pins_its_experiment(tmp_path):
    source = tmp_path / "study.yaml"
    source.write_bytes((EXAMPLE / "study.yaml").read_bytes())
    user = tmp_path / "consumer.yaml"
    invalid = yaml.safe_load(source.read_text())
    invalid["cell"] = "study.yaml#unknown"
    user.write_text(yaml.safe_dump(invalid))
    with pytest.raises(ValueError, match="Unknown YAML record"):
        WellStudy.from_yaml(user)
    name, checksum, profile = Profile.read_reference(tmp_path, "study.yaml#cell")
    assert name == source.name
    assert checksum == fingerprint(source)
    assert "study.yaml#cell:" in profile.location(0, "/cell_definitions/epithelial")


def test_additional_profile_keeps_base_inputs_and_records_both_enzyme_controls():
    source = EXAMPLE / "study.yaml#dctp-turnover"
    baseline = WellStudy.from_yaml(EXAMPLE / "study.yaml")
    study = baseline.with_profile(source)
    cases = list(study.resolve())
    assert len(cases) == 4
    assert {case.coverage["resolved"]["active_DCTPP1"] for case in cases} == {0, 0.0001}
    for case in cases:
        assert case.inputs[str(EXAMPLE / "study.yaml")] == fingerprint(source)
        network = case.model.get_cell_type("epithelial").phenotype.intracellular_chemistry
        reaction = next(r for r in network.reactions if r.name == "dCTP_hydrolysis")
        assert reaction.reactants == {"dCTP": 1}
        assert reaction.products == {"dCMP": 1, "pyrophosphate": 1}
        assert network.replication.analog == "dFdCTP"
    assert len(list(baseline.resolve())) == 2


def test_profile_roundtrip_transport_units_and_alternative_compound(tmp_path):
    study = WellStudy.from_yaml(EXAMPLE / "study.yaml")
    control, drug = study.resolve()
    assert control.seed == drug.seed
    native = drug.model.settings
    first = native["medium_schedule"][:2]
    assert first[0] == {"time": 10, "substrate": "drug", "fraction": 1, "concentration": 0.0001}
    assert first[1]["time"] == first[0]["time"]
    assert control.model.settings["medium_schedule"][0]["concentration"] == 0
    model = tmp_path / "model.yaml"
    model.write_text(drug.model.to_yaml())
    cell = Model.from_yaml(model).get_cell_type("epithelial")
    network = cell.phenotype.intracellular_chemistry
    assert network.intrinsic_apoptosis.mode == "observe"
    assert network.replication.forks.target_fmol == pytest.approx(6e9 * 0.41 / 602214076)
    assert network.replication.forks.stall_per_analog == 0.2
    assert network.replication.rate_fmol_per_min is None
    cell.configure(intracellular_chemistry=network)
    assert cell.phenotype.intracellular_chemistry == network
    assert drug.coverage["status"] == "open"
    assert "influx" in drug.coverage["locations"]
    for kin, kout in ((0, 0), (0, 1), (1, 0)):
        assert MembraneExchange(substrate="drug", kin=kin, kout=kout, transport_only=True).kin == kin
    profiles = EXAMPLE / "profiles"
    other = replace(study, compound=Profile.read(read_input(profiles.parent / "study.yaml#palbociclib-compound")),
                    condition=Profile.read(read_input(profiles.parent / "study.yaml#palbociclib-condition")))
    model = next(other.resolve()).model
    network = model.get_cell_type("epithelial").phenotype.intracellular_chemistry
    assert network.replication.analog is None
    assert "drug_binding" in {r.name for r in network.reactions}
    assert "dFdCTP" not in model.to_yaml()


def test_reject_ambiguous_or_unresolved_inputs_and_keep_all_supported_values():
    study = WellStudy.from_yaml(EXAMPLE / "study.yaml")
    def changed(**kw):
        profile = replace(study.condition, **kw)
        return list(replace(study, condition=profile).resolve())

    params = study.condition.parameters
    influx = params["influx"]
    with pytest.raises(ValueError, match="Unit conflict"):
        changed(parameters={**params, "influx": replace(influx, units="nM")})
    with pytest.raises(ValueError, match="Unused"):
        changed(parameters={**params, "orphan": influx})
    with pytest.raises(ValueError, match="Conflicting settings"):
        changed(settings={"overall": {"dt_diffusion": 0.5}})
    with pytest.raises(ValueError, match="Unresolved input"):
        changed(parameters={**params, "influx": replace(influx, values=(), evidence=replace(influx.evidence, status="unknown"))})
    variants = changed(parameters={**params, "influx": replace(influx, values=(0, 10, 20))})
    assert [v.coverage["resolved"]["influx"] for v in variants] == [0, 0, 10, 10, 20, 20]
    with pytest.raises(ValueError, match="matched zero-dose"):
        replace(study.protocol, wells=study.protocol.wells[1:])
    with pytest.raises(ValueError, match="batched"):
        replace(study.protocol, exchanges=study.protocol.exchanges * 2)
    with pytest.raises(ValueError, match="units"):
        ReactionRegulator(source="stalled_forks", units="lesions", half=1, hill=1, effect="activate")
    network = variants[0].model.get_cell_type("epithelial").phenotype.intracellular_chemistry
    with pytest.raises(ValueError, match="inventory"):
        replace(network, intrinsic_apoptosis=replace(network.intrinsic_apoptosis, apaf="pro9", pro9="Apaf"))
    with pytest.raises(ValueError, match="Collapse requires"):
        replace(network.replication.forks, collapse_per_min=0.1)
    with pytest.raises(ValueError, match="execution|Execution"):
        replace(network, replication=replace(network.replication, death_rate_per_stress=1),
                intrinsic_apoptosis=replace(network.intrinsic_apoptosis, mode="last_site_cleavage", target_sites=1))


def test_event_lifetimes_reconcile_ongoing_id_insertions_and_disposal():
    cell = 2**56 + 1
    history = WellHistory([cell], [0], [
        Event(1, "division", cell, cell + 1), Event(1, "insertion", cell + 2),
        Event(1.5, "apoptosis_commitment", cell), Event(2, "death_onset", cell, 0),
        Event(2.5, "origin_firing", cell + 1), Event(3, "phase_change", cell + 1, 1),
        Event(3, "loss", cell), Event(4, "loss", cell + 2),
    ])
    assert history.reconcile(1, [cell, cell + 1], [0, 0])["live"] == 2
    history.field_crossings("F", [cell, cell + 1])
    assert history.reconcile(2, [cell, cell + 1, cell + 2], [1, 0, 0])["live"] == 2
    assert history.field_crossings("F", [cell])[2] == {(cell + 1, 1)}
    assert history.reconcile(3, [cell + 1, cell + 2], [0, 0])["live"] == 2
    end = history.reconcile(4, [cell + 1], [0])
    assert end["live"] == end["death_onset"] == end["corpse_removal"] == end["live_removal"] == 1
    mother, first, sister, added = history.tracks
    assert first.parent == sister.parent == mother.key
    assert first.cell == mother.cell and first.generation == 1
    assert first.commitment < first.death < first.removal
    assert sister.outcome(4, synthesis_phase=1)["age_at_s_min"] == 2
    assert sister.outcome(4, synthesis_phase=1)["outcome"] == "right_censored"
    assert added.death is None and added.removal == 4
    daughters = history.first_daughters(anchor=0, latest_birth=1, age=3, synthesis_phase=1)
    assert [d["status"] for d in daughters] == ["dead", "entered_s"]
    with pytest.raises(ValueError, match="disagree"):
        history.reconcile(5, [], [])


def test_images_keep_units_borders_overlap_and_lifetime_boundaries():
    centers = [(10, 10), (13, 10), (1, 1)]
    mask, areas = project_nuclei((25, 25), centers, [1, 1, 1], pixel_um=0.5)
    rho = nuclear_coverage(mask, centers, areas, radius_um=3, pixel_um=0.5)
    visible = mask[4:17, 4:20].sum() - areas[0]
    assert 0 < visible < areas[1]
    assert rho[0] == pytest.approx(visible / (36 * math.pi))
    assert np.isnan(rho[2])
    isolated, area = project_nuclei((40, 40), [(20, 20)], [1], pixel_um=0.25)
    assert nuclear_coverage(isolated, [(20, 20)], area, radius_um=3, pixel_um=0.25).item() == 0
    times = np.arange(0, 210, 30)
    assert maternal_mean(times, np.arange(7), division=180, window=180, interval=30) == 2.5
    assert math.isnan(maternal_mean(times[1:], times[1:], division=180, window=180, interval=30))
    reporter = Reporter(ratio="nuclear/ring", nuclear_background=2, ring_background=1)
    data = reporter.image([[6, 6], [3, 3]], [[1, 1], [0, 0]], [[0, 0], [1, 1]])
    assert data["ratio"] == 2 and data["nuclear"] == 6
    assert replace(reporter, ratio="ring/nuclear").measure(6, 3)["ratio"] == 0.5
    assert np.isnan(reporter.measure(6, 1)["ratio"])
    aligned = aligned_values(times, times, birth=90, onset=120, offsets=[-60, 0, 60], end=150)
    np.testing.assert_allclose(aligned, [np.nan, 120, np.nan])
    np.testing.assert_array_equal(marker_counts([0, 1, 3, 5], [(1, 1, 0, 1, True), (2, 1, 0, 3, True),
        (8, 8, 0, None, False)], appearance_delay=1, persistence=2, resolution_um=1), [0, 1, 1, 0])


def test_fiber_and_sister_denominators():
    def frame(t, active, stopped, fired, restarted):
        return dict(time=t, active_forks=active, stalled_forks=stopped, fired_origins=fired,
                    restarted_forks=restarted, collapsed_forks=0, completed_forks=0)
    cohort = list(labeled_forks([frame(0, 10, 0, 5, 0), frame(1, 4, 6, 5, 0), frame(2, 11, 3, 7, 3)], substep_min=1))
    assert cohort[-1]["fraction_restarted"] == 0.3
    assert cohort[-1]["new_origins"] == 2
    assert fiber_counts(pulse_start=0, pulse_end=2, active_at_start=10, stalled=3, restarted=3,
                        new_origins=2)["origins_per_min"] == 1
    rows = [dict(well="A", generation=1, start_min=0, end_min=60, parent_id=i, parent_generation=0,
                 maternal_coverage=0.2, founder=i, age_at_s_min=s, outcome="right_censored")
            for i, s in ((1, 10), (1, None), (2, 20), (2, 25))]
    results = list(sister_contrasts(rows, birth_bin_min=60, density_bin=0.1, age_min=30))
    assert [r["sister_disagreement"] for r in results] == [1, 0]
    assert [r["unrelated_disagreement"] for r in results] == [0.5, 0.5]


def test_scoring_keeps_missing_data_and_envelopes_without_modifying_predictions(tmp_path):
    manifest = {"protocol": {"wells": [{"name": "A", "replicate": "R", "doses_nM": {"drug": 5}}]},
                "observation": {"metrics": ["live_cells"], "holdouts": ["A"], "bands": {}},
                "seeds": [1], "cases": [{"variant": 0, "well": "A", "seed": 1},
                                          {"variant": 1, "well": "A", "seed": 2},
                                          {"variant": 1, "well": "A", "seed": 3}], "diagnostic": True}
    (tmp_path / "study.json").write_text(canonical(manifest))
    path = tmp_path / "predictions.csv"
    path.write_text("well,field,minutes_since_dosing,variant,seed,live_cells\n"
                    "A,well,0,0,1,2\nA,well,0,1,2,5\nA,well,0,1,3,7\n")
    receipt = {"study_sha256": fingerprint(tmp_path / "study.json"), "predictions_sha256": fingerprint(path)}
    (tmp_path / "complete.json").write_text(canonical(receipt))
    for value in ("2", "42"):
        observed = tmp_path / "targets.csv"
        observed.write_text("well,field,minutes_since_dosing,metric,observed\n"
                            f"A,well,0,live_cells,{value}\nA,well,30,live_cells,\n")
        output = score_study(tmp_path, observed, tmp_path / value)
        with output.open() as stream:
            rows = list(csv.DictReader(stream))
        assert [r["status"] for r in rows] == ["descriptive"] * 2 + ["missing_observation"] * 2
        assert rows[0]["use"] == "reserved" and rows[0]["seed_sd"] == ""
        assert fingerprint(path) == receipt["predictions_sha256"]
        with (output.parent / "envelope.csv").open() as stream:
            row = next(csv.DictReader(stream))
            assert (float(row["min_prediction"]), float(row["max_prediction"])) == (2, 6)


def test_published_enzyme_inputs_are_compartment_specific_and_exclude_inactive_enzyme(tmp_path):
    from chemistry_fixtures import dck_model

    model = dck_model(tmp_path / "assay.csv")
    network = model.get_cell_type("compartment").phenotype.intracellular_chemistry
    activation, = network.reactions
    assert activation.catalyst == "dCK" and activation.driver == "parent"
    assert activation.rate == pytest.approx(34.2) and activation.half_mM == pytest.approx(0.0467)
    with pytest.raises(ValueError, match="catalyst"):
        replace(activation, catalyst="parent")
    with pytest.raises(ValueError, match="internal catalyst"):
        replace(network, reactions=[replace(activation, catalyst="missing")])


def test_gas_exchange_compiles_to_exact_relaxation_after_medium_change():
    from physicell.study import GasTransfer

    base = WellStudy.from_yaml(EXAMPLE / "study.yaml")
    depth = base.protocol.volumes_ml[0] * 1e12 / base.protocol.area_um2
    gas = GasTransfer(substrate="mitogen", equilibrium_nM=80, interval_min=5,
                      velocity_um_per_min=math.log(2) * depth / 5)
    study = replace(base, protocol=replace(base.protocol, gas_transfer=(gas,)))
    schedule = next(study.resolve()).model.settings["medium_schedule"]
    pulses = [row for row in schedule if row["substrate"] == "mitogen"]
    assert len(pulses) == 48
    assert pulses[0]["fraction"] == pytest.approx(0.5)
    assert pulses[2]["time"] == 10 and pulses[2]["fraction"] == 1
    assert pulses[2]["concentration"] / pulses[0]["concentration"] == pytest.approx(0.75)
    closed = replace(base.protocol, gas_transfer=(replace(gas, velocity_um_per_min=0),))
    assert next(replace(base, protocol=closed).resolve()).model.to_yaml() == next(base.resolve()).model.to_yaml()
    for bad in (replace(gas, substrate="drug"), replace(gas, interval_min=3)):
        with pytest.raises(ValueError, match="Gas transfer"):
            next(replace(base, protocol=replace(base.protocol, gas_transfer=(bad,))).resolve())


def test_transition_samples_never_borrow_the_reused_id():
    from physicell.lineage import transition_rows

    history = WellHistory([4], [False], [Event(2, "division", 4, 8)])
    history.reconcile(3, [4, 8], [False, False])

    class Frame:
        def __init__(self, ids, values):
            self.columns = {"ID": np.array(ids), "message": np.array(values)}
            self.cell_count = len(ids)

        def cell_column(self, key):
            return self.columns[key]

    frames = {0: Frame([4], [1]), 3: Frame([4, 8], [0.4, 0.6])}
    rows = list(transition_rows(history.tracks, frames, dt=1, phase_names=["G1"], columns=["message"], identity={}))
    split = next(row for row in rows if row["event"] == "division")
    births = [row for row in rows if row["event"] == "birth"]
    assert split["before_message"] == 1 and split["at_or_after_message"] is None
    assert [r["sister_id"] for r in births] == [8, 4]
    assert all(r["generation"] == 1 and r["before_message"] is None for r in births)
    assert sum(r["at_or_after_message"] for r in births) == pytest.approx(1)


def test_study_seed_range_matches_native():
    study = WellStudy.from_yaml(EXAMPLE / "study.yaml")
    for seeds in ((0,), (2**32 - 1,)):
        assert replace(study, seeds=seeds).seeds == ReplicateInput(seeds=seeds).seeds
    for seeds in ((-1,), (2**32,), (2**64 - 1,), (True,), (17, 17), ()):
        with pytest.raises(ValueError, match="32-bit"):
            replace(study, seeds=seeds)
        with pytest.raises(ValueError, match="32-bit"):
            ReplicateInput(seeds=seeds)


@pytest.mark.parametrize("at", [9, 10, 11])
def test_first_daughters_require_mother_in_dosing_image(at):
    history = WellHistory([1], [False], [Event(at, "insertion", 7), Event(15, "division", 7, 8),
                                         Event(15, "division", 1, 2)])
    present = [1, 7] if at < 10 else [1]
    history.reconcile(10, present, [False] * len(present))
    history.reconcile(40, [1, 2, 7, 8], [False] * 4)
    rows = history.first_daughters(anchor=10, latest_birth=20, age=20, synthesis_phase=1)
    assert sorted(r["mother_id"] for r in rows) == sorted(present * 2)


def test_neighborhood_matrix_preserves_strata_and_crosses_depth_density(tmp_path):
    from physicell.experiments import StudySet

    suite = StudySet.from_yaml(EXAMPLE / "study.yaml#neighborhood")
    assert sum(len(study.protocol.volumes_ml) for _, study in suite.studies()) == 32
    with pytest.raises(ValueError, match="Local-field substrates"):
        ObservationPlan.read({**read_input(EXAMPLE / "study.yaml")["observation"],
                              "local_field_substrates": "mitogen"})
    fixed = suite.arm("mixed-density-1-fixed-enabled").protocol.positions
    permuted = suite.arm("mixed-density-1-within_phase_stratum-enabled").protocol.positions
    left = list(csv.DictReader(fixed.csv_text().splitlines()))
    right = list(csv.DictReader(permuted.csv_text().splitlines()))
    assert len(left) == len(right) == 64
    assert any((a["x"], a["y"]) != (b["x"], b["y"]) for a, b in zip(left, right, strict=True))
    for a, b in zip(left, right, strict=True):
        assert {k: v for k, v in a.items() if k not in {"x", "y", "z"}} == {
            k: v for k, v in b.items() if k not in {"x", "y", "z"}}
    for phase in {row["phase_index"] for row in left}:
        first_positions = {(r["x"], r["y"]) for r in left if r["phase_index"] == phase}
        second_positions = {(r["x"], r["y"]) for r in right if r["phase_index"] == phase}
        assert first_positions == second_positions

    study = suite.arm("resolved-density-3-within_phase_stratum-enabled")
    shallow, case = study.resolve()
    assert shallow.volume_ml * 4 == case.volume_ml
    assert shallow.plating_sha256 == case.plating_sha256
    assert case.plated_cells == 64
    assert float(case.model.settings["domain"]["x_max"]) == pytest.approx(math.sqrt(40000 / 3))
    assert case.volume_ml * 1e12 / study.protocol.area_um2 == pytest.approx(400)
    assert study.protocol.mesh_xy == (3, 3)
    assert len(study.observation.fields) == 4
    assert study.observation.local_field_substrates == ("mitogen",)
    phenotype = case.model.settings["cell_definitions"][0]["phenotype"]
    assert phenotype["metabolism"]["uptake"] == [{"substrate": "mitogen", "max_rate": 0.00005,
                                                    "half_saturation": 0.00001}]
    assert {row["time"] for row in case.model.settings["medium_schedule"]} >= {10, 30, 60}
    native_yaml = tmp_path / "neighborhood-model.yaml"
    native_yaml.write_text(case.model.to_yaml())
    loaded = Model.from_yaml(native_yaml)
    assert loaded.get_cell_type("epithelial").phenotype.metabolism.uptake[0].max_rate == pytest.approx(0.00005)

    disabled = suite.arm("resolved-density-3-within_phase_stratum-disabled")
    disabled_case = next(disabled.resolve())
    assert disabled_case.model.settings["cell_definitions"][0]["phenotype"]["metabolism"]["uptake"] == []
    assert "metabolic_uptake_mitogen" not in disabled.observation.cell_readouts


def test_founder_lognormal_is_exactly_mean_matched_and_replayable(tmp_path):
    from physicell import FounderPlan, materialize_founder_csv

    positions = tmp_path / "positions.csv"
    positions.write_text("x,y,z,type\n-10,0,0,epithelial\n0,0,0,epithelial\n10,0,0,epithelial\n20,0,0,epithelial\n")
    variable = FounderPlan.read({
        "source": "synthetic", "mode": "lognormal", "cell_type": "epithelial", "seed": 91,
        "output": "variable.csv",
        "fields": {"pool_fmol.BAX": {"unit": "fmol", "mean": 0.0002, "cv": 0.4,
                                      "zero_fraction": 0.0, "evidence": "Synthetic challenge"}},
    })
    constant = FounderPlan.read({
        "source": "synthetic", "mode": "constant_mean", "cell_type": "epithelial", "seed": 91,
        "output": "constant.csv",
        "fields": {"pool_fmol.BAX": {"unit": "fmol", "mean": 0.0002,
                                      "evidence": "Arithmetic mean matched to variable plate"}},
    })
    first = materialize_founder_csv(variable, positions, variable.output, root=tmp_path)
    replay = materialize_founder_csv(variable, positions, variable.output, root=tmp_path)
    fixed = materialize_founder_csv(constant, positions, constant.output, root=tmp_path)
    assert first.output_sha256 == replay.output_sha256 == fingerprint(first.path)
    assert first.seed == 91
    assert first.totals["pool_fmol.BAX"] == pytest.approx(4 * 0.0002, rel=1e-15)
    assert fixed.totals["pool_fmol.BAX"] == pytest.approx(first.totals["pool_fmol.BAX"], rel=1e-15)
    with open(first.path, newline="") as stream:
        variable_values = [float(row["pool_fmol.BAX"]) for row in csv.DictReader(stream)]
    with open(fixed.path, newline="") as stream:
        fixed_values = [float(row["pool_fmol.BAX"]) for row in csv.DictReader(stream)]
    assert len(set(variable_values)) > 1
    assert fixed_values == [0.0002] * 4
    assert sum(variable_values) == pytest.approx(sum(fixed_values), rel=1e-15)


def test_empty_plate_with_lognormal_founders_resolves():
    from physicell.experiments import StudySet

    study = StudySet.from_yaml(
        "examples/flat_well/profiles/pilot/experiment.yaml#au565-gemcitabine-series"
    ).arm("opening")
    empty = replace(study, protocol=replace(study.protocol, plated_cells=0))
    case = next(empty.resolve())
    assert case.plated_cells == 0
    assert len(case.model.settings["initial_conditions"]["cell_positions"]["csv_data"].splitlines()) == 1


def test_founder_zero_mass_is_explicit_and_zero_mean_outputs_zero(tmp_path):
    from physicell import FounderPlan, materialize_founder_csv

    positions = tmp_path / "positions.csv"
    positions.write_text("x,y,z,type\n0,0,0,epithelial\n1,0,0,epithelial\n2,0,0,epithelial\n3,0,0,epithelial\n")
    with pytest.raises(ValueError, match="explicit cv and zero_fraction"):
        FounderPlan.read({"source": "synthetic", "mode": "lognormal", "cell_type": "epithelial",
                          "seed": 2, "output": "missing.csv",
                          "fields": {"pool_fmol.BAX": {"unit": "fmol", "mean": 0.0,
                                                           "evidence": "Synthetic"}}})
    plan = FounderPlan.read({
        "source": "synthetic", "mode": "lognormal", "cell_type": "epithelial", "seed": 2,
        "output": "zeros.csv",
        "fields": {"pool_fmol.BAX": {"unit": "fmol", "mean": 0, "cv": 0.7,
                                      "zero_fraction": 0.25, "evidence": "Synthetic zero-mean check"}},
    })
    receipt = materialize_founder_csv(plan, positions, plan.output, root=tmp_path)
    assert receipt.totals["pool_fmol.BAX"] == 0
    with open(receipt.path, newline="") as stream:
        assert {float(row["pool_fmol.BAX"]) for row in csv.DictReader(stream)} == {0}

    positions.write_text("x,y,z,type\n" + "".join(f"{i},0,0,epithelial\n" for i in range(40)))
    positive = replace(plan, output="positive-with-zeros.csv", seed=202,
                       fields={"pool_fmol.BAX": replace(plan.fields["pool_fmol.BAX"], mean=0.001)})
    positive_receipt = materialize_founder_csv(positive, positions, positive.output, root=tmp_path)
    with open(positive_receipt.path, newline="") as stream:
        positive_values = [float(row["pool_fmol.BAX"]) for row in csv.DictReader(stream)]
    assert any(value == 0 for value in positive_values) and any(value > 0 for value in positive_values)
    assert sum(positive_values) == pytest.approx(40 * 0.001, rel=1e-15)


def test_empirical_founders_keep_joint_rows_or_shuffle_only_within_strata(tmp_path):
    from physicell import FounderPlan, materialize_founder_csv

    positions = tmp_path / "positions.csv"
    positions.write_text("x,y,z,type\n" + "".join(f"{i},0,0,epithelial\n" for i in range(8)))
    table = tmp_path / "measured.csv"
    rows = ["cell_type,condition,phase,pool_fmol.A,pool_fmol.B"]
    for phase in ("G1", "S"):
        for i in range(4):
            value = (1 if phase == "G1" else 101) + i
            rows.append(f"epithelial,reference,{phase},{value},{10 * value}")
    table.write_text("\n".join(rows) + "\n")
    fields = {name: {"unit": "fmol", "evidence": "Measured joint founder sample"}
              for name in ("pool_fmol.A", "pool_fmol.B")}
    common = {"source": "empirical", "table": table.name, "cell_type": "epithelial", "condition": "reference",
              "seed": 417, "strata": ["phase"], "fields": fields}
    joint = FounderPlan.read({**common, "mode": "whole_rows", "output": "joint.csv"})
    shuffle = FounderPlan.read({**common, "mode": "within_stratum_shuffle", "output": "shuffle.csv"})
    joint_receipt = materialize_founder_csv(joint, positions, joint.output, root=tmp_path)
    shuffle_receipt = materialize_founder_csv(shuffle, positions, shuffle.output, root=tmp_path)
    with open(joint_receipt.path, newline="") as stream:
        paired = list(csv.DictReader(stream))
    with open(shuffle_receipt.path, newline="") as stream:
        shuffled = list(csv.DictReader(stream))
    assert all(float(row["pool_fmol.B"]) == 10 * float(row["pool_fmol.A"]) for row in paired)
    assert sorted(float(row["pool_fmol.A"]) for row in paired) == sorted(float(row["pool_fmol.A"]) for row in shuffled)
    assert sorted(float(row["pool_fmol.B"]) for row in paired) == sorted(float(row["pool_fmol.B"]) for row in shuffled)
    assert shuffle_receipt.totals == joint_receipt.totals
    assert any(float(row["pool_fmol.B"]) != 10 * float(row["pool_fmol.A"]) for row in shuffled)
    assert all(len(shuffle_receipt.field_source_rows[name]) == 8 for name in fields)
    assert any(a != b for a, b in zip(shuffle_receipt.field_source_rows["pool_fmol.A"],
                                      shuffle_receipt.field_source_rows["pool_fmol.B"], strict=True))
    assert joint_receipt.input_sha256[str(positions)] == fingerprint(positions)
    assert joint_receipt.input_sha256[str(table)] == fingerprint(table)
    inline = replace(joint, table=None, table_csv=table.read_text(), output="inline.csv")
    inline_receipt = materialize_founder_csv(
        inline, InlinePositions(positions.read_text()), inline.output, root=tmp_path)
    assert inline_receipt.output_sha256 == joint_receipt.output_sha256
    assert inline_receipt.input_sha256 == {"inline": fingerprint(positions), "table_csv": fingerprint(table)}


def test_founder_rejects_unknown_fields_invalid_units_and_existing_writers(tmp_path):
    from physicell import FounderPlan, materialize_founder_csv

    common = {"source": "synthetic", "mode": "lognormal", "cell_type": "epithelial", "seed": 9,
              "output": "out.csv"}
    with pytest.raises(ValueError, match="Unsupported native founder field"):
        FounderPlan.read({**common, "fields": {"unknown_signal": {"unit": "1", "mean": 1, "cv": 0.2,
                                                                     "zero_fraction": 0, "evidence": "Synthetic"}}})
    with pytest.raises(ValueError, match="requires units"):
        FounderPlan.read({**common, "fields": {"pool_fmol.BAX": {"unit": "nM", "mean": 1, "cv": 0.2,
                                                                   "zero_fraction": 0, "evidence": "Synthetic"}}})
    positions = tmp_path / "positions.csv"
    positions.write_text("x,y,z,type,pool_fmol.BAX\n0,0,0,epithelial,0.1\n")
    plan = FounderPlan.read({**common, "fields": {"pool_fmol.BAX": {"unit": "fmol", "mean": 1, "cv": 0.2,
                                                                     "zero_fraction": 0, "evidence": "Synthetic"}}})
    with pytest.raises(ValueError, match="collide with nonempty values"):
        materialize_founder_csv(plan, positions, plan.output, root=tmp_path)
    clear_positions = tmp_path / "clear-positions.csv"
    clear_positions.write_text("x,y,z,type\n0,0,0,epithelial\n")
    protected = tmp_path / "out.csv"
    protected.write_text("operator-owned file\n")
    with pytest.raises(ValueError, match="already exists with different content"):
        materialize_founder_csv(plan, clear_positions, protected, root=tmp_path)
    assert protected.read_text() == "operator-owned file\n"


def test_founder_plan_materializes_initial_and_scheduled_native_csvs(tmp_path):
    from physicell import FounderPlan

    base = WellStudy.from_yaml(EXAMPLE / "study.yaml")
    scheduled = tmp_path / "scheduled.csv"
    scheduled.write_text("x,y,z,type\n-5,0,0,epithelial\n5,0,0,epithelial\n")
    cell = replace(base.cell, settings={**base.cell.settings,
        "cell_insertions": [{"time": 30, "positions": str(scheduled)}]})
    fields = {"pool_fmol.BAX": {"unit": "fmol", "mean": 0.0002, "cv": 0.5,
                                "zero_fraction": 0.0, "evidence": "Synthetic starting abundance"}}
    founder = FounderPlan.read({"source": "synthetic", "mode": "lognormal", "cell_type": "epithelial",
        "seed": 31, "output": str(tmp_path / "initial-founders.csv"), "fields": fields,
        "scheduled_outputs": {str(scheduled): str(tmp_path / "scheduled-founders.csv")}})
    study = replace(base, cell=cell, input_root=EXAMPLE, protocol=replace(base.protocol, founders=founder))
    case = next(study.resolve())
    settings = yaml.safe_load(case.model.to_yaml())
    assert Path(settings["initial_conditions"]["cell_positions"]["filename"]) == tmp_path / "initial-founders.csv"
    assert Path(settings["cell_insertions"][0]["positions"]) == tmp_path / "scheduled-founders.csv"
    assert len(case.founders) == 2
    assert all(receipt.output_sha256 == fingerprint(receipt.path) for receipt in case.founders)
    assert case.founders[0].source_rows == (None,) * base.protocol.plated_cells
    assert case.inputs[case.founders[1].path] == case.founders[1].output_sha256


def test_founder_plan_is_read_from_study_yaml_and_handed_to_native_csv_loader(tmp_path):
    raw = yaml.safe_load((EXAMPLE / "study.yaml").read_text())
    raw["protocol"]["founders"] = {
        "source": "synthetic", "mode": "lognormal", "cell_type": "epithelial", "seed": 109,
        "output": str(tmp_path / "founder-plate.csv"),
        "fields": {"pool_fmol.BAX": {"unit": "fmol", "mean": 0.0002, "cv": 0.4,
                                      "zero_fraction": 0.0, "evidence": "Synthetic YAML challenge"}},
    }
    path = tmp_path / "founder-study.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    study = WellStudy.from_yaml(path)
    case = next(study.resolve())
    paired_case = next(replace(study, seeds=(18,)).resolve())
    model_yaml = yaml.safe_load(case.model.to_yaml())
    native_positions = Path(model_yaml["initial_conditions"]["cell_positions"]["filename"])
    assert native_positions == tmp_path / "founder-plate.csv"
    assert fingerprint(native_positions) == case.plating_sha256
    assert case.founders[0].seed == 109
    assert paired_case.seed != case.seed
    assert paired_case.founders[0].output_sha256 == case.founders[0].output_sha256
    with native_positions.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["type"] for row in rows] == ["epithelial"] * study.protocol.plated_cells
    assert all("pool_fmol.BAX" in row for row in rows)


def test_founder_distribution_collision_and_unmatched_scheduled_source_are_rejected(tmp_path):
    from physicell import FounderPlan

    base = WellStudy.from_yaml(EXAMPLE / "study.yaml")
    founder = FounderPlan.read({"source": "synthetic", "mode": "lognormal", "cell_type": "epithelial",
        "seed": 31, "output": str(tmp_path / "initial.csv"),
        "fields": {"pool_fmol.BAX": {"unit": "fmol", "mean": 0.0002, "cv": 0.5,
                                      "zero_fraction": 0, "evidence": "Synthetic"}}})
    cell_settings = dict(base.cell.settings)
    definitions = [dict(row) for row in cell_settings["cell_definitions"]]
    definitions[0]["initial_parameter_distributions"] = {"enabled": True, "distributions": [
        {"behavior": "pool_fmol.BAX", "type": "Uniform", "min": 0, "max": 1}]}
    cell_settings["cell_definitions"] = definitions
    colliding = replace(base, cell=replace(base.cell, settings=cell_settings), input_root=EXAMPLE,
                        protocol=replace(base.protocol, founders=founder))
    with pytest.raises(ValueError, match="collide with initial parameter distributions"):
        next(colliding.resolve())

    unmatched_source = tmp_path / "unmatched.csv"
    unmatched_source.write_text("x,y,z,type\n0,0,0,epithelial\n")
    scheduled_source = tmp_path / "scheduled.csv"
    scheduled_source.write_text("x,y,z,type\n1,0,0,epithelial\n")
    with_schedule = replace(founder, scheduled_outputs={str(unmatched_source): str(tmp_path / "out.csv")})
    cell = replace(base.cell, settings={**base.cell.settings,
        "cell_insertions": [{"time": 30, "positions": str(scheduled_source)}]})
    unmatched = replace(base, cell=cell, input_root=EXAMPLE,
                        protocol=replace(base.protocol, founders=with_schedule))
    with pytest.raises(ValueError, match="do not match cell_insertions"):
        next(unmatched.resolve())


def test_empirical_concentration_uses_the_matching_compartment_volume(tmp_path):
    from physicell import FounderField, FounderPlan, materialize_founder_csv

    plate = tmp_path / "input.csv"
    plate.write_text("x,y,z,type\n0,0,0,A\n")
    table = tmp_path / "observed.csv"
    table.write_text("pool_fmol.P,nucleus_um3,volume\n0.25,100,1200\n")
    field = FounderField(unit="mM", evidence="Synthetic nuclear concentration",
                         compartment_volume_um3_column="nucleus_um3")
    plan = FounderPlan(source="empirical", mode="whole_rows", table=table.name, condition="synthetic",
                       output="output.csv", cell_type="A", seed=12, fields={"pool_fmol.P": field})
    result = materialize_founder_csv(plan, plate, plan.output, root=tmp_path)
    assert result.totals["pool_fmol.P"] == pytest.approx(0.025)
    with pytest.raises(ValueError, match="compartment volume"):
        replace(plan, fields={"pool_fmol.P": replace(field, compartment_volume_um3_column=None)})


def test_founder_shuffle_preserves_bound_dna_and_independent_enzyme(tmp_path):
    from physicell import FounderPlan, materialize_founder_csv

    source = tmp_path / "joint.csv"
    source.write_text("phase_index,replication_fraction,dna_nucleotide_fmol,pool_fmol.enzyme\n" +
                      "".join(f"1,{i/10},{i/10},{i}\n" for i in range(1, 10)))
    plate = tmp_path / "plate.csv"
    plate.write_text("x,y,z,type,phase_index\n" + "".join(f"{i},0,0,c,1\n" for i in range(64)))
    fields = {k: dict(unit=u, evidence="synthetic") for k, u in [
        ("replication_fraction", "1"), ("dna_nucleotide_fmol", "fmol"), ("pool_fmol.enzyme", "fmol")]}
    common = dict(source="empirical", seed=29, cell_type="c", table=source.name, condition="test",
                  fields=fields, strata=["phase_index"], replication_target_fmol=1)
    def sample(mode):
        plan = FounderPlan.read(dict(common, mode=mode, output=mode+".csv"))
        return materialize_founder_csv(plan, plate, plan.output, root=tmp_path)
    whole = sample("whole_rows")
    mixed = sample("within_stratum_shuffle")
    assert mixed == sample("within_stratum_shuffle")
    assert whole.totals == mixed.totals
    rows = mixed.field_source_rows
    assert rows["replication_fraction"] == rows["dna_nucleotide_fmol"] != rows["pool_fmol.enzyme"]
    with pytest.raises(ValueError, match="linked"):
        FounderPlan.read(dict(common, mode="within_stratum_shuffle", output="x",
                              shuffle_groups=[["replication_fraction"]]))
    source.write_text(source.read_text().replace("1,0.1,0.1,", "1,0.1,0,"))
    with pytest.raises(ValueError, match="DNA-bound"):
        sample("whole_rows")


def test_withdrawal_challenge_tracks_reused_ids_competing_outcomes_and_missing_followup():
    from physicell import WithdrawalObservation
    from physicell.lineage import Lifetime
    from physicell.withdrawal import WithdrawalTracks

    rule = WithdrawalObservation(challenge_min=0, followup_min=10080, pulse_min=120, min_gain_fmol=0.001,
                                 viable_generations=2, panel=("p21",), viability_minima={"ATP": 1})
    observer = WithdrawalTracks(rule, ("G1", "S", "G2"))
    cells = [
        Lifetime(0, 0, 0, phases=[(0, 0)]),
        Lifetime(1, 0, 0, phases=[(0, 0), (240, 1)]),
        Lifetime(2, 0, 0, phases=[(0, 1)]),
        Lifetime(3, 0, 0, phases=[(0, 2)]),
        Lifetime(4, 0, 0, phases=[(0, 0)], death=600),
        Lifetime(5, 0, 0, phases=[(0, 0)], removal=2880),
        Lifetime(6, 0, 0, phases=[(0, 0), (90, 1)], division=1440),
        Lifetime(6, 1, 1440, parent=(6, 0), division=3000),
        Lifetime(6, 2, 3000, parent=(6, 1)),
    ]
    observer.times.update((0, 120, rule.end))
    opening = {"ATP": 2, "p21": 1, "replication_progress": 0}
    observer.samples[0] = {life.key: opening for life in cells if life.generation == 0}
    observer.samples[120] = dict(observer.samples[0])
    observer.samples[120][6, 0] = {**opening, "replication_progress": 0.1}
    observer.samples[rule.end] = {life.key: opening for life in cells if life.cell < 4 or life.generation == 2}
    rows = list(observer.rows(cells))
    assert [r["outcome"] for r in rows] == ["viable_withdrawal", "reentry", "s_arrest", "post_s_arrest",
                                             "death", "insufficient_followup", "productive_division"]
    assert rows[5]["observed_min"] == 2880
    assert rows[2]["challenge_phase"] == "S"
    observer.exhaustion = {(0, 0): 600, (6, 1): 2000}
    exhausted = list(observer.rows(cells))
    assert exhausted[0]["outcome"] == "energy_exhaustion"
    assert exhausted[0]["first_energy_shortfall_min"] == 600
    assert exhausted[6]["outcome"] == "division_only"
    observer.exhaustion.clear()
    assert rows[6]["pulse_positive"] and rows[6]["viable_descendant_generations"] == 2
    observer.samples[rule.end][6, 2] = {**opening, "ATP": 0}
    assert list(observer.rows(cells))[6]["outcome"] == "division_only"
    with pytest.raises(ValueError):
        replace(rule, pulse_min=10081)

def test_baseline_vehicle_changes_only_the_handling_and_uses_distinct_depths():
    from physicell.experiments import StudySet

    plans = dict(StudySet.from_yaml(EXAMPLE / "study.yaml#baseline-experiment").studies())
    for density in ("sparse", "dense"):
        trios = {}
        for handling in ("fresh", "untouched", "returned"):
            for run in plans[density + "-" + handling].resolve():
                if run.well.name != "vehicle":
                    continue
                settings = dict(run.model.settings)
                schedule = settings.pop("medium_schedule")
                key = run.seed, run.volume_ml
                assert settings["track_medium"]
                assert (settings, run.plating_sha256) == trios.setdefault(key, (settings, run.plating_sha256))
                if handling == "untouched":
                    assert schedule == []
                elif handling == "returned":
                    assert len(schedule) == 2
                    assert all(x["action"] == "return" and "concentration" not in x for x in schedule)
                else:
                    assert [e["concentration"] for e in schedule] == [0, 4e-5]
        assert len(trios) == 4
    assert {p.protocol.plated_cells for p in plans.values()} == {0, 2, 4}


def test_native_receipt_requires_every_commit_even_if_the_return_has_zero_net_flux(tmp_path):
    from types import SimpleNamespace

    from physicell import MediumChange
    from physicell.study import Exchange
    from physicell.well_material import medium_receipts

    model = Model(settings={"overall": {"dt_diffusion": 1}}, track_medium=True, medium_schedule=[
        MediumChange(time=2, substrate="label", fraction=0.25, action="return"),
        MediumChange(time=4, substrate="label", fraction=0.25, concentration=10)])
    frame = SimpleNamespace(substrates=[SimpleNamespace(name="label", units="uM")],
                            mesh=SimpleNamespace(coordinates=((0, 1), (0,), (0,)), voxel_volume=0.5e12))
    path = tmp_path / "medium_events.csv"
    header = "time,sequence,substrate_index,action,fraction,fresh_concentration,voxels,before_sum,after_sum\n"
    returned = "2,1,0,return,0.25,,2,4,4\n"
    fresh = "4,2,0,replace,0.25,10,2,4,8\n"
    path.write_text(header + returned + fresh)
    assert medium_receipts(path, model, frame) == {(2, "label"): (1, 2e6, 2e6), (4, "label"): (2, 2e6, 4e6)}
    path.write_text(header + returned)
    with pytest.raises(ValueError, match="Missing medium receipt"):
        medium_receipts(path, model, frame)
    path.write_text(header + returned + fresh.replace(",4,8", ",4,11"))
    with pytest.raises(ValueError, match="Medium balance failed"):
        medium_receipts(path, model, frame)
    with pytest.raises(ValueError):
        Exchange(time_min=2, fraction=0.5, action="return", fresh_nM={"label": 1})
    with pytest.raises(ValueError):
        MediumChange(time=2, substrate="label", fraction=0.25, action="return", concentration=1)


def test_grid_calibration_excludes_reserved_flagged_and_missing_targets(tmp_path, capsys):
    import json

    from physicell.cli import main
    from physicell.well_observations import read_rows, write_rows

    source = EXAMPLE / "study.yaml#entry"
    main(["explore", str(source)])
    grid = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert {(r["parameters"]["influx"], r["parameters"]["activation"]) for r in grid} == {
        (i, a) for i in (10, 20, 40) for a in (0, 0.1)}
    # Frozen synthetic predictions deliberately favor a different variant in the reserved well.
    wells = [{"name": name, "replicate": "r", "doses_nM": {}} for name in ("fit", "reserved")]
    cases = []
    for variant in (0, 1):
        folder = tmp_path / str(variant)
        folder.mkdir()
        coverage = folder / "coverage.json"
        coverage.write_text(canonical({"resolved": grid[variant]["parameters"]}))
        cases.extend(dict(variant=variant, well=w["name"], seed=1, volume_ml=1, path=folder.name,
                          coverage_sha256=fingerprint(coverage)) for w in wells)
    manifest = dict(protocol=dict(wells=wells), cases=cases, diagnostic=True,
                    observation=dict(metrics=["drug_nM"], holdouts=["reserved"], bands={}))
    (tmp_path / "study.json").write_text(canonical(manifest))
    write_rows(tmp_path / "predictions.csv", (
        dict(well=c["well"], field="well", minutes_since_dosing=0, variant=c["variant"], seed=1,
             drug_nM=(1 if c["well"] == "fit" else 100) * c["variant"]) for c in cases))
    (tmp_path / "complete.json").write_text(canonical(dict(study_sha256=fingerprint(tmp_path / "study.json"),
        predictions_sha256=fingerprint(tmp_path / "predictions.csv"))))
    observations = tmp_path / "observed.csv"
    observations.write_text("well,field,minutes_since_dosing,metric,observed,quality\n"
                            "fit,well,0,drug_nM,1,ok\nreserved,well,0,drug_nM,0,ok\n"
                            "fit,well,5,drug_nM,20,flagged\nfit,well,10,drug_nM,,ok\n")
    output = tmp_path / "scores"
    main(["calibrate", str(tmp_path), str(observations), str(output), "--metric", "drug_nM"])
    best, other = read_rows(output / "ranking.csv")
    assert (best["parameter.activation"], float(best["rmse"]), float(other["rmse"])) == ("0.1", 0, 1)
    assert len(list(read_rows(output / "comparison.csv"))) == 8
    observations.write_text(observations.read_text().replace("flagged", "ok"))
    with pytest.raises(ValueError, match="Incomplete predictions"):
        score_study(tmp_path, observations, tmp_path / "invalid", ranking_metric="drug_nM")
