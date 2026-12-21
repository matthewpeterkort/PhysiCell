import csv
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from physicell import MembraneExchange, Model, ReactionRegulator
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
from physicell.study import WellStudy
from physicell.study_profiles import Profile, canonical, fingerprint, read_input
from physicell.study_scoring import score_study

EXAMPLE = Path(__file__).resolve().parents[3] / "examples" / "flat_well"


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
    other = replace(study, compound=Profile.read(read_input(profiles / "palbociclib.yaml")),
                    condition=Profile.read(read_input(profiles / "palbociclib-numerical.yaml")))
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
                "seeds": [1, 2], "cases": [{"variant": i, "well": "A"} for i in range(2)], "diagnostic": True}
    (tmp_path / "study.json").write_text(canonical(manifest))
    path = tmp_path / "predictions.csv"
    path.write_text("well,field,minutes_since_dosing,variant,seed,live_cells\n"
                    "A,well,0,0,1,1\nA,well,0,0,2,3\nA,well,0,1,1,5\nA,well,0,1,2,7\n")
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
        assert rows[0]["use"] == "reserved" and float(rows[0]["seed_sd"]) == pytest.approx(math.sqrt(2))
        assert fingerprint(path) == receipt["predictions_sha256"]
        with (output.parent / "envelope.csv").open() as stream:
            row = next(csv.DictReader(stream))
            assert (float(row["min_prediction"]), float(row["max_prediction"])) == (2, 6)


def test_published_enzyme_inputs_are_compartment_specific_and_exclude_inactive_enzyme(tmp_path):
    from examples.flat_well.independent_inputs import dck_model, transporter_bounds

    model = dck_model(tmp_path / "assay.csv")
    network = model.get_cell_type("compartment").phenotype.intracellular_chemistry
    activation, = network.reactions
    assert activation.catalyst == "dCK" and activation.driver == "parent"
    assert activation.rate == pytest.approx(34.2) and activation.half_mM == pytest.approx(0.0467)
    with pytest.raises(ValueError, match="catalyst"):
        replace(activation, catalyst="parent")
    with pytest.raises(ValueError, match="internal catalyst"):
        replace(network, reactions=[replace(activation, catalyst="missing")])
    bounds = list(transporter_bounds([100]))
    assert max(r["linear_limit_excess_fraction"] for r in bounds) == pytest.approx(0.1 / 24)
