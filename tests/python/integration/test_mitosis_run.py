"""Spindle interventions, chromosome accounting, competing fates and replay in a real resident population."""

from dataclasses import replace

import numpy as np
import pytest
import spindle_cases as study
from physicell import Mitosis, Model, Snapshot
from physicell.lineage import WellHistory, read_events
from physicell.study_profiles import read_input
from resident_cases import ROOT, launch, write_model
from resident_well import simulate, values
from well_cases import experiment_model

pytestmark = pytest.mark.gpu
SOURCE = ROOT / "tests/fixtures/wells/experiment.yaml#mitotic_fidelity"


def _arm(name):
    return study.challenge(read_input(study.CONFIG), name)


def _run(model, folder, *args):
    path = folder.with_suffix(".yaml")
    path.write_text(model.to_yaml())
    return simulate(path, folder, *args)


def _sample(folder, minute):
    return Snapshot(folder / f"output{minute:08d}.json")


def _chemistry(model):
    return model.settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]


def test_division_errors_are_distinct_from_arrest_and_delayed_death(tmp_path):
    rows = study.run(tmp_path / "cases", ROOT / "project_gpu")
    arms = {r["arm"]: r for r in rows}
    for name, row in arms.items():
        assert row["dna_fmol"] + row["free_fmol"] == pytest.approx(0.133, abs=4e-7)
        assert row["protein_fmol"] == pytest.approx(0.004)
        assert row["lesion_count"] == 6
        for frame in study.frames(tmp_path / "cases" / name):
            amount = sum(values(frame, "chemical_pool_cyclin_B")) + sum(values(frame, "chemical_pool_degraded"))
            assert amount == pytest.approx(0.01, abs=1e-7)
    assert arms["ordinary"] | {"arm": "disabled", "units": None} == arms["disabled"]
    assert arms["delayed"]["division_min"] == 14
    assert arms["held"]["live"] == 1 and arms["held"]["division"] == 0
    assert arms["rescue"]["division_min"] == 13
    assert arms["failure"]["cytokinesis_failure_min"] == 10
    assert arms["slippage"]["mitotic_slippage_min"] == 12
    assert arms["failure"]["division"] == arms["slippage"]["division"] == 0
    assert arms["errors"]["missegregation_min"] == arms["correction"]["division_min"] == 10
    assert arms["correction"]["missegregation_min"] is None
    assert arms["protected"]["death_onset"] == arms["blocked_death"]["death_onset"] == 0
    assert arms["no_execution"]["death_onset"] == arms["control_death"]["death_onset"] == 0
    assert arms["mitotic_death"]["division"] == 0
    assert arms["mitotic_death"]["death_onset"] == 1
    late = arms["delayed_death"]
    assert late["division"] == 1 and late["death_onset"] == 2
    assert late["division_min"] < late["apoptosis_commitment_min"] < late["death_onset_min"]
    for arm, expected in (("delayed_death", True), ("no_execution", True), ("blocked_death", False)):
        sample = _sample(tmp_path / "cases" / arm / "native", 14)
        assert (max(values(sample, "chemical_pool_active3")) > 0) == expected
        for precursor, active in (("pro3", "active3"), ("pro9", "active9"), ("MCL1_BAK", "cleared_MCL1")):
            assert sum(values(sample, "chemical_pool_" + precursor)) + sum(
                values(sample, "chemical_pool_" + active)) == pytest.approx(0.001, abs=1e-8)


@pytest.mark.parametrize("arm", ("errors", "failure", "slippage", "rescue", "mitotic_death"))
def test_spindle_restart_and_dna_cost_in_the_next_round(tmp_path, arm):
    model = _arm(arm)
    model.settings["overall"]["max_time"] = 16.5
    checkpoint = tmp_path / "spindle.pc"
    folder = tmp_path / arm
    result = _run(model, folder, "--checkpoint", checkpoint, "--checkpoint-interval", "9")
    replay = simulate(folder.with_suffix(".yaml"), tmp_path / "replay", "--resume", checkpoint)
    for key in ("ID", "current_phase", "number_of_nuclei", "dead", "dna_nucleotide", "chemical_pool_dNTP",
                "replication_target", "chromosome_units", "merotelic_units", "unattached_units", "mitotic_outcome"):
        np.testing.assert_array_equal(result.cell_column(key), replay.cell_column(key))
    at = _sample(folder, 10)
    if arm == "errors":
        assert values(at, "chromosome_units") == [6, 10]
        assert values(at, "dna_nucleotide") == pytest.approx([0.006, 0.010])
        assert values(at, "replication_target") == pytest.approx([0.006, 0.010])
        assert values(_sample(folder, 14), "current_phase") == [12, 10]
        assert values(result, "dna_nucleotide") == pytest.approx([0.012, 0.020])
        assert values(at, "chemical_pool_tracer_protein") == pytest.approx([0.002, 0.002])
    if arm in ("failure", "slippage"):
        after = _sample(folder, 12)
        assert values(after, "number_of_nuclei") == [2 if arm == "failure" else 1]
        assert values(after, "chromosome_units") == [16]
        assert values(after, "replication_target") == pytest.approx([0.016])
        assert values(after, "dna_nucleotide") == pytest.approx([0.016])
        if arm == "failure":
            assert values(result, "dna_nucleotide") == pytest.approx([0.032])
    if arm in ("rescue", "mitotic_death"):
        assert values(at, "unattached_units") == [8]
        assert values(at, "current_phase") == [13]


def test_csv_measurements_survive_insertion_wash_relocation_and_split(tmp_path):
    model = experiment_model("mitotic_fidelity")
    model.settings["overall"]["max_time"] = 3.5
    p = model.settings["cell_definitions"][0]["phenotype"]
    p["plate_attachment"] = dict(initial_gap_um=25, initially_attached=False, settling_um_per_min=0,
                                  attachment_per_min=0, detachment_per_min=0, division="inherit", death="release")
    extra = tmp_path / "extra.csv"
    extra.write_text("x,y,z,type,plate_gap_um,plate_attached,merotelic_units,unattached_units,chromosome_units,"
                     "dna_nucleotide_fmol,phase_elapsed,phase_index\n0,10,0,cancer,0,1,1,0,12,0.024,1,3\n")
    model.settings["cell_insertions"] = [dict(time=1, positions=str(extra))]
    model.settings["plate_washes"] = [dict(time=1, remove_suspended=1, remove_attached=0, remove_unbound=1)]
    model.settings["medium_schedule"] = [dict(time=1, substrate="spindle_support", concentration=0.01, fraction=1)]
    cell = model.get_cell_type("cancer")
    c = cell.phenotype.intracellular_chemistry
    assert isinstance(c.mitosis, Mitosis)
    cell.configure(intracellular_chemistry=replace(c, mitosis=replace(c.mitosis, daughter_gain_probability=1)))
    final = _run(model, tmp_path / "trace")
    after = _sample(tmp_path / "trace", 2)
    assert values(after, "ID") == [1] and values(after, "merotelic_units") == [1]
    assert values(final, "ID") == [1, 2]
    assert values(final, "chromosome_units") == [11, 13]
    assert values(final, "dna_nucleotide") == pytest.approx([0.011, 0.013])
    history = WellHistory([0], [0], read_events(tmp_path / "trace"))
    assert history.reconcile(4, values(final, "ID"), values(final, "dead"))["live_removal"] == 1
    assert history.total["missegregation"] == 1


@pytest.mark.parametrize("change", ({"phase": 2}, {"reference_units": 0}, {"reference_units": 3.5},
                                    {"attachment_per_min": -1}, {"merotelic_probability": 1.1},
                                    {"slippage": {"cyclin": "absent", "below_mM": 1}}))
def test_invalid_spindle(tmp_path, change):
    data = read_input(SOURCE)
    data["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]["mitosis"].update(change)
    path = tmp_path / "invalid.yaml"
    write_model(data, path)
    with pytest.raises(ValueError):
        Model.from_yaml(path)
    assert launch(ROOT / "project_gpu", "--validate", path, timeout=60).returncode != 0


def test_attachment_distributions_match_three_state_master_equation(tmp_path):
    size, groups = 512, 8
    model = _arm("ordinary")
    plate = tmp_path / "m.csv"
    plate.write_text("x,y,z,type,phase_index,dna_nucleotide_fmol\n" + "0,0,0,cancer,3,0.016\n" * size)
    model.settings["initial_conditions"]["cell_positions"] = dict(type="csv", enabled=True, folder=str(tmp_path), filename=plate.name)
    model.settings["overall"]["max_time"] = 1.5
    c = _chemistry(model)
    c["mitosis"].update(attachment_per_min=1.5, detachment_per_min=0.2, reference_units=groups,
                        merotelic_probability=0.25, correction_per_min=0.5)
    # At half-saturation, k_on is 0.75/min. Independently integrate U, M, correctly attached.
    q = np.array([[-0.75, 0.75 * 0.25, 0.75 * 0.75], [0.2, -0.7, 0.5], [0.2, 0, -0.2]])
    expected = np.linalg.matrix_power(np.eye(3) + q / 100_000, 200_000)[0, :2]
    for seed, substeps in ((17, 1), (17, 8), (29, 4)):
        model.settings["options"]["random_seed"] = seed
        c["substeps"] = substeps
        path = tmp_path / f"s{substeps}.yaml"
        path.write_text(model.to_yaml())
        folder = tmp_path / f"s{substeps}"
        result = launch(ROOT / "project_gpu", path, "--run-dir", folder, "--snapshots", "on",
                        "--snapshot-format", "compact", "--capacity", str(size), timeout=100)
        assert result.returncode == 0, result.stderr
        frame = Snapshot(folder / "final.json")
        observed = np.array([values(frame, k) for k in ("unattached_units", "merotelic_units")])
        assert np.all(observed.sum(axis=0) <= groups)
        np.testing.assert_allclose(observed.mean(axis=1) / groups, expected, atol=0.035, rtol=0)


def test_finite_carrier_paid_once_for_a_spindle_regulator(tmp_path):
    for supplied in (True, False):
        model = _arm("ordinary")
        model.settings["overall"]["max_time"] = 10.5
        c = _chemistry(model)
        c["species"].extend([dict(name="ATP", initial_fmol=int(supplied), inventory={"carrier": 1}),
                             dict(name="ADP", inventory={"carrier": 1}),
                             dict(name="motor", initial_fmol=1, inventory={"motor": 1}),
                             dict(name="active_motor", inventory={"motor": 1})])
        c["reactions"].extend([dict(name="activate", phase=3, rate=4, reactants={"motor": 1, "ATP": 1},
                                    products={"active_motor": 1, "ADP": 1}),
                               dict(name="other", phase=3, rate=4, reactants={"ATP": 1}, products={"ADP": 1})])
        c["mitosis"]["attachment_regulators"].append(
            dict(source="species", name="active_motor", effect="activate", half=0.5, hill=1, units="mM"))
        final = _run(model, tmp_path / str(supplied))
        assert sum(values(final, "chemical_pool_ADP")) == int(supplied)
        assert sum(values(final, "chemical_pool_active_motor")) == 0.5 * int(supplied)
        assert final.cell_count == 1 + int(supplied)
        assert sum(values(final, "unattached_units")) == (0 if supplied else 8)


def test_anucleate_daughter_keeps_messages_but_cannot_transcribe_or_replicate(tmp_path):
    model = _arm("errors")
    c = _chemistry(model)
    c["mitosis"]["daughter_gain_probability"] = 1
    c["species"].append(dict(name="message"))
    c["gene_expression"] = [dict(transcript="message", synthesis="transcribe", decay="clear", initial_molecules=200,
                                  on_rate_per_min=0, off_rate_per_min=0, initial="on",
                                  daughter="inherit", daughter_fraction=0.5)]
    c["reactions"].extend([dict(name="transcribe", rate=1e-7, products={"message": 1}, external=True),
                           dict(name="clear", rate=0, law="first_order", driver="message",
                                reactants={"message": 1}, external=True)])
    model.settings["overall"]["max_time"] = 16.5
    folder = tmp_path / "anucleate"
    last = _run(model, folder)
    first = _sample(folder, 10)
    assert values(last, "chromosome_units") == [0, 16]
    assert values(last, "number_of_nuclei") == [0, 1]
    assert values(last, "current_phase")[0] == 4
    assert values(last, "dna_nucleotide")[0] == 0
    assert 0 < values(first, "transcript_molecules_message")[0] == values(last, "transcript_molecules_message")[0]
    assert values(last, "transcript_molecules_message")[1] > values(first, "transcript_molecules_message")[1]
