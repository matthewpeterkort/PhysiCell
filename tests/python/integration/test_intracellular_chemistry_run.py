"""Exercise the complete chemistry path through the native CLI."""

import csv
import math

import numpy as np
import pytest
from physicell import (
    DNADamage,
    IntracellularChemistry,
    IntracellularReaction,
    IntracellularSpecies,
    Model,
    MolecularCheckpoint,
    ReactionRegulator,
    Replication,
    Snapshot,
)
from resident_cases import ROOT, launch, read_model, write_model

EXAMPLE = ROOT / "examples/flat_well/mechanistic.yaml"
CHECKPOINT = ROOT / "examples/flat_well/checkpoint.yaml"
DT = 0.25


def _run(model, destination, *flags):
    result = launch(ROOT / "project_gpu", model, "--run-dir", destination, "--snapshots", "on",
                    "--snapshot-format", "compact", "--capacity", "8", *flags, timeout=120)
    assert result.returncode == 0, result.stderr + result.stdout
    return [Snapshot(path) for path in sorted(destination.glob("output*.json"))]


def _reference(frames):
    """One-voxel backward Euler exchange and simultaneous reaction extents."""
    vessel, parent, active, cleared = 0.0, 0.0, 0.0, 0.0
    precursor, natural, progress, lesions, stress = 2.0, 0.2, 0.0, 0.0, 0.0
    checkpoint = False
    volume = 2494.0
    fluid, nucleus, cytoplasm = 0.75 * volume, 0.25 * 540, 0.25 * (volume - 540)
    voxel_capacity = 64
    substep = DT / 2
    in_s = True
    for frame in frames:
        t = frame.simulation_time
        # Exchange and reactions use the volume before this step's phenotype update.
        area = volume ** (2 / 3)
        capacity = volume / 1000
        influx, efflux = 20 * area / 1000, 10 * area / 1000
        if t == 0.5:
            vessel = 0.1 * voxel_capacity
        elif t == 2.25:
            vessel = 0.0
        exchange = DT * (influx * vessel / voxel_capacity - efflux * parent / capacity)
        exchange /= 1 + DT * (influx / voxel_capacity + efflux / capacity)
        vessel -= exchange
        parent += exchange
        for _ in range(2):
            activated = substep * 4 * parent
            disposed = substep * 1.5 * active
            made = substep * 0.5 * precursor / (precursor + 0.1 * capacity)
            made /= 1 + active / (0.02 * capacity)
            parent -= activated
            active += activated - disposed
            cleared += disposed
            precursor -= made
            natural += made
            damage = 0
            if in_s and progress < 0.5:
                remaining = 0.5 - progress
                choice = 2 * active / (2 * active + natural)
                natural_rate = 1 - choice
                duration = min(substep, remaining / natural_rate) if natural_rate and natural >= remaining else substep
                newly_bound = min(active, duration * choice)
                synthesized = min(natural, substep * natural_rate, remaining)
                active -= newly_bound
                natural -= synthesized
                lesions += newly_bound
                progress = 0.5 if synthesized == remaining else progress + synthesized
                damage = 10 * newly_bound
            stress = (stress + damage) / (1 + substep)
            checkpoint = stress > 0.2 if checkpoint else stress >= 0.4
        if round(t / DT) % 2 == 1:
            # The seeded S cell has doubled solid targets until division.
            fluid += 0.5 * (3 / 60) * (0.75 * volume - fluid)
            nucleus += 0.5 * (0.33 / 60) * (270 - nucleus)
            cytoplasm += 0.5 * (0.27 / 60) * (977 - cytoplasm)
            volume = fluid + nucleus + cytoplasm
            if progress == 0.5 and not checkpoint:
                in_s = False
        yield [vessel, parent, active, cleared, precursor, natural, progress, lesions, stress, checkpoint, volume]


@pytest.mark.gpu
def test_dose_activation_inhibition_and_washout_match_reference_and_restart(tmp_path):
    checkpoint = tmp_path / "restart.pc"
    reference = tmp_path / "reference"
    frames = _run(EXAMPLE, reference, "--checkpoint", checkpoint, "--checkpoint-interval", "2")
    columns = (
        "intracellular_compound", "chemical_pool_active", "chemical_pool_cleared",
        "chemical_pool_precursor", "chemical_pool_natural", "replication_progress",
        "dna_analog", "replication_stress", "replication_arrested",
    )
    initial = Snapshot(reference / "initial.json")
    assert initial.cell_column("current_phase").item() == 10
    assert initial.cell_column("chemical_pool_natural").item() == pytest.approx(0.2)

    for frame, expected in zip(frames, _reference(frames), strict=True):
        bath = frame.substrate("compound").item() * frame.mesh.voxel_volume / 1000
        amounts = [frame.cell_column(name).item() for name in columns]
        amounts[0] *= frame.cell_column("total_volume").item() / 1000
        np.testing.assert_allclose([bath, *amounts, frame.cell_column("total_volume").item()], expected, rtol=2e-4, atol=5e-6)
        assert sum(amounts[3:5]) + frame.cell_column("dna_nucleotide").item() == pytest.approx(2.2, abs=4e-6)
    material = frames[1].well_material_fmol()
    assert (material["field"]["compound"] + material["intracellular"]["membrane_compound"]
            + material["intracellular"]["chemical_pool_active"]
            + material["intracellular"]["dna_analog"]) == pytest.approx(6.4, abs=5e-6)
    assert frames[1].cell_column("replication_arrested").item() == 1
    assert frames[-1].cell_column("current_phase").item() == 12
    assert frames[-1].cell_column("chemical_extent_cancer.activation").item() > 0
    with (reference / "cell_fate.csv").open() as stream:
        events = list(csv.DictReader(stream))
    assert [(float(row["time"]), row["event"], int(row["phase_index"])) for row in events] == [
        (2.75, "phase_change", 2),
    ]

    # The CLI replaces its checkpoint periodically. Restart from the final saved point.
    resumed = _run(EXAMPLE, tmp_path / "resumed", "--resume", checkpoint)
    expected = [frame for frame in frames if frame.simulation_time > 2]
    assert [frame.simulation_time for frame in resumed] == [frame.simulation_time for frame in expected]
    for actual, prior in zip(resumed, expected, strict=True):
        np.testing.assert_array_equal(actual.substrate("compound"), prior.substrate("compound"))
        for name in (*columns, "chemical_extent_cancer.activation"):
            np.testing.assert_array_equal(actual.cell_column(name), prior.cell_column(name))


@pytest.mark.gpu
def test_python_authored_branches_share_supply_and_seed_imported_phase(tmp_path):
    model = Model.from_yaml(EXAMPLE, input_root=ROOT)
    model.duration = 0.125
    model.settings.pop("medium_schedule")
    positions = tmp_path / "cells.csv"
    positions.write_text("x,y,z,type,phase_elapsed,phase_index\n0,0,0,cancer,0.75,2\n")
    model.settings["initial_conditions"]["cell_positions"].update(folder=str(tmp_path), filename=positions.name)
    # Both reactions request 1 fmol. Only the combined reaction also needs B.
    weights = {"A": 1}
    network = IntracellularChemistry(
        species=[
            IntracellularSpecies(name="A", initial_fmol=1, inventory=weights),
            IntracellularSpecies(name="B", initial_fmol=0.1, inventory={"B": 1}),
            IntracellularSpecies(name="P", initial_fmol=0, inventory=weights),
            IntracellularSpecies(name="Q", initial_fmol=0, inventory={"A": 1, "B": 1}),
        ],
        reactions=[
            IntracellularReaction(name="A_only", reactants={"A": 1}, products={"P": 1}, rate=4),
            IntracellularReaction(name="A_and_B", reactants={"A": 1, "B": 1}, products={"Q": 1}, rate=4),
        ],
        record_fluxes=True,
    )
    model.get_cell_type("cancer").configure(intracellular_chemistry=network)
    model_path = tmp_path / "typed.yaml"
    model_path.write_text(model.to_yaml())
    destination = tmp_path / "output"
    (frame,) = _run(model_path, destination)
    initial = Snapshot(destination / "initial.json")
    assert initial.cell_column("current_phase").item() == frame.cell_column("current_phase").item() == 12
    assert initial.cell_column("elapsed_time_in_phase").item() == pytest.approx(0.75)
    actual = [frame.cell_column(f"chemical_pool_{name}").item() for name in ("A", "B", "P", "Q")]
    assert actual == pytest.approx((0.4, 0, 0.5, 0.1), abs=2e-7)


@pytest.mark.gpu
def test_death_during_arrest_records_loss_and_preserves_budget(tmp_path):
    model = read_model(EXAMPLE)
    phenotype = model["cell_definitions"][0]["phenotype"]
    phenotype["intracellular_chemistry"]["replication"].update(death_rate_per_stress=1e5)
    phenotype["metabolism"]["membrane"][0]["lysis_release_fraction"] = 0.4
    phenotype["death"][0]["phase_durations"] = [{"index": 0, "value": 1.0, "fixed_duration": True}]
    path = tmp_path / "rapid-death.yaml"
    write_model(model, path)
    destination = tmp_path / "output"
    frames = _run(path, destination)
    with (destination / "cell_fate.csv").open() as stream:
        deaths = [row for row in csv.DictReader(stream) if row["event"] == "death_onset"]
    with (destination / "lineage.csv").open() as stream:
        losses = [row for row in csv.DictReader(stream) if row["event"] == "loss"]
    assert len(deaths) == len(losses) == 1
    assert deaths[0]["cell_id"] == losses[0]["cell_id"]
    assert float(deaths[0]["time"]) < float(losses[0]["time"])
    last = frames[-1]
    assert last.cell_count == 0
    removed = last.metadata["removed_chemistry_fmol"]
    assert removed["dna_analog"] > 0
    assert removed["membrane_compound"] > 0
    assert removed["chemical_pool_precursor"] + removed["chemical_pool_natural"] + removed["dna_nucleotide"] == (
        pytest.approx(2.2, abs=4e-6)
    )


@pytest.mark.gpu
def test_native_validation_rejects_an_undeclared_inventory_sink(tmp_path):
    model = read_model(EXAMPLE)
    chemistry = model["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
    chemistry["reactions"][0]["products"]["active"] = 0.5
    path = tmp_path / "unbalanced.yaml"
    write_model(model, path)

    result = launch(ROOT / "project_gpu", "--validate", path, timeout=60)
    assert result.returncode != 0
    assert "Reaction activation does not conserve drug" in result.stderr + result.stdout

    chemistry["reactions"][0]["external"] = True
    write_model(model, path)
    result = launch(ROOT / "project_gpu", "--validate", path, timeout=60)
    assert result.returncode == 0, result.stderr + result.stdout


@pytest.mark.gpu
def test_division_partitions_free_and_bound_material_and_resets_progress(tmp_path):
    model = read_model(EXAMPLE)
    model.pop("medium_schedule")
    model["overall"].update(max_time=1.625, dt_phenotype=0.25)
    phenotype = model["cell_definitions"][0]["phenotype"]
    phenotype.pop("metabolism")
    phenotype["cycle"]["phase_durations"] = [
        {"index": index, "value": duration, "fixed_duration": True}
        for index, duration in enumerate((100, 0.5, 0.5, 0.5))
    ]
    phenotype["intracellular_chemistry"] = {
        "species": [{"name": "natural", "initial_fmol": 2.2}],
        "replication": {
            "phase": 1, "exit_phase": 2, "nucleotide": "natural", "target_fmol": 0.5, "rate_fmol_per_min": 4,
        },
    }
    path = tmp_path / "division.yaml"
    write_model(model, path)
    frames = _run(path, tmp_path / "output")
    before, after = next((a, b) for a, b in zip(frames, frames[1:]) if a.cell_count == 1 and b.cell_count == 2)
    assert sorted(after.cell_column("ID")) == [0, 1]
    for quantity in ("chemical_pool_natural", "dna_nucleotide"):
        assert after.cell_column(quantity) == pytest.approx([before.cell_column(quantity).item() / 2] * 2)
    assert before.cell_column("dna_nucleotide").item() == pytest.approx(0.5)
    assert after.cell_column("replication_progress") == pytest.approx([0, 0])


@pytest.mark.gpu
def test_kinase_recovery_after_washout_and_restart_inside_the_hysteresis_band(tmp_path):
    model = Model.from_yaml(EXAMPLE, input_root=ROOT)
    settings = model.settings
    settings["overall"].update(max_time=2.625, dt_phenotype=DT)
    settings["microenvironment_setup"]["substrates"][0]["initial_condition"] = 0.1
    settings["medium_schedule"] = [
        {"time": t, "substrate": "compound", "fraction": 1, "concentration": value}
        for t, value in ((0.5, 0), (1.5, 0.1), (2.25, 0))
    ]
    phenotype = settings["cell_definitions"][0]["phenotype"]
    phenotype.pop("metabolism")
    phenotype["cycle"]["initial_phase"] = 0
    network = IntracellularChemistry(
        species=[IntracellularSpecies(name="n", initial_fmol=1), IntracellularSpecies(name="kinase"),
                 IntracellularSpecies(name="rest_marker")],
        reactions=[
            IntracellularReaction(name="activate", products={"kinase": 1}, rate=2, external=True,
                                  regulators=[ReactionRegulator(source="substrate", name="compound",
                                              units="mM", half=0.1, hill=1, effect="activate")]),
            IntracellularReaction(name="decay", reactants={"kinase": 1}, law="first_order",
                                  driver="kinase", rate=2, external=True),
            IntracellularReaction(name="mark_rest", products={"rest_marker": 1}, rate=1,
                                  cycle_state="quiescent", external=True),
        ],
        dna_damage=DNADamage(initial_lesions=4, repair_per_min=math.log(2)),
        molecular_checkpoint=MolecularCheckpoint(phase=0, next_phase=1, mode="molecular", activity="kinase",
                                                 pause_mM=0.05, resume_mM=0.14, commit_mM=0.175),
        replication=Replication(phase=1, exit_phase=2, nucleotide="n", target_fmol=1, rate_fmol_per_min=0.5),
    )
    model.get_cell_type("cancer").configure(intracellular_chemistry=network)
    path, state, run = tmp_path / "pulse.yaml", tmp_path / "state.pc", tmp_path / "before"
    path.write_text(model.to_yaml())
    frames = _run(path, run, "--checkpoint", state, "--checkpoint-interval", "1.75")
    assert Snapshot(run / "initial.json").cell_column("quiescent").item() == 1
    marker = kinase = 0
    resting = True
    for frame in frames:
        t = frame.simulation_time
        ligand = 0.1 if t <= 0.5 or 1.5 < t <= 2.25 else 0
        assert frame.substrate("compound").item() == pytest.approx(ligand)
        marker += DT * resting
        kinase += DT * (2 * ligand / (ligand + 0.1) - 2 * kinase)
        resting = t in (0.25, 1, 1.25, 1.5, 1.75)
        assert frame.cell_column("chemical_pool_kinase").item() == pytest.approx(kinase)
        assert frame.cell_column("chemical_pool_rest_marker").item() == pytest.approx(marker)
        assert frame.cell_column("quiescent").item() == resting
        assert frame.cell_column("dna_lesions").item() == pytest.approx(4 * 2 ** -t, rel=2e-6)
        assert frame.cell_column("replication_progress").item() == pytest.approx(max(0, t - 2.25) * 0.5)
        if t < 2.25:
            assert frame.cell_column("elapsed_time_in_phase").item() == pytest.approx(t)
    assert frames[-1].cell_column("replication_progress").item() > 0
    resumed = _run(path, tmp_path / "after", "--resume", state)
    assert resumed
    for prior, actual in zip((f for f in frames if f.simulation_time > 1.75), resumed, strict=True):
        np.testing.assert_array_equal(prior.cells(), actual.cells())
        np.testing.assert_array_equal(prior.fields(), actual.fields())


@pytest.mark.gpu
def test_inherited_lesions_separate_sisters_before_the_same_fixed_clock_exit(tmp_path):
    model = read_model(EXAMPLE)
    model.pop("medium_schedule")
    model["overall"].update(max_time=0.875, dt_phenotype=DT)
    phenotype = model["cell_definitions"][0]["phenotype"]
    phenotype.pop("metabolism")
    phenotype["cycle"].update(initial_phase=2, phase_durations=[
        {"index": i, "value": DT, "fixed_duration": True} for i in range(4)
    ])
    phenotype["intracellular_chemistry"] = {
        "species": [{"name": "n", "initial_fmol": 2}, {"name": "factor"}],
        "dna_damage": {"initial_lesions": 8, "daughter_fraction": 0.25},
        "reactions": [{
            "name": "release", "rate": 4, "phase": 0, "products": {"factor": 1}, "external": True,
            "regulators": [
                {"source": "dna_damage", "units": "lesions", "effect": "inhibit", "half": 3, "hill": 2},
                {"source": "replication_stress", "units": "none", "effect": "activate", "half": 1, "hill": 1},
            ],
        }],
        "replication": {"phase": 1, "exit_phase": 2, "nucleotide": "n", "target_fmol": 0.5,
                        "rate_fmol_per_min": 2, "initial_stress": 1},
        "molecular_checkpoint": {"phase": 0, "next_phase": 1, "activity": "factor", "mode": "gated_clock",
                                 "pause_mM": 0.09, "resume_mM": 0.11, "commit_mM": 0.13},
    }
    path = tmp_path / "division.yaml"
    write_model(model, path)
    frames = _run(path, tmp_path / "run")
    birth, decision = frames[1:3]
    np.testing.assert_array_equal(birth.cell_column("quiescent"), [1, 1])
    order = np.argsort(decision.cell_column("ID"))
    np.testing.assert_array_equal(decision.cell_column("ID")[order], [0, 1])
    np.testing.assert_array_equal(decision.cell_column("dna_lesions")[order], [6, 2])
    np.testing.assert_array_equal(decision.cell_column("replication_stress")[order], [1, 1])
    np.testing.assert_array_equal(decision.cell_column("quiescent")[order], [1, 0])
    np.testing.assert_allclose(decision.cell_column("chemical_pool_factor")[order], [0.1, 4.5 / 13], rtol=1e-6)
    assert decision.cell_column("current_phase")[order[0]] == birth.cell_column("current_phase")[0]
    assert decision.cell_column("current_phase")[order[1]] == 10
    assert decision.cell_column("chemical_pool_n").sum() == 2


@pytest.mark.gpu
def test_damage_and_mitogen_network_preserves_complex_partners_and_delays_synthesis(tmp_path):
    profiles = {}
    for case in ("pulse", "vehicle", "without_p21"):
        settings = read_model(CHECKPOINT)
        settings["overall"].update(max_time=240, dt_diffusion=2, dt_phenotype=2, dt_mechanics=4)
        settings["save"]["full_data"]["interval"] = 60
        chemistry = settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
        if case == "vehicle":
            settings["medium_schedule"] = [settings["medium_schedule"][0]]
        if case == "without_p21":
            chemistry["reactions"] = [r for r in chemistry["reactions"] if r["name"] != "p21_synthesis"]
        path = tmp_path / f"{case}.yaml"
        write_model(settings, path)
        frames = _run(path, tmp_path / case)
        profiles[case] = frames
        for frame in frames:
            for partners in (("Rb", "phospho_Rb", "Rb_E2F"), ("E2F", "Rb_E2F"),
                             ("CDK2", "active_CDK2", "p21_CDK2", "p27_CDK2")):
                amounts = [frame.cell_column(f"chemical_pool_{p}").item() for p in partners]
                assert min(amounts) >= 0
                assert sum(amounts) == pytest.approx(0.0001, rel=2e-5)
            assert frame.cell_column("chemical_pool_dNTP").item() + frame.cell_column("dna_nucleotide").item() == (
                pytest.approx(24, abs=2e-5)
            )
    pulse, vehicle, unblocked = (profiles[name] for name in ("pulse", "vehicle", "without_p21"))
    assert pulse[1].simulation_time == 120
    assert pulse[1].cell_column("dna_lesions").item() == pytest.approx(
        0.25 * (10 / 11) * (1 - math.exp(-0.012 * 60)) / 0.012, rel=5e-5
    )
    for name in ("chemical_pool_p53", "chemical_pool_p21", "chemical_pool_p21_CDK2"):
        assert pulse[1].cell_column(name).item() > vehicle[1].cell_column(name).item()
    assert pulse[-1].cell_column("dna_lesions").item() < pulse[1].cell_column("dna_lesions").item()
    assert pulse[-1].cell_column("replication_progress").item() == 0
    for control in (vehicle, unblocked):
        assert control[-1].cell_column("replication_progress").item() > 0


@pytest.mark.gpu
def test_native_checkpoint_validation_rejects_invalid_couplings(tmp_path):
    path = tmp_path / "invalid.yaml"
    for setting, replacement, message in (
        ("molecular_checkpoint", {"activity": "missing"}, "internal species"),
        ("molecular_checkpoint", {"resume_mM": 1e-6}, "thresholds"),
        ("molecular_checkpoint", {"next_phase": 3}, "live transition"),
        ("dna_damage", {"daughter_fraction": 1.1}, "partition"),
        ("dna_damage", {"analog_lesions_per_fmol": 1}, "replication analog"),
        ("regulator", {"units": "uM"}, "requires units mM"),
        ("regulator", {"name": "missing"}, "regulatory substrate"),
        ("regulator", {"hill": 0}, "Invalid reaction regulator"),
        ("binding", {"reactants": {"Rb": 2}}, "two unit reactants"),
    ):
        model = read_model(CHECKPOINT)
        network = model["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
        if setting == "regulator":
            node = network["dna_damage"]["induction_regulators"][0]
        elif setting == "binding":
            node = next(row for row in network["reactions"] if row["name"] == "bind_E2F")
        else:
            node = network[setting]
        node.update(replacement)
        write_model(model, path)
        result = launch(ROOT / "project_gpu", "--validate", path, timeout=60)
        assert result.returncode != 0 and message in result.stderr + result.stdout, result


@pytest.mark.gpu
def test_resting_cell_death_relocation_and_scheduled_inheritance(tmp_path):
    settings = read_model(EXAMPLE)
    settings.pop("medium_schedule")
    settings["overall"].update(max_time=2.375, dt_phenotype=DT)
    settings["domain"].update(x_min=-100, x_max=100)
    phenotype = settings["cell_definitions"][0]["phenotype"]
    phenotype.pop("metabolism")
    phenotype["cycle"]["initial_phase"] = 0
    phenotype["death"][0]["phase_durations"] = [{"index": 0, "value": 1, "fixed_duration": True}]
    phenotype["intracellular_chemistry"] = {
        "species": [{"name": "factor"}],
        "dna_damage": {"initial_lesions": 8, "repair_per_min": math.log(2)},
        "molecular_checkpoint": {"phase": 0, "next_phase": 1, "mode": "molecular", "activity": "factor",
                                 "pause_mM": 0, "resume_mM": 0.1, "commit_mM": 0.2},
    }
    settings["cell_definitions"].extend([
        {"name": "dying", "parent_type": "cancer", "ID": 1, "phenotype": {
            "death": [{"code": 100, "name": "apoptosis", "death_rate": 8,
                       "phase_durations": [{"index": 0, "value": 1, "fixed_duration": True}]}]}},
        {"name": "unregulated", "parent_type": "cancer", "ID": 2,
         "phenotype": {"intracellular_chemistry": {"species": []}}},
    ])
    initial, insertion = tmp_path / "initial.csv", tmp_path / "insert.csv"
    initial.write_text("x,y,z,type\n-60,0,0,dying\n60,0,0,cancer\n")
    insertion.write_text("x,y,z,type\n-60,0,0,cancer\n0,0,0,unregulated\n")
    settings["initial_conditions"]["cell_positions"].update(folder=str(tmp_path), filename=initial.name)
    settings["cell_insertions"] = [{"time": 1.5, "positions": str(insertion)}]
    model = tmp_path / "relocation.yaml"
    write_model(settings, model)
    frames = _run(model, tmp_path / "run")
    assert frames[0].cell_column("dead").tolist() == [1, 0]
    assert frames[0].cell_column("quiescent").tolist() == [0, 1]
    moved = next(f for f in frames if f.simulation_time == 1.5)
    assert moved.cell_column("ID").tolist() == [1]
    assert moved.cell_column("dna_lesions").item() == pytest.approx(8 * 2 ** -1.5, rel=2e-6)
    last = frames[-1]
    ids = last.cell_column("ID").tolist()
    assert sorted(ids) == [1, 2, 3]
    for cell_id, birth in ((1, 0), (2, 1.5)):
        row = ids.index(cell_id)
        assert last.cell_column("quiescent")[row] == 1
        assert last.cell_column("dna_lesions")[row] == pytest.approx(8 * 2 ** (birth - last.simulation_time), rel=2e-6)
    assert last.cell_column("quiescent")[ids.index(3)] == last.cell_column("dna_lesions")[ids.index(3)] == 0


def _drug_model():
    from physicell.study import WellStudy

    study = WellStudy.from_yaml(ROOT / "examples/flat_well/study.yaml")
    _, exposure = study.resolve()
    model = exposure.model
    settings = model.settings
    settings["save"]["full_data"]["interval"] = DT
    settings["overall"].update(max_time=3.375, dt_diffusion=DT, dt_phenotype=DT, dt_mechanics=DT)
    settings.pop("medium_schedule")
    return model


@pytest.mark.gpu
def test_study_exchange_receipts_and_checkpoint_through_refresh(tmp_path):
    from dataclasses import replace

    from physicell.study import WellStudy

    study = WellStudy.from_yaml(ROOT / "examples/flat_well/study.yaml")
    events = tuple(replace(e, time_min=t) for e, t in zip(study.protocol.exchanges, (1, 3, 4), strict=True))
    study = replace(study, protocol=replace(study.protocol, exchanges=events, treatment_min=1, end_min=5),
                    observation=replace(study.observation, interval_min=1))
    result = study.run(tmp_path / "results", executable=ROOT / "project_gpu", backend="integration",
                       revision="fixture", capacity=8, diagnostic=True, checkpoint_interval=3)
    with result.open() as stream:
        rows = [row for row in csv.DictReader(stream) if row["field"] == "well"]
    assert len(rows) == 12
    for case in study.resolve():
        directory = result.parent / case.key
        with (directory / "bath.csv").open() as stream:
            amounts = list(csv.DictReader(stream))
        assert max(abs(float(row["residual_fmol"])) for row in amounts) < 2e-6
        assert float(amounts[1]["bath_fmol"]) == 0
        if case.well.name == "vehicle":
            from physicell.well_material import BathLedger

            ledger = BathLedger(study, case)
            initial = Snapshot(directory / "native" / "initial.json")
            ledger.sample(initial, 0)
            ledger.sample(Snapshot(directory / "native" / "output00000001.json"), 1)
            prior = Snapshot(directory / "native" / "output00000003.json")
            ledger.sample(prior, 3)
            with pytest.raises(ValueError, match="receipt"):
                ledger.sample(prior, 4)
            assert all(float(row["cellular_fmol"]) == 0 for row in amounts)
            continue
        assert 0 < float(amounts[2]["cellular_fmol"]) < 0.1
        with (directory / "exchanges.csv").open() as stream:
            drug = [r for r in csv.DictReader(stream) if r["substrate"] == "drug"]
        assert [float(r["incoming_fmol"]) for r in drug] == pytest.approx([0.1, 0.1, 0])
        assert float(drug[1]["discarded_fmol"]) > 0
        run = directory / "native"
        initial = Snapshot(run / "initial.json")
        assert initial.cell_column("chemical_pool_dCTP").tolist() == pytest.approx([0.08, 0.10, 0.06, 0.08])
        assert initial.cell_column("replication_progress")[1] == pytest.approx(0.1 * 6e9 * 0.41 / 602214076)
        resumed = _run(directory / "model.yaml", tmp_path / "replay", "--resume", run / "latest.pc")
        assert [s.simulation_time for s in resumed] == [4, 5]
        for frame in resumed:
            baseline = Snapshot(run / frame.path.name)
            np.testing.assert_array_equal(frame.substrate("drug"), baseline.substrate("drug"))
            for key in ("active_forks", "stalled_forks", "origin_firing_time", "chemical_pool_dFdCTP", "dna_analog"):
                np.testing.assert_array_equal(frame.cell_column(key), baseline.cell_column(key))
        assert resumed[-1].metadata["medium_changes_applied"] == 6


@pytest.mark.gpu
def test_measured_fork_carryover_and_scheduled_cells_share_one_budget(tmp_path):
    model = _drug_model()
    settings = model.settings
    phenotype = settings["cell_definitions"][0]["phenotype"]
    for phase in phenotype["cycle"]["phase_durations"]:
        phase["value"] = DT
    chemistry = phenotype["intracellular_chemistry"]
    chemistry.update(substeps=1, reactions=[], dna_damage={"lesion_class": "test break", "lesions_per_collapse": 1,
                                                         "repair_per_min": 0, "daughter_fraction": 0.5})
    chemistry["replication"]["forks"].update(licensed_origins=1, initial_fired_origins=1, template_bp=1000000,
        speed_bp_per_min=1000, nucleotides_per_bp=1, stall_per_min=1000, collapse_per_min=1000,
        bp_per_collapse=500000, restart_per_min=0, gap_fill_bp_per_min=0, daughter_fraction=0.25)
    header = "x,y,z,type,pool_fmol.dCTP,dna_lesions,dna_nucleotide_fmol,replication_fraction,phase_elapsed,phase_index\n"
    plated = tmp_path / "seed.csv"
    plated.write_text(header + "20,20,0,epithelial,0.01,4,0.001,0.5,10,1\n")
    inserted = tmp_path / "added.csv"
    inserted.write_text(header + "70,70,0,epithelial,0.03,6,0,0,0,1\n")
    settings["initial_conditions"]["cell_positions"].update(filename=str(plated))
    settings["cell_insertions"] = [{"time": 0.5, "positions": str(inserted)}]
    path = tmp_path / "carryover.yaml"
    path.write_text(model.to_yaml())
    frames = _run(path, tmp_path / "forks")
    first = frames[0]
    assert first.cell_column("stalled_forks").item() == pytest.approx(2)
    assert first.cell_column("remaining_template_bp").item() == pytest.approx(499500, abs=2)
    assert frames[1].cell_column("collapsed_forks").item() == pytest.approx(2)
    after = frames[2]
    assert sorted(after.cell_column("dna_lesions")) == pytest.approx([6, 6])
    last = frames[-1]
    assert last.cell_count == 4
    assert sorted(last.cell_column("inherited_bp")) == pytest.approx(
        sorted([x * f for x in (499500, 999500) for f in (0.25, 0.75)]), abs=4)
    assert sum(last.cell_column("dna_lesions")) == pytest.approx(14)
    assert sum(last.cell_column("chemical_pool_dCTP") + last.cell_column("dna_nucleotide")) == pytest.approx(0.041)
    with (tmp_path / "forks" / "lineage.csv").open() as stream:
        events = list(csv.DictReader(stream))
    assert [e["event"] for e in events].count("insertion") == 1
    assert [e["event"] for e in events].count("division") == 2


@pytest.mark.gpu
def test_pending_execution_restarts_once_in_a_mixed_well_and_interrupting_release_prevents_it(tmp_path):
    from physicell.lineage import WellHistory, read_events

    for blocked in (False, True):
        model = _drug_model()
        cfg = model.settings
        cfg["overall"]["dt_phenotype"] = 1
        phenotype = cfg["cell_definitions"][0]["phenotype"]
        phenotype["death"][0]["phase_durations"][0]["value"] = 1.5
        network = phenotype["intracellular_chemistry"]
        network.update(reactions=[], substeps=8)
        network["intrinsic_apoptosis"].update(mode="last_site_cleavage", target_sites=4,
            conductance_um3_per_pore_min=0 if blocked else 1, assembly_per_mM_min=1e6,
            activation9_per_mM_min=1e7, activation3_per_mM_min=1e7, cleavage_per_mM_min=1e8)
        cfg["cell_definitions"].append({"name": "bystander", "parent_type": "epithelial", "ID": 1,
                                         "phenotype": {"intracellular_chemistry": {"species": []}}})
        plated, inserted = tmp_path / "plated.csv", tmp_path / "added.csv"
        plated.write_text("x,y,z,type\n20,20,0,bystander\n")
        inserted.write_text("x,y,z,type,pool_fmol.BAX_pore,pool_fmol.BAX,pool_fmol.parent,phase_index,phase_elapsed\n"
                            "70,70,0,epithelial,0.00005,0,0.001,3,44\n")
        cfg["initial_conditions"]["cell_positions"].update(filename=str(plated))
        cfg["cell_insertions"] = [{"time": 1.25, "positions": str(inserted)}]
        path, run = tmp_path / f"mode-{blocked}.yaml", tmp_path / f"run-{blocked}"
        path.write_text(model.to_yaml())
        checkpoint = tmp_path / f"checkpoint-{blocked}"
        frames = _run(path, run, "--checkpoint", checkpoint, "--checkpoint-interval", "2")
        pending = next(s for s in frames if s.simulation_time == 2)
        assert pending.cell_column("apoptosis_pending").tolist() == [0, int(not blocked)]
        assert not pending.cell_column("dead").any()
        assert pending.cell_column("chemical_pool_BAX_pore")[1] == pytest.approx(0.00005)
        assert (pending.cell_column("chemical_pool_active3")[1] == 0) == blocked
        assert pending.cell_column("intracellular_drug")[1] > 0
        history = WellHistory([0], [0], read_events(run))
        for frame in frames:
            history.reconcile(frame.simulation_time, frame.cell_column("ID"), frame.cell_column("dead"))
        assert history.total["division"] == int(blocked)
        assert history.total["apoptosis_commitment"] == history.total["death_onset"] == int(not blocked)
        if not blocked:
            dying = history.tracks[1]
            assert 1.25 < dying.commitment < 1.5 < dying.death < dying.removal
            assert history.total["corpse_removal"] == 1
            replay = tmp_path / "replay"
            resumed = _run(path, replay, "--resume", checkpoint)
            assert [(e.kind, e.cell) for e in read_events(replay)] == [("loss", 1), ("death_onset", 1)]
            for frame in resumed:
                before = next(s for s in frames if s.simulation_time == frame.simulation_time)
                for key in ("ID", "dead", "cleaved_target_fraction", "apoptosis_commitment_time"):
                    np.testing.assert_array_equal(frame.cell_column(key), before.cell_column(key))


@pytest.mark.gpu
def test_native_validation_rejects_fabricated_progress_ambiguous_kinases_and_missing_inventory(tmp_path):
    model = _drug_model()
    path = tmp_path / "invalid.yaml"
    seed = tmp_path / "measurements.csv"
    settings = model.settings
    settings["initial_conditions"]["cell_positions"].update(filename=str(seed))

    def reject(reason):
        path.write_text(model.to_yaml())
        result = launch(ROOT / "project_gpu", "--validate", path, timeout=60)
        assert result.returncode and reason in result.stderr + result.stdout, result

    header = "x,y,z,type,phase_index,replication_fraction,dna_nucleotide_fmol\n"
    seed.write_text(header + "25,25,0,epithelial,0,0.5,4\n")
    reject("replication phase")
    seed.write_text(header + "25,25,0,epithelial,1,0.5,0.0001\n")
    reject("DNA-bound inventory")
    seed.write_text(header + "25,25,0,epithelial,1,0,0\n")
    network = settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
    forks = network["replication"]["forks"]
    forks["early_kinase"] = "unmeasured"
    reject("unmeasured")
    forks["early_kinase"] = "cyclin_E_CDK2"
    network["replication"]["target_fmol"] = 4
    reject("derives its own target")
    del network["replication"]["target_fmol"]
    network["intrinsic_apoptosis"].update(mode="last_site_cleavage", target_sites=4)
    network["replication"]["death_rate_per_stress"] = 0.1
    reject("stress hazard")
    del network["replication"]["death_rate_per_stress"]
    next(s for s in network["species"] if s["name"] == "loaded_Apaf")["inventory"].pop("cytochrome_c")
    reject("protein inventory")


@pytest.mark.gpu
def test_empty_well_preserves_membrane_schema_and_delivered_amount(tmp_path):
    model = _drug_model()
    model.settings.pop("initial_conditions")
    model.settings["user_parameters"] = {"number_of_cells": {"type": "int", "value": 0}}
    model.settings["overall"]["max_time"] = 0.125
    model.settings["medium_schedule"] = [{"time": 0, "substrate": "drug", "fraction": 1, "concentration": 0.0001}]
    path = tmp_path / "empty.yaml"
    path.write_text(model.to_yaml())
    (image,) = _run(path, tmp_path / "empty")
    for frame in (Snapshot(tmp_path / "empty" / "initial.json"), image):
        assert frame.cell_count == 0
        assert "intracellular_drug" in {c["name"] for c in frame.metadata["cells"]["columns"]}
        assert frame.well_material_fmol()["intracellular"]["membrane_drug"] == 0
    assert image.metadata["medium_changes_applied"] == 1
    assert image.well_material_fmol()["field"]["drug"] == pytest.approx(0.1)


@pytest.mark.gpu
def test_membrane_contacts_use_intersection_before_mechanics_and_resume_on_the_next_step(tmp_path):
    model = _drug_model()
    settings = model.settings
    phenotype = settings["cell_definitions"][0]["phenotype"]
    phenotype["mechanics"] = {"cell_cell_repulsion_strength": 0, "cell_cell_adhesion_strength": 0}
    phenotype["intracellular_chemistry"] = {
        "species": [{"name": "A", "initial_fmol": 1, "inventory": {"protein": 1}},
                    {"name": "P", "inventory": {"protein": 1}}],
        "reactions": [{"name": "inactivate", "reactants": {"A": 1}, "products": {"P": 1}, "driver": "A",
                       "law": "first_order", "rate": 1, "regulators": [
                           {"source": "membrane_contacts", "units": "cells", "half": 1, "effect": "activate", "hill": 1}]}],
    }
    # Radius is about 8.4 microns. The third cell is inside the adhesion range only.
    seed = tmp_path / "touch.csv"
    seed.write_text("x,y,z,type\n20,50,0,epithelial\n35,50,0,epithelial\n54,50,0,epithelial\n")
    settings["initial_conditions"]["cell_positions"].update(filename=str(seed))
    settings["overall"]["max_time"] = 0.625
    path, checkpoint = tmp_path / "touch.yaml", tmp_path / "touch.pc"
    path.write_text(model.to_yaml())
    first, second, final = _run(path, tmp_path / "touch", "--checkpoint", checkpoint, "--checkpoint-interval", "0.5")
    np.testing.assert_array_equal(first.cell_column("membrane_contacts"), [1, 1, 0])
    np.testing.assert_array_equal(first.cell_column("chemical_pool_P"), 0)
    np.testing.assert_allclose(second.cell_column("chemical_pool_P"), [0.125, 0.125, 0])
    (replay,) = _run(path, tmp_path / "replay", "--resume", checkpoint)
    for name in ("membrane_contacts", "chemical_pool_P", "chemical_pool_A"):
        np.testing.assert_array_equal(final.cell_column(name), replay.cell_column(name))


@pytest.mark.gpu
def test_purified_enzyme_concentration_series_on_native_backend(tmp_path):
    from examples.flat_well.independent_inputs import enzyme_check

    rows = list(enzyme_check(tmp_path, ROOT / "project_gpu"))
    assert len(rows) == 7
    assert rows[0]["native_uM_per_s"] == 0
    assert rows[2]["native_uM_per_s"] == pytest.approx(0.3 * 0.57 / 2, rel=2e-6)
