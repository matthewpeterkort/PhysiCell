"""Exercise the complete chemistry path through the native CLI."""

import csv
import io
import math
import struct
from itertools import zip_longest
from pathlib import Path

import numpy as np
import pytest
from physicell import (
    CellPlate,
    DNADamage,
    InitialConditions,
    IntracellularChemistry,
    IntracellularReaction,
    IntracellularSpecies,
    Model,
    MolecularCheckpoint,
    ReactionRegulator,
    Replication,
    Snapshot,
)
from physicell.lineage import read_events
from physicell.study import WellStudy
from resident_cases import ROOT, launch, named, read_model, write_model
from well_cases import experiment_model

EXAMPLE = ROOT / "tests/fixtures/wells/experiment.yaml#mechanistic"
CHECKPOINT = ROOT / "tests/fixtures/wells/experiment.yaml#checkpoint"
DT = 0.25


def _run(model, destination, *flags):
    result = launch(ROOT / "project_gpu", model, "--run-dir", destination, "--snapshots", "on",
                    "--snapshot-format", "compact", "--capacity", "8", *flags, timeout=120)
    assert result.returncode == 0, result.stderr + result.stdout
    return [Snapshot(path) for path in sorted(destination.glob("output*.json"))]


@pytest.mark.gpu
def test_hdhb_export_depends_on_cdk_activity(tmp_path):
    example = ROOT / "examples/flat_well"
    study = WellStudy.from_yaml(example / "study.yaml").with_profile(
        example / "profiles/pilot/experiment.yaml#hdhb-reporter")
    data = next(study.resolve()).model.settings
    data["overall"]["max_time"] = 5
    data["save"]["full_data"]["interval"] = 5
    data.pop("medium_schedule", None)
    phenotype = data["cell_definitions"][0]["phenotype"]
    chemistry = phenotype["intracellular_chemistry"]
    # Keep active kinase fixed to isolate transport and remove DNA synthesis.
    del chemistry["replication"]
    chemistry["reactions"] = [r for r in chemistry["reactions"]
                              if r["name"].startswith("HDHB_")]
    final_ratios = []
    for label, amount in (("off", 0), ("on", 1)):
        named(chemistry["species"], "cyclin_E_CDK2")["initial_fmol"] = amount
        model = Model(settings=data)
        model.configure_initial_conditions(InitialConditions(cells_per_type=1, load_positions=False))
        path = tmp_path / f"{label}.yaml"
        path.write_text(model.to_yaml())
        frame = _run(path, tmp_path / label)[-1]
        nucleus = frame.cell_column("chemical_pool_HDHB_nuclear").item()
        cytoplasm = frame.cell_column("chemical_pool_HDHB_cytoplasmic").item()
        assert nucleus + cytoplasm == pytest.approx(0.00011, rel=1e-5)
        final_ratios.append(nucleus / cytoplasm)
    assert final_ratios[1] < final_ratios[0]


@pytest.mark.gpu
def test_daughters_resume_dna_synthesis_after_mitogen_returns(tmp_path):
    study = WellStudy.from_yaml(ROOT / "examples/flat_well/study.yaml")
    restore_min = 140
    traces = {}
    for p21 in (0, 0.004):
        for restored in (False, True):
            data = next(study.resolve()).model.settings
            data.update(
                domain=dict(x_min=-80, x_max=80, y_min=-80, y_max=80, z_min=-80, z_max=80,
                            dx=160, dy=160, dz=160, use_2D=True),
                track_lineage=True,
                save={"full_data": {"enable": True, "interval": 5}},
            )
            data["overall"]["max_time"] = 359
            data["options"]["random_seed"] = 17
            data["medium_schedule"] = [dict(time=5, substrate="mitogen", fraction=1, concentration=0)]
            if restored:
                data["medium_schedule"].append(
                    dict(time=restore_min, substrate="mitogen", fraction=1, concentration=0.00004))
            phenotype = data["cell_definitions"][0]["phenotype"]
            phenotype["cycle"]["initial_phase"] = 3
            pools = phenotype["intracellular_chemistry"]["species"]
            # Seed a mother in M so both daughters inherit the same configured pools.
            for name, amount in (("p21", p21), ("cyclin_D_CDK46", 0), ("cyclin_A_CDK", 0.00004)):
                named(pools, name)["initial_fmol"] = amount
            model = Model(settings=data)
            model.configure_initial_conditions(InitialConditions(cells_per_type=1, load_positions=False))
            label = f"p21-{p21}-restore-{restored}"
            path = tmp_path / f"{label}.yaml"
            if restored:
                path.write_text(model.to_yaml())
            else:
                write_model(model.settings, path)
            frames = {f.simulation_time: f for f in _run(path, tmp_path / label)}
            traces[p21, restored] = frames

    def pools(frame, name):
        return frame.cell_column("chemical_pool_" + name)

    def onset(frames):
        return next((t for t, frame in frames.items() if np.any(frame.cell_column("dna_nucleotide") > 0)),
                    float("inf"))

    for p21 in (0, 0.004):
        deprived, restored = traces[p21, False], traces[p21, True]
        before = restored[restore_min]
        assert before.cell_column("dna_nucleotide").tolist() == [0, 0]
        assert pools(restored[50], "CCND1_mRNA").min() > pools(before, "CCND1_mRNA").max() > 0
        for pool in ("CCND1_mRNA", "cyclin_D_CDK46", "cyclin_E_CDK2", "phospho_Treslin_TopBP1"):
            assert pools(restored[180], pool).sum() > pools(deprived[180], pool).sum()
        assert restore_min < onset(restored) < onset(deprived)
        assert restored[355].cell_column("dna_nucleotide").min() > 0
        # Neither partition nor the reactions create a Treslin inventory.
        for frames in (deprived, restored):
            for time in (50, 180, 355):
                assert sum(pools(frames[time], n).sum() for n in
                           ("Treslin", "phospho_Treslin", "phospho_Treslin_TopBP1")) == pytest.approx(
                               0.0001, rel=1e-4)
    early, delayed = traces[0, True], traces[0.004, True]
    assert pools(delayed[restore_min], "p21").min() > pools(early[restore_min], "p21").max()
    assert pools(delayed[180], "cyclin_E_CDK2").sum() < pools(early[180], "cyclin_E_CDK2").sum()
    assert onset(early) < onset(delayed)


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
    model = experiment_model("mechanistic")
    model.duration = 0.125
    model.settings.pop("medium_schedule")
    positions = tmp_path / "cells.csv"
    positions.write_text("x,y,z,type,phase_elapsed,phase_index\n0,0,0,cancer,0.75,2\n")
    model.settings["initial_conditions"]["cell_positions"] = dict(type="csv", enabled=True, folder=str(tmp_path), filename=positions.name)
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
def test_binomial_division_partitions_one_counted_molecule_once(tmp_path):
    model = read_model(EXAMPLE)
    model.pop("medium_schedule")
    model["overall"].update(max_time=1.625, dt_phenotype=0.25)
    phenotype = model["cell_definitions"][0]["phenotype"]
    phenotype.pop("metabolism")
    phenotype["cycle"]["initial_phase"] = 3
    phenotype["cycle"]["phase_durations"] = [
        {"index": index, "value": duration, "fixed_duration": True}
        for index, duration in enumerate((100, 0.5, 0.5, 0.5))
    ]
    phenotype["intracellular_chemistry"] = {
        "species": [{"name": "counted", "initial_fmol": 1 / 602_214_076}],
        "division_partition": [{"name": "molecule", "pools": ["counted"], "mode": "binomial"}],
    }
    configured = Model(settings=model)
    configured.configure_initial_conditions(InitialConditions(cells_per_type=1, load_positions=False))
    path = tmp_path / "binomial-division.yaml"
    write_model(configured.settings, path)
    frames = _run(path, tmp_path / "binomial-output")
    before, after = next((a, b) for a, b in zip(frames, frames[1:]) if a.cell_count == 1 and b.cell_count == 2)
    molecules = after.cell_column("chemical_pool_counted") * 602_214_076
    assert sorted(np.rint(molecules).astype(int)) == [0, 1]
    assert molecules.sum() == pytest.approx(1, abs=1e-6)


@pytest.mark.gpu
def test_empirical_division_uses_one_joint_share_row_for_both_sisters(tmp_path):
    def run(fixed_first, label):
        model = read_model(EXAMPLE)
        model.pop("medium_schedule")
        model["overall"].update(max_time=1.625, dt_phenotype=0.25)
        phenotype = model["cell_definitions"][0]["phenotype"]
        phenotype.pop("metabolism")
        phenotype["cycle"]["initial_phase"] = 3
        phenotype["cycle"]["phase_durations"] = [
            {"index": index, "value": duration, "fixed_duration": True}
            for index, duration in enumerate((100, 0.5, 0.5, 0.5))
        ]
        molecule = 1 / 602_214_076
        empirical = {
            "name": "paired", "pools": ["a", "b"], "mode": "empirical",
            "shares": [{"a": 1, "b": 0}, {"a": 0, "b": 1}],
        }
        fixed = {"name": "unrelated", "pools": ["control"], "mode": "fixed_fraction", "fraction": 0.4}
        phenotype["intracellular_chemistry"] = {
            "species": [{"name": name, "initial_fmol": molecule} for name in ("a", "b", "control")],
            "division_partition": [fixed, empirical] if fixed_first else [empirical, fixed],
        }
        configured = Model(settings=model)
        configured.configure_initial_conditions(InitialConditions(cells_per_type=1, load_positions=False))
        path = tmp_path / f"empirical-division-{label}.yaml"
        write_model(configured.settings, path)
        frames = _run(path, tmp_path / f"empirical-output-{label}")
        return next((a, b) for a, b in zip(frames, frames[1:]) if a.cell_count == 1 and b.cell_count == 2)[1]

    after = run(False, "empirical-first")
    reordered = run(True, "fixed-first")
    for frame in (after, reordered):
        a = np.rint(frame.cell_column("chemical_pool_a") * 602_214_076).astype(int)
        b = np.rint(frame.cell_column("chemical_pool_b") * 602_214_076).astype(int)
        assert set(zip(a.tolist(), b.tolist())) == {(1, 0), (0, 1)}
    assert after.cell_column("chemical_pool_a") == pytest.approx(reordered.cell_column("chemical_pool_a"))
    assert after.cell_column("chemical_pool_b") == pytest.approx(reordered.cell_column("chemical_pool_b"))


@pytest.mark.gpu
def test_kinase_recovery_after_washout_and_restart_inside_the_hysteresis_band(tmp_path):
    model = experiment_model("mechanistic")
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
        ("binding", {"reactants": {"Rb": 3}}, "two unit reactants"),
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
    settings["initial_conditions"]["cell_positions"] = dict(type="csv", enabled=True, folder=str(tmp_path), filename=initial.name)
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
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    staged = study.run(tmp_path / "staged", executable=ROOT / "project_gpu", backend="integration",
                       revision="fixture", capacity=8, diagnostic=True, checkpoint_interval=3,
                       temporary_snapshots=scratch)
    assert staged.read_bytes() == result.read_bytes()
    assert not list(scratch.iterdir())
    with result.open() as stream:
        rows = [row for row in csv.DictReader(stream) if row["field"] == "well"]
    assert len(rows) == 12
    for case in study.resolve():
        directory = result.parent / case.key
        saved = staged.parent / case.key
        for name in ("bath.csv", "lifetimes.csv", "native/lineage.csv", "native/cell_fate.csv"):
            assert (saved / name).read_bytes() == (directory / name).read_bytes()
        assert (saved / "native/latest.pc").is_file()
        assert not (saved / "native/final.json").exists()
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


def _finite_fork_settings():
    settings = read_model(EXAMPLE)
    del settings["medium_schedule"]
    settings["overall"].update(dt_diffusion=1, dt_phenotype=1, dt_mechanics=1, max_time=8.5)
    settings["save"]["full_data"]["interval"] = 1
    phenotype = settings["cell_definitions"][0]["phenotype"]
    del phenotype["metabolism"]
    # Four moving forks at 20 million bp/min finish a 602214076 bp test
    # template on minute eight. No kinase is left to start another origin.
    phenotype["intracellular_chemistry"] = {
        "substeps": 4,
        "species": [{"name": "kinase"}, {"name": "nucleotide", "initial_fmol": 2}],
        "replication": {"phase": 1, "exit_phase": 2, "nucleotide": "nucleotide", "forks": {
            "entry_phase": 0, "licensed_origins": 8, "initial_fired_origins": 2, "max_concurrent_forks": 4,
            "template_bp": 602214076, "nucleotides_per_bp": 1, "speed_bp_per_min": 20000000,
            "late_kinase": "kinase", "late_firing_per_mM_min": 1, "stall_per_min": 0, "restart_per_min": 0,
        }},
    }
    return settings


@pytest.mark.gpu
def test_recovery_enzymes_separate_activation_and_excision_in_the_same_well(tmp_path):
    example = ROOT / "examples/flat_well"
    study = WellStudy.from_yaml(example / "study.yaml")
    for component in ("fork-recovery", "drug-recovery-enzymes", "dormant-origins"):
        study = study.with_profile(example / f"profiles/pilot/experiment.yaml#{component}")
    study = study.with_profile(example / "study.yaml#caspase-turnover")
    _, treated = study.resolve()
    model = treated.model
    plate = tmp_path / "enzymes.csv"
    plate.write_text(
        "x,y,z,type,phase_index,phase_elapsed,pool_fmol.active_dCK,pool_fmol.active_MRE11\n"
        "30,30,0,epithelial,1,0,0,0.0001\n"
        "70,30,0,epithelial,1,0,0.0003,0\n"
        "30,70,0,epithelial,1,0,0.0003,0.0001\n"
    )
    model.settings["initial_conditions"]["cell_positions"] = dict(type="csv", enabled=True, filename=str(plate))
    path = tmp_path / "enzymes.yaml"
    path.write_text(model.to_yaml())
    frames = _run(path, tmp_path / "enzymes")
    frame = next(f for f in frames if f.simulation_time == 60)
    order = np.argsort(frame.cell_column("ID"))
    activated = frame.cell_column("chemical_pool_dFdCTP")[order]
    excised = frame.cell_column("chemical_pool_excised_gemcitabine")[order]
    assert activated[0] == 0 and min(activated[1:]) > 0
    assert excised[0] == excised[1] == 0 and excised[2] > 0
    assert frame.cell_column("analog_blocked_forks")[order[1]] > 0


@pytest.mark.gpu
def test_dormant_origins_copy_after_stalling_without_restarting_existing_forks(tmp_path):
    settings = _finite_fork_settings()
    network = settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
    network["substeps"] = 1
    network["species"].append({"name": "local", "initial_fmol": 1})
    forks = network["replication"]["forks"]
    # First four forks copy 80 Mbp then stall. Six spare origins can finish
    # the remaining 220 Mbp, using the same nucleotide pool.
    forks.update(template_bp=300000000, max_concurrent_forks=16, stall_per_min=100,
                 dormant_origins=dict(kinase="local", firing_per_mM_min=1000, sites_per_stalled_fork=2,
                                      regulators=[dict(source="substrate", name="compound", effect="activate",
                                                       half=1, units="mM", hill=1)]))
    path, checkpoint = tmp_path / "dormant.yaml", tmp_path / "dormant.pc"
    write_model(settings, path)
    blocked = _run(path, tmp_path / "blocked")[-1]
    assert blocked.cell_column("fired_dormant_origins").item() == 0
    assert blocked.cell_column("stalled_forks").item() == 4
    assert blocked.cell_column("current_phase").item() == 10
    settings["medium_schedule"] = [{"time": 2, "substrate": "compound", "fraction": 1, "concentration": 1}]
    write_model(settings, path)
    frames = _run(path, tmp_path / "rescue", "--checkpoint", checkpoint, "--checkpoint-interval", "5")
    initial = Snapshot(tmp_path / "rescue" / "initial.json")
    assert initial.cell_column("fired_dormant_origins").item() == 0
    resumed = _run(path, tmp_path / "replay", "--resume", checkpoint)
    assert resumed
    for frame in (*frames, *resumed):
        started = frame.simulation_time > 2
        assert frame.cell_column("fired_dormant_origins").item() == (6 if started else 0)
        assert frame.cell_column("fired_origins").item() == (8 if started else 2)
        assert frame.cell_column("restarted_forks").item() == 0
        assert frame.cell_column("dna_nucleotide").item() == pytest.approx(
            (300000000 if started else 80000000) / 602214076, abs=1e-6)
        assert (frame.cell_column("dna_nucleotide") + frame.cell_column("chemical_pool_nucleotide")).item() == pytest.approx(2)
    assert frames[-1].cell_column("current_phase").item() == 12


@pytest.mark.gpu
def test_caspase9_timer_changes_execution_and_preserves_bound_inventory(tmp_path):
    settings = _finite_fork_settings()
    phenotype = settings["cell_definitions"][0]["phenotype"]
    source = _drug_model().settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
    execution = source["intrinsic_apoptosis"]
    execution.update(mode="last_site_cleavage", target_sites=4, activation3_per_mM_min=1,
                     cleavage_per_mM_min=10, cytosolic_fraction=0.5)
    names = ("pore", "mitochondrial_c", "cytosolic_c", "apaf", "loaded_apaf", "pro9", "active9", "pro3", "active3")
    species = [dict(name=execution[k], inventory=named(source["species"], execution[k])["inventory"]) for k in names]
    named(species, "active9").update(initial_fmol=1, inventory={"caspase9": 1, "cytochrome_c": 7, "Apaf": 7})
    named(species, "pro3").update(initial_fmol=1)
    species.append(dict(name="released9", inventory={"caspase9": 1}))
    phenotype["intracellular_chemistry"] = dict(species=species, substeps=4, intrinsic_apoptosis=execution)
    for label, rate in (("short", 100000), ("long", 0.1)):
        execution["caspase9_timer"] = dict(released9="released9", release_per_min=rate)
        path, run = tmp_path / (label + ".yaml"), tmp_path / label
        write_model(settings, path)
        frames = _run(path, run)
        first = frames[0]
        bound = first.cell_column("chemical_pool_active9").item()
        assert bound == pytest.approx(math.exp(-rate), abs=1e-6)
        assert bound + first.cell_column("chemical_pool_released9").item() == pytest.approx(1)
        assert 7 * bound + first.cell_column("chemical_pool_loaded_Apaf").item() == pytest.approx(7)
        with (run / "cell_fate.csv").open() as f:
            events = [row["event"] for row in csv.DictReader(f)]
        assert events.count("apoptosis_commitment") == events.count("death_onset") == int(label == "long")


@pytest.mark.gpu
def test_finite_forks_finish_after_kinase_loss_and_restart(tmp_path):
    settings = _finite_fork_settings()
    path, checkpoint = tmp_path / "fork.yaml", tmp_path / "fork.pc"
    write_model(settings, path)
    frames = _run(path, tmp_path / "original", "--checkpoint", checkpoint, "--checkpoint-interval", "5")
    resumed = _run(path, tmp_path / "resumed", "--resume", checkpoint)
    assert [f.simulation_time for f in resumed] == [6, 7, 8, 9]
    for f in (*frames, *resumed):
        expected = min(1, f.simulation_time * 80000000 / 602214076)
        assert f.cell_column("dna_nucleotide").item() == pytest.approx(expected, abs=3e-6)
        assert f.cell_column("chemical_pool_nucleotide").item() == pytest.approx(2 - expected, abs=3e-6)
        assert f.cell_column("fired_origins").item() == 2
        assert f.cell_column("current_phase").item() == (10 if f.simulation_time < 8 else 12)


@pytest.mark.gpu
def test_refeeding_cannot_remove_a_dna_bound_fork_block(tmp_path):
    settings = _finite_fork_settings()
    settings["overall"]["max_time"] = 10.5
    settings["microenvironment_setup"]["substrates"].append({
        "name": "repair", "units": "mM", "initial_condition": 0,
        "physical_parameter_set": {"diffusion_coefficient": 0, "decay_rate": 0},
    })
    settings["medium_schedule"] = [
        {"time": 2, "substrate": "compound", "fraction": 1, "concentration": 1},
        {"time": 6, "substrate": "repair", "fraction": 1, "concentration": 1},
    ]
    phenotype = settings["cell_definitions"][0]["phenotype"]
    phenotype["metabolism"] = {"uptake": [], "membrane": [
        {"substrate": "compound", "kin": 20, "kout": 0, "transport_only": True},
    ]}
    chemistry = phenotype["intracellular_chemistry"]
    dose = 2 / 602214076
    chemistry["species"] = [{"name": "kinase"}, {"name": "nucleotide"},
                            {"name": "supply", "substrate": "compound"},
                            {"name": "analog", "initial_fmol": dose, "inventory": {"drug": 1}},
                            {"name": "excised", "inventory": {"drug": 1}}]
    chemistry["reactions"] = [{"name": "feed", "law": "first_order", "driver": "supply", "rate": 1,
                               "reactants": {"supply": 1}, "products": {"nucleotide": 1}}]
    replication = chemistry["replication"]
    replication.update(analog="analog", analog_weight=1)
    replication["forks"].update(stall_per_analog=1, recovery={
        "shortage_restart_per_min": 0.5, "analog_repair_per_min": 0.2, "excised_analog": "excised",
        "repair_regulators": [{"source": "substrate", "name": "repair", "effect": "activate",
                              "half": 1, "hill": 1, "units": "mM"}],
    })
    path, checkpoint = tmp_path / "recovery.yaml", tmp_path / "recovery.pc"
    write_model(settings, path)
    frames = _run(path, tmp_path / "full", "--checkpoint", checkpoint, "--checkpoint-interval", "6")
    resumed = _run(path, tmp_path / "resumed", "--resume", checkpoint)
    at = {int(f.simulation_time): f for f in frames}
    first, before_repair, after_repair = (at[t] for t in (1, 6, 8))
    def read(frame, key):
        return frame.cell_column(key).item()
    assert read(first, "nucleotide_starved_forks") > 0
    assert read(first, "analog_blocked_forks") > 0
    assert read(before_repair, "nucleotide_starved_forks") < read(first, "nucleotide_starved_forks")
    assert read(before_repair, "analog_blocked_forks") == read(first, "analog_blocked_forks")
    assert read(before_repair, "chemical_pool_excised") == 0
    assert read(after_repair, "analog_blocked_forks") < read(before_repair, "analog_blocked_forks")
    assert read(after_repair, "chemical_pool_excised") > 0
    for frame in frames:
        assert (read(frame, "dna_analog") + read(frame, "chemical_pool_analog")
                + read(frame, "chemical_pool_excised")) == pytest.approx(dose, abs=1e-13)
    for a, b in zip(frames[-len(resumed):], resumed, strict=True):
        for key in ("nucleotide_starved_forks", "analog_blocked_forks", "dna_analog", "chemical_pool_excised"):
            np.testing.assert_array_equal(a.cell_column(key), b.cell_column(key))


@pytest.mark.gpu
def test_stalled_forks_resume_when_the_recovery_signal_returns(tmp_path):
    settings = _finite_fork_settings()
    settings["medium_schedule"] = [{"time": 4, "substrate": "compound", "fraction": 1, "concentration": 1}]
    chemistry = settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
    chemistry["substeps"] = 1
    forks = chemistry["replication"]["forks"]
    forks.update(stall_per_min=100, restart_per_min=1, restart_regulators=[
        {"source": "substrate", "name": "compound", "half": 1, "units": "mM", "effect": "activate", "hill": 1},
    ])
    path = tmp_path / "recovery.yaml"
    write_model(settings, path)
    gated = _run(path, tmp_path / "gated")
    del forks["restart_regulators"]
    write_model(settings, path)
    fixed = _run(path, tmp_path / "fixed")
    early = next(f for f in gated if f.simulation_time == 4)
    ungated = next(f for f in fixed if f.simulation_time == 4)
    assert early.cell_column("restarted_forks").item() == 0
    assert early.cell_column("stalled_forks").item() == pytest.approx(4)
    assert ungated.cell_column("restarted_forks").item() > 0
    assert gated[-1].cell_column("restarted_forks").item() > 0
    assert gated[-1].cell_column("dna_nucleotide").item() > early.cell_column("dna_nucleotide").item()
    assert gated[-1].cell_column("fired_origins").item() == 2


@pytest.mark.gpu
def test_forks_wait_for_the_limiting_base_and_resume_from_the_well(tmp_path):
    settings = _finite_fork_settings()
    settings["overall"]["max_time"] = 14.5
    settings["medium_schedule"] = [{"time": 6, "substrate": "compound", "fraction": 1, "concentration": 1}]
    phenotype = settings["cell_definitions"][0]["phenotype"]
    phenotype["metabolism"] = {"uptake": [], "membrane": [
        {"substrate": "compound", "kin": 20, "kout": 0, "transport_only": True},
    ]}
    chemistry = phenotype["intracellular_chemistry"]
    chemistry["species"].extend([
        {"name": "source", "substrate": "compound", "inventory": {"A": 1}},
        {"name": "A", "initial_fmol": 0.1875, "inventory": {"A": 1}},
        {"name": "G", "initial_fmol": 1}, {"name": "T", "initial_fmol": 1},
    ])
    chemistry["reactions"] = [{"name": "supply", "law": "first_order", "driver": "source",
                               "rate": 1, "reactants": {"source": 1}, "products": {"A": 1}}]
    # One round costs 0.25 fmol of the primary nucleotide, 0.25 G, 0.75 A
    # and 0.75 T. Only A starts below the required amount.
    chemistry["replication"]["forks"].update(
        nucleotides_per_bp=0.25, additional_nucleotides_per_bp={"A": 0.75, "G": 0.25, "T": 0.75})
    path, checkpoint = tmp_path / "feed.yaml", tmp_path / "feed.pc"
    write_model(settings, path)
    frames = _run(path, tmp_path / "before", "--checkpoint", checkpoint, "--checkpoint-interval", "8")
    resumed = _run(path, tmp_path / "restart", "--resume", checkpoint)
    assert len(resumed) == 7
    for frame in (*frames, *resumed):
        t = frame.simulation_time
        material = frame.well_material_fmol()
        amounts = material["intracellular"]
        copied = amounts["dna_nucleotide"]
        assert copied + amounts["chemical_pool_nucleotide"] == pytest.approx(2, abs=5e-6)
        assert copied + amounts["chemical_pool_G"] == pytest.approx(1, abs=5e-6)
        assert 3 * copied + amounts["chemical_pool_T"] == pytest.approx(1, abs=5e-6)
        total_a = 3 * copied + amounts["chemical_pool_A"] + amounts["membrane_compound"] + material["field"]["compound"]
        assert total_a == pytest.approx(0.1875 + (64 if t > 6 else 0), abs=2e-5)
        if 2 <= t <= 6:
            assert copied == pytest.approx(0.0625, abs=2e-6)
            assert frame.cell_column("current_phase").item() == 10
        if t == 15:
            assert copied == pytest.approx(0.25, abs=2e-6)
            assert frame.cell_column("current_phase").item() == 12
    for frame, replay in zip(frames[-len(resumed):], resumed, strict=True):
        for label in ("chemical_pool_A", "dna_nucleotide", "replication_progress", "current_phase"):
            np.testing.assert_array_equal(frame.cell_column(label), replay.cell_column(label))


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
    settings["initial_conditions"]["cell_positions"] = dict(type="csv", enabled=True, filename=str(plated))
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
        cfg["initial_conditions"]["cell_positions"] = dict(type="csv", enabled=True, filename=str(plated))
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
    settings["initial_conditions"]["cell_positions"] = dict(type="csv", enabled=True, filename=str(seed))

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
    settings["initial_conditions"]["cell_positions"] = dict(type="csv", enabled=True, filename=str(seed))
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
    from chemistry_fixtures import dck_model

    concentrations = (0, 20, 46.7, 100, 250, 500, 1000)
    positions = tmp_path / "concentrations.csv"
    positions.write_text("x,y,z,type,pool_fmol.parent\n" + "".join(
        f"{20 + i * 25},100,0,compartment,{concentration / 1000}\n"
        for i, concentration in enumerate(concentrations)))
    model = dck_model(positions)
    path = tmp_path / "model.yaml"
    path.write_text(model.to_yaml())
    result = launch(ROOT / "project_gpu", path, "--run-dir", tmp_path / "native", "--snapshots", "on",
                    "--snapshot-format", "compact", "--capacity", "16", timeout=120)
    assert result.returncode == 0, result.stderr
    rates = Snapshot(tmp_path / "native/final.json").cell_column("chemical_rate_compartment.activation")
    measured = rates * 1000 / 60
    expected = [0.3 * 0.57 * dose / (46.7 + dose) if dose else 0 for dose in concentrations]
    np.testing.assert_allclose(measured, expected, rtol=2e-6, atol=1e-10)


def require_common_history(left, right, *, at_min, checkpoints):
    """Compare native events and checkpoint state while ignoring schedule fingerprints."""
    def events(folder):
        return sorted((e.time, e.kind, e.cell, e.detail)
                                       for e in read_events(Path(folder)) if e.time <= at_min)
    if events(left) != events(right):
        raise AssertionError("Pre-intervention lineage or fate events differ")

    def blocks(path):
        with Path(path).open("rb") as stream:
            header = stream.read(36)
            if len(header) != 36 or header[:8] != b"PCCUDA01" or struct.unpack_from("<d", header, 28)[0] != at_min:
                raise AssertionError("Expected checkpoint at intervention time")
            yield header[:16] + header[24:]
            remaining = Path(path).stat().st_size - 44
            while remaining:
                chunk = stream.read(min(remaining, 1 << 20))
                if not chunk:
                    raise AssertionError("Truncated checkpoint")
                yield chunk
                remaining -= len(chunk)

    for a, b in zip_longest(*(blocks(path) for path in checkpoints)):
        if a != b:
            raise AssertionError("Pre-intervention checkpoint state differs")


@pytest.mark.gpu
def test_timed_dormant_firing_matches_the_same_preintervention_state(tmp_path):

    cfg = _finite_fork_settings()
    network = cfg["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
    network["species"].append({"name": "local", "initial_fmol": 1})
    network["replication"]["forks"].update(
        max_concurrent_forks=16, stall_per_min=0.05,
        dormant_origins=dict(kinase="local", firing_per_mM_min=100, sites_per_stalled_fork=2,
                             regulators=[dict(source="substrate", name="compound", effect="activate",
                                              half=1, units="mM", hill=1)]))
    frames = {}
    for label, amount in (("sham", 0), ("repeat", 0), ("switch", 1)):
        cfg["medium_schedule"] = [dict(time=5, substrate="compound", fraction=1, concentration=amount)]
        path = tmp_path / (label + ".yaml")
        write_model(cfg, path)
        frames[label] = _run(path, tmp_path / label, "--checkpoint", tmp_path / (label + ".pc"),
                             "--checkpoint-interval", "5")
        if label != "sham":
            require_common_history(tmp_path / "sham", tmp_path / label, at_min=5,
                                   checkpoints=(tmp_path / "sham.pc", tmp_path / (label + ".pc")))
    for a, b, c in zip(*frames.values(), strict=True):
        for name in ("active_forks", "dna_nucleotide", "fired_dormant_origins"):
            np.testing.assert_array_equal(a.cell_column(name), b.cell_column(name))
            if a.simulation_time <= 5:
                np.testing.assert_array_equal(a.cell_column(name), c.cell_column(name))
    assert frames["switch"][-1].cell_column("fired_dormant_origins").item() > 0
    assert frames["sham"][-1].cell_column("fired_dormant_origins").item() == 0


@pytest.mark.gpu
def test_fork_pulse_counts_first_restoration_once_and_keeps_chemistry_unchanged(tmp_path):
    cfg = _finite_fork_settings()
    network = cfg["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
    forks = network["replication"]["forks"]
    forks.update(stall_per_min=100, restart_per_min=100)
    network["substeps"] = 1
    path = tmp_path / "label.yaml"
    write_model(cfg, path)
    baseline = _run(path, tmp_path / "unmarked")
    forks["label_at_min"] = 0
    write_model(cfg, path)
    original = _run(path, tmp_path / "pulse", "--checkpoint", tmp_path / "pulse.pc", "--checkpoint-interval", "5")
    replay = _run(path, tmp_path / "restored", "--resume", tmp_path / "pulse.pc")
    for a, b in zip(baseline, original, strict=True):
        for key in ("dna_nucleotide", "active_forks", "stalled_forks", "restarted_forks"):
            np.testing.assert_array_equal(a.cell_column(key), b.cell_column(key))
    for frame in (original[-1], replay[-1]):
        assert frame.cell_column("pulse_first_stops").item() == 4
        assert frame.cell_column("pulse_first_resumed").item() == 4
        assert frame.cell_column("pulse_repeat_stops").item() > 4


@pytest.mark.gpu
def test_fork_response_separates_extension_gap_and_protection(tmp_path):
    def run(name, route, enzyme=0.01, protector=0, kinase=0):
        settings = _finite_fork_settings()
        network = settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
        network["substeps"] = 1
        amounts = {"drug": 0.01, "pol": enzyme, "bound": 0, "kin": kinase, "primase": 1,
                   "fill": 0, "motor": 1, "restore": 0, "shield": protector, "held": 0,
                   "nuclease": 1, "energy": 1, "spent": 0, "removed": 0, "removed_drug": 0}
        network["species"].extend(dict(name=k, initial_fmol=v) for k, v in amounts.items())
        replication = network["replication"]
        replication.update(analog="drug", analog_weight=1)
        forks = replication["forks"]
        forks.update(stall_per_analog=1, recovery=dict(shortage_restart_per_min=0), label_at_min=0)
        if route == "extend":
            forks["tolerance"] = dict(polymerase="pol", bound_polymerase="bound", tract_bp=1000000,
                                      speed_bp_per_min=10000000, recruitment_per_mM_min=100000,
                                      release_per_min=0, regulators=[dict(source="species", name="kin",
                                      effect="inhibit", half=0.001, units="mM", hill=4)])
        if route == "skip":
            forks["repriming"] = dict(primase="primase", fill_enzyme="fill", gap_bp=1000,
                                      recruitment_per_mM_min=10000, fill_bp_per_min=10, exit_policy="block")
        if route == "reverse":
            forks["remodeling"] = dict(
                obstruction="analog", remodeler="motor", restorer="restore", protector="shield",
                bound_protector="held", nuclease="nuclease", energy_pool="energy", spent_energy_pool="spent",
                reversal_per_mM_min=10000, restore_per_mM_min=100, binding_per_mM_min=10000,
                release_per_min=0, collapse_per_min=0, degradation_bp_per_min=10000,
                accessible_bp=100000, atp_per_reversal=10, atp_per_restoration=10,
                nuclease_turnover_per_min=10, products={"nucleotide": "removed", "drug": "removed_drug"})
        network.update(IntracellularChemistry._read(network)._settings())
        path, checkpoint = tmp_path / (name + ".yaml"), tmp_path / (name + ".pc")
        write_model(settings, path)
        frames = _run(path, tmp_path / name, "--checkpoint", checkpoint, "--checkpoint-interval", "5")
        replay = _run(path, tmp_path / (name + "-replay"), "--resume", checkpoint)
        for column in ("active_forks", "dna_analog", "fork_engaged", "fork_gaps", "fork_reversed", "fork_degraded"):
            np.testing.assert_array_equal(replay[-1].cell_column(column), frames[-1].cell_column(column))
        return lambda column: frames[-1].cell_column(column).item()

    extend = run("active", "extend")
    assert extend("fork_bypasses") > 0 and extend("fork_gaps") == 0
    assert extend("chemical_pool_pol") + extend("chemical_pool_bound") == pytest.approx(0.01)
    assert extend("dna_analog") + extend("chemical_pool_drug") == pytest.approx(0.01)
    assert run("depleted", "extend", enzyme=0)("fork_bypasses") == 0
    assert run("inhibited", "extend", kinase=1)("fork_bypasses") < extend("fork_bypasses")
    skip = run("skip", "skip")
    assert skip("fork_gaps") == pytest.approx(skip("fork_reprimed") * 1000)
    assert skip("fork_gaps") > 0 and skip("fork_bypasses") == 0
    exposed = run("exposed", "reverse")
    shielded = run("shielded", "reverse", protector=1)
    assert exposed("fork_reversed") > 0 and exposed("fork_degraded") > shielded("fork_degraded")
    assert exposed("chemical_pool_removed") + exposed("chemical_pool_removed_drug") == pytest.approx(
        exposed("fork_degraded") / 602214076)
    assert exposed("chemical_pool_nucleotide") + exposed("dna_nucleotide") + exposed("chemical_pool_removed") == pytest.approx(2)



@pytest.mark.gpu
def test_chromatin_controls_paid_transcription_and_erasure_after_switch(tmp_path):
    def run(erase):
        settings = _finite_fork_settings()
        settings["medium_schedule"] = [{"time": 2, "substrate": "compound", "fraction": 1, "concentration": 1}]
        network = settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
        network["record_fluxes"] = True
        network["species"] += [{"name": "precursor", "initial_fmol": 1}, {"name": "message"}]
        network["reactions"] = [dict(name="transcribe", rate=0.05, reactants={"precursor": 1}, products={"message": 1})]
        network["chromatin"] = [dict(name="reporter", transcription=["transcribe"], initial_accessible=0,
            initial_persistent=1, initial_reversible=0, accessible_output=1, reversible_output=0, persistent_output=0,
            write_per_min=0, lock_per_min=0, reopen_per_min=0, erase_per_min=erase, maintenance=1,
            eraser=[dict(source="substrate", name="compound", units="mM", half=1, effect="activate", hill=1)])]
        path, checkpoint = tmp_path / f"{erase}.yaml", tmp_path / f"{erase}.pc"
        write_model(settings, path)
        frames = _run(path, tmp_path / str(erase), "--checkpoint", checkpoint, "--checkpoint-interval", "5")
        replay = _run(path, tmp_path / f"replay-{erase}", "--resume", checkpoint)
        for column in ("chromatin_persistent_reporter", "chemical_pool_message"):
            np.testing.assert_array_equal(replay[-1].cell_column(column), frames[-1].cell_column(column))
        assert frames[0].cell_column("chemical_pool_message").item() == 0
        for frame in frames:
            exposure = max(0, frame.simulation_time - 2)
            expected = math.exp(-0.5 * erase * exposure)
            assert frame.cell_column("chromatin_persistent_reporter").item() == pytest.approx(expected, abs=2e-6)
        return frames[-1]

    locked = run(0)
    erased = run(math.log(2) / 3)
    assert locked.cell_column("chemical_pool_message").item() == 0
    message = erased.cell_column("chemical_pool_message").item()
    assert message > 0
    assert message + erased.cell_column("chemical_pool_precursor").item() == pytest.approx(1)


@pytest.mark.gpu
def test_synthetic_mediator_from_finite_precursor_to_receiver(tmp_path):
    def run(name, secretion=2, sensing=0.5):
        model = read_model(ROOT / "tests/fixtures/wells/experiment.yaml#withdrawal-mediator")
        sender, receiver = model["cell_definitions"]
        sender["phenotype"]["metabolism"]["membrane"][0]["kout"] = secretion
        receiver["phenotype"]["intracellular_chemistry"]["reactions"][0]["rate"] = sensing
        path = tmp_path / (name + ".yaml")
        write_model(model, path)
        frames = _run(path, tmp_path / name)
        before = next(frame for frame in frames if frame.simulation_time == 4)
        after = next(frame for frame in frames if frame.simulation_time == 5)
        amounts = before.well_material_fmol()
        cells = amounts["intracellular"]
        total = amounts["field"]["ligand"] + cells["membrane_ligand"] + cells["chemical_pool_precursor"]
        assert total == pytest.approx(1, abs=2e-6)
        return amounts["field"]["ligand"], cells["chemical_pool_active"], after.well_material_fmol()["field"]["ligand"]

    medium, active, after = run("open")
    assert medium > after and active > 0
    assert run("sealed", secretion=0)[:2] == (0, 0)
    assert run("insensitive", sensing=0)[:2] == pytest.approx((medium, 0))


@pytest.mark.gpu
def test_reversible_carrier_shares_one_voxel_and_washes_out(tmp_path):
    from physicell import MembraneExchange, Metabolism, ReversibleCarrier

    def run(label, capacity, competitor, *, secondary=None):
        settings = _finite_fork_settings()
        medium = settings["microenvironment_setup"]["substrates"]
        medium[0]["initial_condition"] = 0.01
        medium.append({**medium[0], "name": "competitor", "initial_condition": competitor})
        settings["medium_schedule"] = [
            dict(time=4, substrate="compound", fraction=1, concentration=0),
            dict(time=4, substrate="competitor", fraction=1, concentration=0)]
        plate = tmp_path / "plate.csv"
        plate.write_text("x,y,z,type\n-10,0,0,cancer\n10,0,0,cancer\n")
        settings["initial_conditions"]["cell_positions"] = dict(type="csv", enabled=True, filename=str(plate))
        phenotype = settings["cell_definitions"][0]["phenotype"]
        primary = ReversibleCarrier(capacity_fmol_per_min=capacity, half_mM=0.01,
                                    competitor="competitor", competitor_half_mM=0.001)
        carriers = {"carrier": primary} if secondary is None else {"carriers": {
            "primary": primary, "secondary": ReversibleCarrier(capacity_fmol_per_min=secondary, half_mM=0.02),
        }}
        phenotype["metabolism"] = Metabolism(uptake=(), membrane=[MembraneExchange(
            substrate="compound", transport_only=True, kin=0, kout=0, **carriers)])._settings()
        path = tmp_path / (label + ".yaml")
        write_model(settings, path)
        frames = _run(path, tmp_path / label)
        before = next(f for f in frames if f.simulation_time == 4)
        material = before.well_material_fmol()
        total = material["field"]["compound"] + material["intracellular"]["membrane_compound"]
        assert total == pytest.approx(0.64, abs=3e-6)
        a, b = before.cell_column("intracellular_compound")
        assert a == pytest.approx(b, abs=1e-6)
        return a, frames[-1].cell_column("intracellular_compound")[0]

    open_pool, washed = run("open", 0.01, 0)
    assert open_pool > washed >= 0
    assert run("competitive", 0.01, 0.1)[0] < open_pool
    assert run("disabled", 0, 0) == (0, 0)
    assert run("limiting", 100, 0)[0] > 0
    assert run("named-primary", 0.01, 0, secondary=0) == (open_pool, washed)
    assert run("named-disabled", 0, 0, secondary=0) == (0, 0)
    secondary_only = run("secondary-only", 0, 0, secondary=0.01)[0]
    both_pool, both_washed = run("both", 0.01, 0, secondary=0.01)
    assert both_pool > max(open_pool, secondary_only)
    assert 0 <= both_washed < both_pool
    assert secondary_only < run("both-competitive", 0.01, 0.1, secondary=0.01)[0] < both_pool
    invalid = read_model(tmp_path / "both.yaml")
    membrane, = invalid["cell_definitions"][0]["phenotype"]["metabolism"]["membrane"]
    membrane["carrier"] = membrane["carriers"]["primary"]
    path = tmp_path / "mixed-carrier-syntax.yaml"
    write_model(invalid, path)
    result = launch(ROOT / "project_gpu", "--validate", path, timeout=60)
    assert result.returncode == 1
    assert "Use either carrier or named carriers" in result.stderr


@pytest.mark.gpu
def test_named_break_repair_controls_checkpoint_and_replay(tmp_path):
    def run(label, enzyme):
        settings = _finite_fork_settings()
        network = settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
        network["species"] += [dict(name="repair", initial_fmol=enzyme),
                               dict(name="inactive", initial_fmol=1), dict(name="active")]
        network["lesion_classes"] = [
            dict(lesion_class="breaks", daughter_fraction=0.5, repair_routes=[
                dict(name="joining", enzyme="repair", turnover_per_min=1, rate_per_min=math.log(2))]),
            dict(lesion_class="oxidative", daughter_fraction=0.25, initial_lesions=5)]
        network["reactions"] = [dict(name="sense", driver="inactive", law="first_order", rate=0.1,
            reactants={"inactive": 1}, products={"active": 1},
            regulators=[dict(source="lesion", name="breaks", units="lesions", half=2, effect="activate", hill=1)])]
        plate = tmp_path / "damage.csv"
        plate.write_text("x,y,z,type,dna_lesions.breaks\n0,0,0,cancer,8\n")
        settings["initial_conditions"]["cell_positions"] = dict(type="csv", enabled=True, filename=str(plate))
        path, cp = tmp_path / (label + ".yaml"), tmp_path / (label + ".pc")
        write_model(settings, path)
        frames = _run(path, tmp_path / label, "--checkpoint", cp, "--checkpoint-interval", "5")
        replay = _run(path, tmp_path / (label + "-resume"), "--resume", cp)
        for frame in frames:
            breaks = frame.cell_column("dna_lesions_cancer.breaks").item()
            paid = frame.cell_column("dna_repair_cancer.breaks_joining").item()
            assert breaks == pytest.approx(8 * 0.5 ** frame.simulation_time if enzyme else 8, rel=2e-5)
            assert breaks + paid == pytest.approx(8, abs=1e-5)
            assert frame.cell_column("dna_lesions_cancer.oxidative").item() == 5
        for column in ("chemical_pool_active", "dna_lesions_cancer.breaks", "dna_repair_cancer.breaks_joining"):
            np.testing.assert_array_equal(replay[-1].cell_column(column), frames[-1].cell_column(column))
        return frames[-1].cell_column("chemical_pool_active").item()

    assert run("repair", 0.01) < run("no_repair", 0)


@pytest.mark.gpu
def test_dctp_feedback_acts_before_incorporation(tmp_path):
    profile = ROOT / "examples/flat_well/profiles/pilot/experiment.yaml#dctp-feedback"
    feedback = read_model(profile)["settings"]["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
    def run(label, dctp, enabled):
        settings = _finite_fork_settings()
        network = settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
        del network["replication"]
        network["species"] = [dict(name=name, initial_fmol=value)
                              for name, value in (("parent", 1), ("dCTP", dctp), ("dFdCMP", 0), ("ATP", 1), ("ADP", 0))]
        request = dict(name="first_phosphate", law="mass_action", rate=0.01,
                       reactants={"parent": 1, "ATP": 1}, products={"dFdCMP": 1, "ADP": 1})
        if enabled:
            request.update(feedback["reactions"][0])
        network["reactions"] = [request]
        path = tmp_path / (label + ".yaml")
        write_model(settings, path)
        first = _run(path, tmp_path / label)[0]
        amount = first.cell_column("chemical_pool_dFdCMP").item()
        assert amount == pytest.approx(first.cell_column("chemical_pool_ADP").item())
        return amount
    baseline = run("reference", 0, False)
    assert run("without_feedback", 1, False) == baseline
    assert run("with_feedback", 1, True) < run("zero_dctp", 0, True) == baseline


@pytest.mark.gpu
def test_delayed_termination_requires_an_extra_base_and_preserves_tracer(tmp_path):
    def run(label, extra, extension):
        settings = _finite_fork_settings()
        network = settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
        network["substeps"] = 1
        network["species"].append({"name": "analog", "initial_fmol": 2})
        network["replication"].update(analog="analog", analog_weight=1)
        forks = network["replication"]["forks"]
        forks.update(stall_per_analog=1, label_at_min=0, recovery={"shortage_restart_per_min": 0},
                     termination={"extension_nt": extra, "extension_per_min": extension})
        path, cp = tmp_path / (label + ".yaml"), tmp_path / (label + ".pc")
        write_model(settings, path)
        frames = _run(path, tmp_path / label, "--checkpoint", cp, "--checkpoint-interval", "5")
        replay = _run(path, tmp_path / (label + "-resume"), "--resume", cp)
        for column in ("fork_pending_extension", "fork_masked_total", "analog_blocked_forks", "dna_analog"):
            np.testing.assert_array_equal(frames[-1].cell_column(column), replay[-1].cell_column(column))
        assert frames[-1].cell_column("pulse_first_stops").item() == pytest.approx(4)
        assert frames[-1].cell_column("pulse_first_resumed").item() == 0
        return frames

    immediate = run("immediate", 0, 0)
    waiting = run("waiting", 1, 0)
    delayed = run("delayed", 1, 1)
    assert immediate[-1].cell_column("analog_blocked_forks").item() == pytest.approx(4)
    assert waiting[-1].cell_column("fork_pending_extension").item() == pytest.approx(4)
    assert waiting[-1].cell_column("analog_blocked_forks").item() == 0
    for frame in delayed:
        expected = 4 * math.exp(-(frame.simulation_time - 1))
        assert frame.cell_column("fork_pending_extension").item() == pytest.approx(expected, abs=2e-6)
        assert frame.cell_column("fork_masked_total").item() == pytest.approx(4 - expected, abs=2e-6)
        assert frame.cell_column("analog_blocked_forks").item() == pytest.approx(4 - expected, abs=2e-6)
        assert frame.cell_column("dna_analog").item() * 602214076 == pytest.approx(4, abs=2e-5)


@pytest.mark.gpu
def test_damage_response_pulse_preserves_common_history_and_replays(tmp_path):
    from chemistry_fixtures import damage_response_model

    model = damage_response_model()
    plate = tmp_path / "single.csv"
    positions = model.settings["initial_conditions"]["cell_positions"]
    seed_cells = CellPlate(cells=positions["cells"], defaults=positions.get("defaults", {}))
    with io.StringIO(seed_cells.csv_text()) as src, plate.open("w") as dst:
        rows = csv.DictReader(src)
        writer = csv.DictWriter(dst, rows.fieldnames)
        writer.writeheader()
        writer.writerow(next(row for row in rows if row["phase_index"] == "1"))
    settings = model.settings
    settings["initial_conditions"]["cell_positions"] = dict(type="csv", enabled=True, filename=str(plate))
    settings["overall"]["max_time"] = 38.5
    settings["save"]["full_data"]["interval"] = 1
    network = settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
    network["replication"]["forks"]["label_at_min"] = 3
    results = {}
    for label, concentration in (("continuous", 1e-5), ("sham", 1e-5), ("washout", 0)):
        settings["medium_schedule"] = [
            dict(time=4, substrate="drug", fraction=1, concentration=1e-5),
            dict(time=20, substrate="drug", fraction=1, concentration=concentration)]
        path, cp = tmp_path / (label + ".yaml"), tmp_path / (label + ".pc")
        path.write_text(model.to_yaml())
        frames = _run(path, tmp_path / label, "--checkpoint", cp, "--checkpoint-interval", "20")
        if label != "continuous":
            require_common_history(tmp_path / "continuous", tmp_path / label, at_min=20,
                                   checkpoints=(tmp_path / "continuous.pc", cp))
        results[label] = frames[-1]
    resumed = _run(path, tmp_path / "resumed", "--resume", cp)
    for column in ("pulse_labeled", "pulse_first_resumed", "pulse_new_origins", "fork_masked_total",
                   "fork_cleaved", "dna_lesions_epithelial.breaks", "chemical_pool_active_ATM",
                   "chemical_pool_dFdCTP", "dna_analog", "replication_progress"):
        np.testing.assert_array_equal(results["continuous"].cell_column(column), results["sham"].cell_column(column))
        np.testing.assert_array_equal(results["washout"].cell_column(column), resumed[-1].cell_column(column))
    assert results["washout"].cell_column("pulse_labeled").item() > 0
    assert results["washout"].cell_column("dna_analog").item() > 0
    assert results["washout"].cell_column("intracellular_drug").item() < results["continuous"].cell_column("intracellular_drug").item()


@pytest.mark.gpu
def test_g1_challenge_restores_mitogen_to_matched_live_cells(tmp_path):
    from dataclasses import replace

    study = WellStudy.from_yaml(ROOT / "examples/flat_well/study.yaml#g1-challenge")
    plan = study.observation
    rule = replace(plan.withdrawal, followup_min=360)
    study = replace(study, observation=replace(plan, withdrawal=rule),
                    protocol=replace(study.protocol, end_min=rule.end))
    out = tmp_path / "challenge"
    study.run(out, executable=ROOT / "project_gpu", backend="integration",
              revision="fixture", capacity=8, diagnostic=True)
    values = {}
    for case in study.resolve():
        with (out / case.key / "withdrawal.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 2
        assert all(row["challenge_phase"] == "G1" and not row["first_energy_shortfall_min"] for row in rows)
        values[case.well.name] = rows
    for a, b in zip(values["maintained"], values["released"], strict=True):
        assert a["challenge_chemical_pool_p16"] == b["challenge_chemical_pool_p16"]
        assert float(a["final_chemical_pool_p16"]) > float(b["final_chemical_pool_p16"])
        assert a["outcome"] == "viable_withdrawal"
        assert b["outcome"] == "reentry"


@pytest.mark.gpu
def test_polymerase_selection_and_handoff_separate_tract_completion_from_restart(tmp_path):
    def run(name, handoff, turnover, *, typed=False):
        settings = _finite_fork_settings()
        network = settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
        network["substeps"] = 1
        amounts = {"drug": 0.01, "replicase": 0.001, "pol": 0.01, "bound": 0}
        network["species"].extend(dict(name=k, initial_fmol=v) for k, v in amounts.items())
        network["replication"]["analog"] = "drug"
        forks = network["replication"]["forks"]
        forks.update(
            stall_per_analog=1, label_at_min=0,
            recovery=dict(shortage_restart_per_min=0),
            termination=dict(extension_nt=0, extension_per_min=0),
            polymerase=dict(enzyme="replicase", nucleotide_km_mM=0.01, analog_km_mM=0.1,
                            nucleotide_kcat_per_min=1e8, analog_kcat_per_min=turnover),
            tolerance=dict(polymerase="pol", bound_polymerase="bound", tract_bp=10000,
                           speed_bp_per_min=1e6, recruitment_per_mM_min=1e6, release_per_min=0,
                           handoff_per_mM_min=handoff),
        )
        if typed:
            network.update(IntracellularChemistry._read(network)._settings())
        path, checkpoint = tmp_path / (name + ".yaml"), tmp_path / (name + ".pc")
        write_model(settings, path)
        frames = _run(path, tmp_path / name, "--checkpoint", checkpoint, "--checkpoint-interval", "5")
        replay = _run(path, tmp_path / (name + "-replay"), "--resume", checkpoint)
        for column in ("pulse_first_resumed", "fork_handoff_waiting", "fork_handoff_returned",
                       "chemical_pool_bound", "fork_bypasses", "replication_progress", "active_forks"):
            np.testing.assert_array_equal(replay[-1].cell_column(column), frames[-1].cell_column(column))
        for frame in frames:
            def value(key):
                return frame.cell_column(key).item()

            assert value("chemical_pool_pol") + value("chemical_pool_bound") == pytest.approx(0.01)
            assert value("chemical_pool_drug") + value("dna_analog") == pytest.approx(0.01)
            held = value("fork_handoff_waiting") + value("fork_engaged")
            assert value("chemical_pool_bound") * 602214076 == pytest.approx(held, abs=2e-5)
        return lambda column: frames[-1].cell_column(column).item()

    blocked = run("blocked", 0, 1e8)
    restored = run("restored", 1e6, 1e8, typed=True)
    resistant = run("excluded", 1e6, 0)
    assert blocked("fork_bypasses") == pytest.approx(4)
    assert blocked("fork_handoff_waiting") == pytest.approx(4)
    assert blocked("pulse_first_resumed") == blocked("fork_handoff_returned") == 0
    assert restored("pulse_first_resumed") == pytest.approx(4)
    assert restored("fork_handoff_returned") >= restored("pulse_first_resumed")
    assert resistant("dna_analog") == resistant("fork_bypasses") == 0
    assert blocked("replication_progress") < restored("replication_progress") < resistant("replication_progress")


@pytest.mark.gpu
def test_stochastic_pores_conserve_bound_pairs_replay_and_trigger_one_death(tmp_path):
    settings = _finite_fork_settings()
    network = settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
    source = _drug_model().settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
    mechanism = source["intrinsic_apoptosis"]
    mechanism.update(pore_counting="stochastic", conductance_um3_per_pore_min=10,
                     assembly_per_mM_min=1e6, activation9_per_mM_min=1e6,
                     activation3_per_mM_min=1e6, cleavage_per_mM_min=1e6)
    names = ("pore", "mitochondrial_c", "cytosolic_c", "apaf", "loaded_apaf", "pro9", "active9", "pro3", "active3")
    network["species"].extend(named(source["species"], mechanism[key]) for key in names)
    network["species"].append(dict(name="unit", initial_fmol=100 / 602214076, inventory={"BAX": 2}))
    binding = dict(name="assemble", law="mass_action", rate=1e7,
                   reactants={"unit": 2}, products={"BAX_pore": 1})
    release = dict(name="release", law="first_order", driver="BAX_pore", rate=0.5,
                   reactants={"BAX_pore": 1}, products={"unit": 2})
    network.update(intrinsic_apoptosis=mechanism, reactions=[binding, release], record_fluxes=True)
    path = tmp_path / "assembly.yaml"
    checkpoint = tmp_path / "assembly.pc"
    write_model(settings, path)
    frames = _run(path, tmp_path / "observe", "--checkpoint", checkpoint, "--checkpoint-interval", "5")
    replay = _run(path, tmp_path / "resume", "--resume", checkpoint)
    for frame in frames:
        complexes = frame.cell_column("chemical_pool_BAX_pore").item() * 602214076
        units = frame.cell_column("chemical_pool_unit").item() * 602214076
        assert complexes == pytest.approx(round(complexes), abs=2e-5)
        assert 2 * complexes + units == pytest.approx(100, abs=2e-4)
    for frame, again in zip(frames[-len(replay):], replay, strict=True):
        assert frame.simulation_time == again.simulation_time
        for name in ("chemical_pool_BAX_pore", "chemical_pool_unit", "chemical_pool_active3"):
            np.testing.assert_array_equal(frame.cell_column(name), again.cell_column(name))
    assert frames[-1].cell_column("chemical_pool_active3").item() > 0

    mechanism.update(mode="last_site_cleavage", target_sites=4)
    for label, rate in (("intact", 1e7), ("blocked", 0)):
        binding["rate"] = rate
        copy = dict(network)
        settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"] = IntracellularChemistry._read(copy)._settings()
        write_model(settings, path)
        run = tmp_path / label
        _run(path, run)
        with (run / "cell_fate.csv").open() as events:
            names = [r["event"] for r in csv.DictReader(events)]
        assert names.count("apoptosis_commitment") == names.count("death_onset") == int(rate > 0)
