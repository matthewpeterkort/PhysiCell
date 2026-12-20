"""Exercise the complete chemistry path through the native CLI."""

import csv

import numpy as np
import pytest
from physicell import IntracellularChemistry, IntracellularReaction, IntracellularSpecies, Model, Snapshot
from resident_cases import ROOT, launch, read_model, write_model

EXAMPLE = ROOT / "examples/flat_well/mechanistic.yaml"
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
    area = 2494 ** (2 / 3)
    capacity = 2.494
    voxel_capacity = 64
    influx, efflux = 20 * area / 1000, 10 * area / 1000
    substep = DT / 2
    in_s = True
    for frame in frames:
        t = frame.simulation_time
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
        if round(t / DT) % 2 == 1 and progress == 0.5 and not checkpoint:
            in_s = False
        yield [vessel, parent, active, cleared, precursor, natural, progress, lesions, stress, checkpoint]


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
        np.testing.assert_allclose([bath, *amounts], expected, rtol=2e-4, atol=5e-6)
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
