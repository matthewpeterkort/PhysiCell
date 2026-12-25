from dataclasses import replace
from pathlib import Path

import pytest
from physicell import (
    DNADamage,
    ForkCleavage,
    IntracellularChemistry,
    IntracellularReaction,
    IntracellularSpecies,
    MembraneExchange,
    Metabolism,
    Model,
    MolecularCheckpoint,
    ReactionRegulator,
    Replication,
    ReplicationForks,
)

GROWING = Path(__file__).resolve().parents[2] / "fixtures/growing/model.yaml"


def test_typed_chemistry_round_trips_without_initializing_a_membrane_alias(tmp_path):
    model = Model.from_yaml(GROWING)
    cell = model.get_cell_type("spheroid")
    exchange = MembraneExchange(substrate="nutrient", kin=1, kout=0, transport_only=True)
    cell.configure(metabolism=Metabolism(membrane=(exchange,)))
    network = IntracellularChemistry(
        species=(
            IntracellularSpecies(name="parent", substrate="nutrient"),
            IntracellularSpecies(name="product", initial_fmol=1.25),
        ),
        reactions=(IntracellularReaction(
            name="conversion", law="first_order", driver="parent", rate=0.25,
            reactants={"parent": 1}, products={"product": 1},
        ),),
        replication=Replication(phase=1, exit_phase=2, nucleotide="product", target_fmol=2, rate_fmol_per_min=3),
        record_fluxes=True,
    )
    cell.configure(intracellular_chemistry=network)
    output = tmp_path / "model.yaml"
    output.write_text(model.to_yaml())
    restored = Model.from_yaml(output)
    phenotype = restored.get_cell_type("spheroid").phenotype
    assert phenotype.intracellular_chemistry._settings() == network._settings()
    assert restored.inspect_chemistry(capacity=4, precision="fp32")["shared_pool_columns"] == 1
    alias = restored.settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]["species"][0]
    assert "initial_fmol" not in alias
    assert phenotype.metabolism.membrane[0].transport_only


def test_checkpoint_inputs_round_trip_with_typed_regulators_and_phase_zero(tmp_path):
    model = Model.from_yaml(GROWING)
    cell = model.get_cell_type("spheroid")
    checkpoint = MolecularCheckpoint(
        phase=0, next_phase=1, activity="active", mode="molecular",
        pause_mM=2e-6, resume_mM=5e-6, commit_mM=12e-6,
    )
    signal = ReactionRegulator(source="species", effect="activate", name="cue", half=1, units="mM", hill=2)
    reaction = IntracellularReaction(name="make", phase=0, rate=1, products={"active": 1},
                                     external=True, regulators=(signal,))
    network = IntracellularChemistry(
        species=(IntracellularSpecies(name="active"), IntracellularSpecies(name="cue")),
        reactions=(reaction,), molecular_checkpoint=checkpoint,
    )
    cell.configure(intracellular_chemistry=network)
    path = tmp_path / "checkpoint.yaml"
    path.write_text(model.to_yaml())
    restored = Model.from_yaml(path).get_cell_type("spheroid").phenotype.intracellular_chemistry
    assert restored._settings() == network._settings()
    assert restored.reactions[0].phase == restored.molecular_checkpoint.phase == 0
    with pytest.raises(ValueError, match="Unknown regulatory species"):
        replace(network, species=network.species[:1])


def test_checkpoint_rejects_invalid_units_phases_binding_and_undeclared_species():
    with pytest.raises(ValueError, match="units"):
        ReactionRegulator(source="dna_damage", effect="activate", half=2, units="mM", hill=1)
    with pytest.raises(ValueError, match="daughter fraction"):
        DNADamage(daughter_fraction=1.1)
    with pytest.raises(ValueError, match="requires replication"):
        IntracellularChemistry(
            species=[IntracellularSpecies(name="n")], dna_damage=DNADamage(shortage_lesions_per_fmol=2)
        )
    dimer = IntracellularReaction(name="bind", law="mass_action", reactants={"A": 2}, products={"AA": 1}, rate=1)
    assert dimer.reactants == {"A": 2}
    with pytest.raises(ValueError, match="two unit"):
        IntracellularReaction(name="bind", law="mass_action", reactants={"A": 3}, products={"AAA": 1}, rate=1)
    with pytest.raises(ValueError, match="pause_mM"):
        MolecularCheckpoint(phase=0, next_phase=1, activity="active", mode="molecular",
                            pause_mM=1, resume_mM=1, commit_mM=2)
    with pytest.raises(ValueError, match="phase index"):
        IntracellularReaction(name="make", rate=1, phase=0.5, products={"A": 1}, external=True)
    with pytest.raises(ValueError, match="internal species"):
        IntracellularChemistry(
            species=[IntracellularSpecies(name="inactive")],
            molecular_checkpoint=MolecularCheckpoint(
                phase=0, next_phase=1, activity="active", mode="gated_clock", pause_mM=0, resume_mM=1, commit_mM=2
            ),
        )


def clock_model(steps):
    model = Model.from_yaml(GROWING)
    model.settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"] = {
        "species": [{"name": "A"}], "substeps": steps,
    }
    return model


@pytest.mark.parametrize("steps", [True, 1.9, 0, -1, 1025, float("inf"), float("nan"), "1.9"])
def test_clock_rejects_invalid_substeps_before_conversion(steps):
    with pytest.raises(ValueError, match="substeps"):
        IntracellularChemistry(species=(), substeps=steps)
    if type(steps) is not int:
        with pytest.raises(ValueError, match="substeps"):
            clock_model(steps)
        return
    model = clock_model(steps)
    with pytest.raises(ValueError, match="substeps"):
        model.get_cell_type("spheroid").phenotype
    with pytest.raises(ValueError, match="substeps"):
        model.to_yaml()


@pytest.mark.parametrize("steps", [1, 4, 1024])
def test_clock_keeps_integer_substeps(steps):
    model = clock_model(str(steps))
    assert model.get_cell_type("spheroid").phenotype.intracellular_chemistry.substeps == steps


def test_fork_routes_reject_conflicting_or_missing_controls():
    forks = ReplicationForks(
        entry_phase=0, licensed_origins=4, template_bp=1000, nucleotides_per_bp=2,
        speed_bp_per_min=10, stall_per_min=0, restart_per_min=0,
        late_kinase="kinase", late_firing_per_mM_min=1,
    )
    replication = Replication(phase=1, exit_phase=2, nucleotide="base", forks=forks)
    chemistry = IntracellularChemistry(
        species=(IntracellularSpecies(name="base"), IntracellularSpecies(name="kinase")),
        replication=replication,
    )
    with pytest.raises(ValueError, match="internal kinases"):
        replace(chemistry, species=chemistry.species[:1])
    with pytest.raises(ValueError, match="exclusive entry"):
        replace(chemistry, molecular_checkpoint=MolecularCheckpoint(
            phase=0, next_phase=1, activity="kinase", mode="molecular", pause_mM=0, resume_mM=1, commit_mM=2,
        ))
    cleavage = ForkCleavage(nuclease="enzyme", rate_per_mM_min=1, turnover_per_min=1)
    route = replace(forks, cleavage=cleavage, bp_per_collapse=1, gap_fill_bp_per_min=1, daughter_fraction=0.5)
    with pytest.raises(ValueError, match="remodeled forks"):
        replace(chemistry, replication=replace(replication, forks=route))
