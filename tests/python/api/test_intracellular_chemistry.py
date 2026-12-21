from pathlib import Path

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
)

ROOT = Path(__file__).resolve().parents[3]


def test_typed_chemistry_round_trips_without_initializing_a_membrane_alias(tmp_path):
    model = Model.from_yaml(ROOT / "examples/flat_well/mechanistic.yaml", input_root=ROOT)
    cell = model.get_cell_type("cancer")
    initial = cell.phenotype.intracellular_chemistry
    assert initial.replication.phase == cell.phenotype.cycle.initial_phase
    assert initial.record_fluxes
    network = IntracellularChemistry(
        species=(
            IntracellularSpecies(name="parent", substrate="compound"),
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
    phenotype = restored.get_cell_type("cancer").phenotype
    assert phenotype.intracellular_chemistry._settings() == network._settings()
    assert phenotype.cycle.initial_phase == 1
    alias = restored.settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]["species"][0]
    assert "initial_fmol" not in alias
    assert phenotype.metabolism.membrane[0].transport_only


def test_checkpoint_inputs_round_trip_with_typed_regulators_and_phase_zero(tmp_path):
    model = Model.from_yaml(ROOT / "examples/flat_well/checkpoint.yaml", input_root=ROOT)
    cell = model.get_cell_type("cancer")
    network = cell.phenotype.intracellular_chemistry
    assert network.molecular_checkpoint == MolecularCheckpoint(
        phase=0, next_phase=1, activity="active_CDK2", mode="molecular",
        pause_mM=2e-6, resume_mM=5e-6, commit_mM=12e-6,
    )
    assert network.dna_damage.induction_regulators[0].name == "damaging_agent"
    reactions = {r.name: r for r in network.reactions}
    assert reactions["cyclin_E_synthesis"].phase == 0
    assert reactions["bind_p21"].law == "mass_action"
    assert reactions["p53_turnover"].regulators == (
        ReactionRegulator(source="dna_damage", effect="inhibit", half=2, units="lesions", hill=2),
    )
    cell.configure(intracellular_chemistry=network)
    path = tmp_path / "checkpoint.yaml"
    path.write_text(model.to_yaml())
    restored = Model.from_yaml(path).get_cell_type("cancer").phenotype.intracellular_chemistry
    assert restored == network
    settings = cell.phenotype.intracellular_chemistry._settings()
    turnover = next(row for row in settings["reactions"] if row["name"] == "p53_turnover")
    assert "name" not in turnover["regulators"][0]


def test_checkpoint_rejects_invalid_units_phases_binding_and_undeclared_species():
    with pytest.raises(ValueError, match="units"):
        ReactionRegulator(source="dna_damage", effect="activate", half=2, units="mM", hill=1)
    with pytest.raises(ValueError, match="daughter fraction"):
        DNADamage(daughter_fraction=1.1)
    with pytest.raises(ValueError, match="requires replication"):
        IntracellularChemistry(
            species=[IntracellularSpecies(name="n")], dna_damage=DNADamage(shortage_lesions_per_fmol=2)
        )
    with pytest.raises(ValueError, match="two unit"):
        IntracellularReaction(name="bind", law="mass_action", reactants={"A": 2}, products={"AA": 1}, rate=1)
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


def test_study_can_change_rates_without_mutating_the_reference_network():
    model = Model.from_yaml(ROOT / "examples/flat_well/checkpoint.yaml", input_root=ROOT)
    base = model.get_cell_type("cancer").phenotype.intracellular_chemistry
    altered = base.with_reaction_rates({"p21_synthesis": 0, "bind_p27": 100})
    rates = {r.name: r.rate for r in altered.reactions}
    assert rates["p21_synthesis"] == 0 and rates["bind_p27"] == 100
    assert next(r.rate for r in base.reactions if r.name == "p21_synthesis") > 0
    assert [r.name for r in base.reactions] == [r.name for r in altered.reactions]
    with pytest.raises(ValueError, match="Unknown reactions"):
        base.with_reaction_rates({"unrecognized": 1})
    with pytest.raises(ValueError, match="nonnegative"):
        base.with_reaction_rates({"bind_p27": -1})
