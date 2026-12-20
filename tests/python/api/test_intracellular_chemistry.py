from pathlib import Path

from physicell import (
    IntracellularChemistry,
    IntracellularReaction,
    IntracellularSpecies,
    Model,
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
