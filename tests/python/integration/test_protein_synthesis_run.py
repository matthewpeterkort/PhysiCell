import pytest
from physicell import (
    IntracellularChemistry,
    IntracellularSpecies,
    MembraneExchange,
    Metabolism,
    Model,
    ProteinProduction,
    ProteinSynthesis,
    Snapshot,
    Volume,
)
from resident_cases import ROOT, launch


def protein_model(influx):
    model = Model.from_yaml(ROOT / "tests/fixtures/growing/model.yaml")
    model.settings["overall"].update(dt_diffusion=1, dt_mechanics=1, dt_phenotype=1, max_time=0.5)
    model.settings["domain"].update(x_min=-20, x_max=20, y_min=-20, y_max=20, z_min=-20, z_max=20,
                                    dx=40, dy=40, dz=40)
    model.settings["initial_conditions"]["cell_positions"]["cells"] = [
        {"position_um": [x, 0, 0]} for x in (-8, 8)
    ]
    model.settings["microenvironment_setup"]["substrates"][0].update(units="mM", initial_condition=0.01)
    exchange = MembraneExchange(substrate="nutrient", kin=influx, kout=0, transport_only=True)
    chemistry = IntracellularChemistry(species=[
        IntracellularSpecies(name="aa", substrate="nutrient"),
        IntracellularSpecies(name="ATP", initial_fmol=6, inventory={"adenosine": 1}),
        IntracellularSpecies(name="ADP", inventory={"adenosine": 1}), IntracellularSpecies(name="P"),
    ])
    synthesis = ProteinSynthesis(
        reference_volume_um3=1000, size_basis="total", capacity_fmol_residues_per_min=4,
        amino_acid_pool="aa", energy_pool="ATP", spent_energy_pool="ADP",
        proteins=[ProteinProduction(name="P", synthesis_fmol_per_min=2, residues_per_protein=2,
                                    energy_per_protein=4)],
    )
    model.get_cell_type("spheroid").configure(
        volume=Volume(total=1000, nuclear=200, fluid_fraction=0.5), secretion=[],
        metabolism=Metabolism(membrane=[exchange]), intracellular_chemistry=chemistry, protein_synthesis=synthesis,
    )
    return model


@pytest.mark.gpu
@pytest.mark.parametrize("influx", [20, 0])
def test_two_cells_cannot_translate_more_than_the_field_supplies(tmp_path, influx):
    path = tmp_path / "protein.yaml"
    path.write_text(protein_model(influx).to_yaml())
    output = tmp_path / "output"
    result = launch(ROOT / "project_gpu", path, "--capacity", "8", "--run-dir", output,
                    "--snapshots", "on", "--snapshot-format", "compact")
    assert result.returncode == 0, result.stderr
    frame = Snapshot(output / "final.json")
    ledger = frame.well_material_fmol()
    free = ledger["intracellular"]["membrane_nutrient"]
    incorporated = 2 * frame.cell_column("chemical_pool_P").sum()
    # One 40 µm cube at 0.01 mM holds 0.64 fmol before uptake.
    assert ledger["field"]["nutrient"] + free + incorporated == pytest.approx(0.64, abs=2e-6)
    if influx:
        assert 0 < incorporated <= 0.64
    else:
        assert incorporated == 0
