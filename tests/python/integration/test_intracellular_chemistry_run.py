import pytest
import yaml
from physicell import IntracellularChemistry, IntracellularReaction, IntracellularSpecies, Model, Snapshot
from resident_cases import ROOT, launch, write_model

CLI = ROOT / "project_gpu"


def branching_model():
    model = Model.from_yaml(ROOT / "tests/fixtures/growing/model.yaml")
    model.settings["overall"].update(dt_diffusion=0.25, dt_mechanics=0.25, dt_phenotype=0.25, max_time=0.125)
    model.settings["initial_conditions"]["cell_positions"]["cells"] = [{"position_um": [0, 0, 0]}]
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
    model.get_cell_type("spheroid").configure(intracellular_chemistry=network)
    return model


@pytest.mark.gpu
def test_python_authored_branches_share_supply(tmp_path):
    path = tmp_path / "typed.yaml"
    path.write_text(branching_model().to_yaml())
    output = tmp_path / "output"
    result = launch(CLI, path, "--capacity", "8", "--run-dir", output,
                    "--snapshots", "on", "--snapshot-format", "compact")
    assert result.returncode == 0, result.stderr
    frame = Snapshot(output / "final.json")
    actual = [frame.cell_column(f"chemical_pool_{name}").item() for name in ("A", "B", "P", "Q")]
    assert actual == pytest.approx((0.4, 0, 0.5, 0.1), abs=2e-7)


@pytest.mark.skipif(not CLI.is_file(), reason="build project_gpu to validate YAML")
def test_native_validation_rejects_an_undeclared_inventory_sink(tmp_path):
    model = yaml.safe_load(branching_model().to_yaml())
    reaction = model["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]["reactions"][0]
    reaction["products"]["P"] = 0.5
    path = tmp_path / "unbalanced.yaml"
    write_model(model, path)
    result = launch(CLI, "--validate", path, timeout=30)
    assert result.returncode != 0
    assert "Reaction A_only does not conserve A" in result.stderr + result.stdout

    reaction["external"] = True
    write_model(model, path)
    result = launch(CLI, "--validate", path, timeout=30)
    assert result.returncode == 0, result.stderr
