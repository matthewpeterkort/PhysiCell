import pytest
import yaml
from physicell import Model, Snapshot
from resident_cases import ROOT, launch, write_model

CLI = ROOT / "project_gpu"


def branching_model():
    model = Model.from_yaml(ROOT / "tests/fixtures/growing/model.yaml")
    model.settings["overall"].update(dt_diffusion=0.25, dt_mechanics=0.25, dt_phenotype=0.25, max_time=0.125)
    model.settings["initial"]["cells"] = [{"position_um": [0, 0, 0]}]
    # Both reactions request 1 fmol. Only the combined reaction also needs B.
    weights = {"a": 1}
    network = dict(
        species={'a': {'initial_fmol': 1, 'inventory': weights}, 'b': {'initial_fmol': 0.1, 'inventory': {'b': 1}}, 'p': {'initial_fmol': 0, 'inventory': weights}, 'q': {'initial_fmol': 0, 'inventory': {'a': 1, 'b': 1}}},
        reactions={'a_only': {'law': 'constant', 'reactants': {'a': 1}, 'products': {'p': 1}, 'rate': 4}, 'a_and_b': {'law': 'constant', 'reactants': {'a': 1, 'b': 1}, 'products': {'q': 1}, 'rate': 4}},
        record_fluxes=True,
    )
    next(iter(model.settings["cells"].values()))["intracellular_chemistry"] = network
    model.settings["native_names"] = dict(
        species={"a": "A", "b": "B", "p": "P", "q": "Q"},
        reactions={"a_only": "A_only", "a_and_b": "A_and_B"}, inventory={"a": "A", "b": "B"},
    )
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


@pytest.mark.native
def test_native_validation_rejects_an_undeclared_inventory_sink(tmp_path, validate_input):
    model = yaml.safe_load(branching_model().to_yaml())
    reaction = tuple(next(iter(model["cells"].values()))["intracellular_chemistry"]["reactions"].values())[0]
    reaction["products"]["p"] = 0.5
    path = tmp_path / "unbalanced.yaml"
    write_model(model, path)
    validate_input(path, "Reaction A_only does not conserve A")
    reaction["external"] = True
    write_model(model, path)
    validate_input(path)
