import pytest
import yaml
from resident_cases import ROOT, write_model


@pytest.mark.native
@pytest.mark.parametrize(("change", "error"), [
    ({"on_rate_per_min": -1}, "on_rate_per_min"),
    ({"daughter_fraction": 1.1}, "gene_expression promoter"),
    ({"initial_molecules": 0.5}, "initial_molecules"),
    ({"decay": "bind"}, "transcript reaction"),
    ({"initial": "stationary", "off_rate_per_min": 0, "on_rate_per_min": 0}, "gene_expression promoter"),
])
def test_invalid_gene_inputs_use_both_paths(tmp_path, change, error, validate_input):
    settings = yaml.safe_load((ROOT / "tests/fixtures/growing/model.yaml").read_text())
    gene = dict(transcript="RNA", synthesis="make", decay="lose", initial_molecules=1,
                on_rate_per_min=1, off_rate_per_min=1, initial="on", daughter="inherit", daughter_fraction=0.5)
    settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"] = dict(
        species=[dict(name="RNA")],
        reactions=[
            dict(name="make", rate=1e-8, products={"RNA": 1}, external=True),
            dict(name="lose", law="first_order", driver="RNA", rate=1, reactants={"RNA": 1}, external=True),
        ],
        gene_expression=[gene],
    )
    path = tmp_path / "gene.yaml"
    write_model(settings, path)
    validate_input(path)
    gene.update(change)
    write_model(settings, path)
    validate_input(path, error)
