import pytest
import yaml
from physicell import Model
from resident_cases import ROOT, launch, write_model

CLI = ROOT / "project_gpu"


@pytest.mark.skipif(not CLI.is_file(), reason="build project_gpu to validate YAML")
@pytest.mark.parametrize("change", [
    {"on_rate_per_min": -1}, {"daughter_fraction": 1.1}, {"initial_molecules": 0.5},
    {"decay": "bind"}, {"initial": "stationary", "off_rate_per_min": 0, "on_rate_per_min": 0},
])
def test_invalid_gene_inputs_use_both_paths(tmp_path, change):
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
    Model.from_yaml(path)
    valid = launch(CLI, "--validate", path, timeout=30)
    assert valid.returncode == 0, valid.stderr

    gene.update(change)
    write_model(settings, path)
    with pytest.raises(ValueError):
        Model.from_yaml(path)
    assert launch(CLI, "--validate", path, timeout=30).returncode != 0
