"""Check that typed tissue inputs survive YAML round-tripping."""


import yaml
from physicell import (
    Model,
)

from examples.tumor_biology.model import tissue


def test_typed_tissue_round_trip(tmp_path):
    model = tissue()
    path = tmp_path / "tissue.yaml"
    path.write_text(model.to_yaml())
    restored = Model.from_yaml(path)
    assert restored.cell_types[0].phenotype == model.cell_types[0].phenotype
    assert yaml.safe_load(restored.to_yaml()) == yaml.safe_load(model.to_yaml())
