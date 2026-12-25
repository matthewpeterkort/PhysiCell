"""Check that typed tissue inputs survive YAML round-tripping."""

from pathlib import Path

import yaml
from physicell import Model

ROOT = Path(__file__).resolve().parents[3]
MODEL = ROOT / "examples/tumor_biology/model.yaml"


def test_typed_tissue_round_trip(tmp_path):
    model = Model.from_yaml(MODEL, input_root=ROOT)
    path = tmp_path / "tissue.yaml"
    path.write_text(model.to_yaml())
    restored = Model.from_yaml(path)
    assert restored.cell_types[0].phenotype == model.cell_types[0].phenotype
    assert yaml.safe_load(restored.to_yaml()) == yaml.safe_load(model.to_yaml())
