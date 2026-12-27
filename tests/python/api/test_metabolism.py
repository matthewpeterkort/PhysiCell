"""Exercise schema edits and native preparation with the same uptake rate."""

import physicell as pc
import pytest
from resident_cases import ROOT

EXAMPLE = ROOT / "examples/metabolism/model.yaml"


def test_replace_and_clear_uptake(tmp_path):
    model = pc.Model.from_yaml(EXAMPLE)
    phenotype = model.to_object().cells[0].traits
    cycle = phenotype.cycle
    glucose, oxygen = phenotype.metabolism.uptake
    assert glucose.maxRate == 4.272
    phenotype.metabolism.uptake[0] = pc.MichaelisMenten(substrate="glucose", max_rate=6, half_saturation=0.092)
    assert phenotype.metabolism.uptake[1] is oxygen
    path = tmp_path / "edited.yaml"
    path.write_text(model.to_yaml())
    assert pc.Model.from_yaml(path).to_bytes() == model.to_bytes()
    phenotype.metabolism = pc.Metabolism(uptake=[])
    assert phenotype.cycle is cycle
    assert pc.Model.from_bytes(model.to_bytes()).to_object().cells[0].traits.metabolism.uptake == []


@pytest.mark.parametrize("value", ["false", "true", False, True])
def test_boolean_settings(value):
    model = pc.Model.from_yaml(EXAMPLE)
    metabolism = next(iter(model.settings["cells"].values()))["metabolism"]
    metabolism["share_voxel_response"] = value
    assert model.to_object().cells[0].traits.metabolism.shareVoxelResponse is (value in (True, "true"))


@pytest.mark.parametrize("value", ["1", "yes", 1, 0, {}])
def test_invalid_boolean(value):
    with pytest.raises(ValueError, match="share_voxel_response"):
        pc.Metabolism(share_voxel_response=value)
