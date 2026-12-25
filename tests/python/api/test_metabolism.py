"""Exercise schema edits and native preparation with the same uptake rate."""

import physicell_api as api
import pytest
from physicell import Model
from resident_cases import ROOT

EXAMPLE = ROOT / "examples/metabolism/model.yaml"


def test_replace_and_clear_uptake(tmp_path):
    model = Model.from_yaml(EXAMPLE)
    phenotype = model.to_object().cellDefinitions[0].phenotype
    cycle = phenotype.cycle
    glucose, oxygen = phenotype.metabolism.uptake
    assert glucose.maxRate == 4.272
    phenotype.metabolism.uptake[0] = api.MichaelisMentenT(substrate="glucose", maxRate=6, halfSaturation=0.092)
    assert phenotype.metabolism.uptake[1] is oxygen
    path = tmp_path / "edited.yaml"
    path.write_text(model.to_yaml())
    assert Model.from_yaml(path).to_bytes() == model.to_bytes()
    phenotype.metabolism = api.MetabolismT(uptake=[])
    assert phenotype.cycle is cycle
    assert api.ModelT.InitFromPackedBuf(model.to_bytes()).cellDefinitions[0].phenotype.metabolism.uptake == []


@pytest.mark.parametrize("value", ["false", "true", False, True])
def test_boolean_settings(value):
    model = Model.from_yaml(EXAMPLE)
    metabolism = model.settings["cell_definitions"][0]["phenotype"]["metabolism"]
    metabolism["share_voxel_response"] = value
    assert model.to_object().cellDefinitions[0].phenotype.metabolism.shareVoxelResponse is (value in (True, "true"))


@pytest.mark.parametrize("value", ["1", "yes", 1, 0, {}])
def test_invalid_boolean(value):
    with pytest.raises(ValueError, match="share_voxel_response"):
        Model(settings={"cell_definitions": [{"phenotype": {"metabolism": {"share_voxel_response": value}}}]})
