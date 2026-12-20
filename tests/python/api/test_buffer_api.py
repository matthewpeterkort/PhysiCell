"""Python model API checks for buffer."""

import pytest
from physicell import BufferComponent, BufferModel, Model
from resident_cases import ROOT

EXAMPLE = ROOT / "examples/metabolism/model.yaml"


def test_typed_buffer_model_round_trip_and_validation(tmp_path):
    hepes = BufferComponent(name="HEPES", pka=7.3, total_mM=10.0)
    co2 = BufferComponent(name="CO2", kind="open_co2", pka=6.15, co2_mM=1.2)
    buffer = BufferModel(acid_field="acid", initial_ph=7.4, water_p_kw=13.62,
                         components=[hepes, co2], share_voxel_response=True)
    base = Model.from_yaml(EXAMPLE)
    model = Model(settings=base.settings, buffer_model=buffer)
    assert model.settings["buffer_model"]["components"][0]["name"] == "HEPES"
    path = tmp_path / "buffer.yaml"
    path.write_text(model.to_yaml())
    loaded = Model.from_yaml(path)
    assert BufferModel._read(loaded.settings["buffer_model"]) == buffer
    with pytest.raises(TypeError, match="BufferModel"):
        Model(settings=base.settings, buffer_model={})
    with pytest.raises(TypeError, match="share_voxel_response"):
        BufferModel(acid_field="acid", initial_ph=7.4, water_p_kw=13.62,
                    components=[hepes], share_voxel_response="true")
    with pytest.raises(ValueError, match="Closed buffer"):
        BufferComponent(name="clash", pka=7, total_mM=1, co2_mM=1)
    with pytest.raises(ValueError, match="pka"):
        BufferComponent(name="clash", pka=15, total_mM=1)
    with pytest.raises(ValueError, match="unique"):
        BufferModel(acid_field="acid", initial_ph=7.4, water_p_kw=13.62,
                    components=[hepes, hepes])
