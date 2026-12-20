"""Python model API checks for support exchange."""

import pytest
from physicell import Metabolism, MichaelisMenten


def _metabolism(support_footprint: bool):
    return Metabolism(
        uptake=[MichaelisMenten(substrate="glucose", max_rate=4.272, half_saturation=0.092)],
        support_footprint=support_footprint)


def test_typed_support_footprint_setting():
    disabled = _metabolism(False)
    enabled = _metabolism(True)
    assert disabled.support_footprint is False
    assert enabled._settings()["support_footprint"] is True
    with pytest.raises(TypeError):
        Metabolism(support_footprint=1)
    with pytest.raises(ValueError, match="mutually exclusive"):
        Metabolism(
            uptake=[MichaelisMenten(substrate="glucose", max_rate=4.272, half_saturation=0.092)],
            support_footprint=True, share_voxel_response=True)
