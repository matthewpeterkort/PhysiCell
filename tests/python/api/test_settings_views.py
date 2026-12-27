"""Check the editable settings graph across nested schema projections."""

from collections.abc import Mapping, MutableSequence, Sequence
from pathlib import Path
from types import MappingProxyType

import physicell_api as api
import pytest
from physicell import Model, messages

EXAMPLES = Path(__file__).resolve().parents[3] / "examples"


@pytest.mark.parametrize(("field", "initial", "updated"), [
    ("signal", {"contact": "tumor"}, {"contact": "immune"}),
    ("behavior", {"attack": "tumor"}, {"attack": "immune"}),
    ("behavior", {"cycle_exit": 0}, {"cycle_exit": 1}),
])
def test_targeted_selector_is_live(field, initial, updated):
    model = Model()
    model.settings["rules"] = [{
        "cell": "tumor", "signal": "pressure", "behavior": "migration_speed",
        "response": "increases", "limit": 1, "half_max": 1, "hill": 1,
        field: initial,
    }]
    selector = model.settings["rules"][0][field]
    key, = initial
    selector[key] = updated[key]
    assert model.settings["rules"][0][field] == updated
    restored = Model.from_object(api.Model.InitFromPackedBuf(model.to_bytes()))
    assert restored.settings["rules"][0][field] == updated
    with pytest.raises(TypeError):
        del selector[key]
    with pytest.raises(ValueError):
        selector[key] = None
    assert selector == updated


def assert_settings_views(value, path):
    if isinstance(value, Mapping):
        assert isinstance(value, (messages._MappingView, MappingProxyType)), path
        for key, child in value.items():
            assert_settings_views(child, f"{path}.{key}")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if isinstance(value, MutableSequence):
            assert isinstance(value, messages.Vector), path
        for index, child in enumerate(value):
            assert_settings_views(child, f"{path}[{index}]")


@pytest.mark.parametrize("source", sorted(EXAMPLES.rglob("model.yaml")), ids=lambda path: str(path.relative_to(EXAMPLES)))
def test_settings_collections_are_views_or_immutable(source):
    model = Model.from_yaml(source)
    # Structured metadata is independent of the simulator examples.
    model.settings["custom_metadata"] = {"labels": [{"cell": "tumor"}]}
    assert_settings_views(model.settings, "model.settings")


def test_settings_sequence_reordering_round_trips():
    model = Model.from_yaml(EXAMPLES / "tumor_immune_extended" / "model.yaml")
    insertions = model.settings["insertions"]
    times = [insertion["time"] for insertion in insertions]
    assert times == ["1440", "2880"]

    insertions.reverse()
    assert [insertion["time"] for insertion in model.settings["insertions"]] == times[::-1]

    restored = Model.from_object(api.Model.InitFromPackedBuf(model.to_bytes()))
    assert [insertion["time"] for insertion in restored.settings["insertions"]] == [2880, 1440]
