"""Resolve standalone, ordered model profiles using the study resolver."""

from collections.abc import Mapping

from ..config_schema import validate_config
from ..study_profiles import Profile, compose, read_input
from .sources import resolve_input


def resolve_model(profiles, root):
    def load(item):
        if isinstance(item, Profile):
            return item
        if isinstance(item, Mapping):
            return Profile.read(item)
        path = root / item
        return Profile.from_yaml(path)

    if not profiles:
        raise ValueError("Supply at least one model profile")
    variants = compose(map(load, profiles))
    settings, report = next(variants)
    if next(variants, None) is not None:
        raise ValueError("Model.from_profiles expects one parameter combination")
    return settings, report


def assemble(path):
    """Return a validated standalone model and its settings, evidence and changes."""
    from ..model import Model

    path, record = resolve_input(path)
    nodes = {}
    spec = read_input(record, nodes=nodes)
    spec.pop("records", None)
    spec.pop("plates", None)
    validate_config(spec, "experiment", "composition", source=str(record))
    if set(spec) != {"profiles"} or not isinstance(spec["profiles"], list):
        raise ValueError("Expected an ordered profiles list")
    inputs = [Profile.read(item, source=str(path), nodes=nodes) if isinstance(item, Mapping) else item
              for item in spec["profiles"]]
    settings, report = resolve_model(inputs, path.parent)
    model = Model(settings=settings, input_root=path.parent)
    model.validate()
    return model, report
