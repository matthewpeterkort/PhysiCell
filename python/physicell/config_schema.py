"""Validate public configuration shapes before resolving them into host models."""

import json
from collections.abc import Mapping
from functools import cache
from importlib.resources import files
from pathlib import PurePath

from jsonschema import Draft7Validator, validators

_SCHEMA_FILES = tuple(f"{name}-v1.schema.json" for name in (
    "chemistry", "experiment", "expression", "metabolism", "model", "plates", "profile", "well",
))
_ConfigValidator = validators.extend(
    Draft7Validator,
    type_checker=Draft7Validator.TYPE_CHECKER.redefine_many({
        "array": lambda _, value: isinstance(value, (list, tuple)),
        "object": lambda _, value: isinstance(value, Mapping),
        "string": lambda _, value: isinstance(value, (str, PurePath)),
    }),
)


def _local_refs(value, source):
    if isinstance(value, list):
        return [_local_refs(item, source) for item in value]
    if not isinstance(value, dict):
        return value
    result = {}
    for key, item in value.items():
        if key == "$ref":
            target, _, pointer = item.partition("#")
            target = target or source
            if target not in _SCHEMA_FILES:
                raise ValueError(f"Unknown configuration schema reference {target!r}")
            result[key] = f"#/definitions/{target}{pointer}"
        else:
            result[key] = _local_refs(item, source)
    return result


@cache
def _schemas():
    directory = files("physicell").joinpath("schemas")
    return {name: _local_refs(json.loads(directory.joinpath(name).read_text(encoding="utf-8")), name)
            for name in _SCHEMA_FILES}


@cache
def _schema_entry(schema, definition):
    target = f"#/definitions/{schema}-v1.schema.json"
    if definition is not None:
        target += f"/definitions/{definition}"
    return {"$ref": target, "definitions": _schemas()}


def _specific_error(error):
    """Prefer information about a field inside a union over an outer type mismatch."""
    if not error.context:
        return error
    options = [_specific_error(child) for child in error.context]
    return max(options, key=lambda item: (len(item.absolute_path), item.validator != "type"))


def validate_config(data, schema, definition=None, *, source="configuration"):
    """Report the first schema violation with its path through the input."""
    validator = _ConfigValidator(_schema_entry(schema, definition))
    error = next(validator.iter_errors(data), None)
    if error is None:
        return
    error = _specific_error(error)
    path = ""
    for part in error.absolute_path:
        path += f"[{part}]" if isinstance(part, int) else f".{part}"
    message = error.message
    if error.validator == "not" and isinstance(error.instance, Mapping) and {"parameter", "units"} <= error.instance.keys():
        message = f"Unresolved parameter reference {error.instance['parameter']!r} in native settings"
    raise ValueError(f"{source}{path}: {message}")
