"""Shared rules for typed model inputs whose field names match native YAML."""

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from math import isfinite
from numbers import Real
from typing import Any


def native_settings(value, *, keep_empty=()):
    """Omit absent fields and optional empty lists. Preserve zeros, false and explicit clears."""
    if is_dataclass(value):
        result = {}
        for field in fields(value):
            item = getattr(value, field.name)
            if item is None or (field.default == () and not item and field.name not in keep_empty):
                continue
            result[field.name] = native_settings(item, keep_empty=keep_empty)
        return result
    if isinstance(value, (list, tuple)):
        return [native_settings(item, keep_empty=keep_empty) for item in value]
    if isinstance(value, Mapping):
        return dict(value)
    return value


def _positive(name: str, value: float, *, zero_ok: bool = False) -> None:
    if (not isinstance(value, Real) or isinstance(value, bool) or not isfinite(value)
            or value < 0 or (not zero_ok and value == 0)):
        bound = "nonnegative" if zero_ok else "positive"
        raise ValueError(f"{name} must be finite and {bound}")


def _fraction(name: str, value: float) -> None:
    _positive(name, value, zero_ok=True)
    if value > 1:
        raise ValueError(f"{name} must be between zero and one")


def _read_bool(name: str, value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
    raise ValueError(f"{name} must be true or false")


def _number(value):
    return float(value) if isinstance(value, str) else value


def _integer(value):
    return int(value) if isinstance(value, str) else value


def _record(record_type, row, *, numbers=(), integers=(), booleans=()):
    """Convert named scalar fields at a settings boundary and build a typed record."""
    values = dict(row)
    for key in numbers:
        if key in values:
            values[key] = _number(values[key])
    for key in integers:
        if key in values:
            values[key] = _integer(values[key])
    for key in booleans:
        if key in values:
            values[key] = _read_bool(key, values[key])
    return record_type(**values)
