"""Convert concrete YAML settings to and from FlatBuffers native objects."""

from collections.abc import Mapping
from functools import cache

import physicell_api as api
from physicell_api._contract import FIELDS

from ._settings import _read_bool


@cache
def _members(table):
    # flatc initializes native attributes in field order, including absent
    # optionals. Use those names verbatim (ID, use_2D and mM have distinct casing).
    obj = getattr(api, table + "T")()
    return {key: (attr, kind) for (key, kind), attr in zip(FIELDS[table].items(), vars(obj), strict=True)}


def _mapping(kind):
    return kind.startswith("[") and list(FIELDS.get(kind[1:-1], {})) == ["key", "value"]


def to_object(value, kind="Model"):
    """Build a fresh object graph after parameter resolution and validation."""
    if value is None:
        return None
    if kind == "YamlValue":
        if isinstance(value, Mapping):
            return api.YamlValueT(mapping=to_object(value, "[YamlEntry]"))
        if isinstance(value, (tuple, list)):
            return api.YamlValueT(sequence=to_object(value, "[YamlValue]"))
        return api.YamlValueT(scalar=str(value))
    if kind == "NumberMap":
        return api.NumberMapT(entries=to_object(value, "[NumberEntry]"))
    if _mapping(kind):
        return [to_object({"key": key, "value": item}, kind[1:-1]) for key, item in value.items()]
    if kind.startswith("["):
        return [to_object(item, kind[1:-1]) for item in value]
    if kind == "bool":
        return _read_bool(kind, value)
    if kind == "double":
        return float(value)
    if kind in ("long", "uint", "ulong"):
        return int(value)
    if kind == "string":
        return str(value)
    if kind == "Protocol" and isinstance(value, str):
        return api.ProtocolT(reference=value)
    if kind == "Positions" and isinstance(value, str):
        return api.PositionsT(filename=value)
    members = _members(kind)
    obj = getattr(api, kind + "T")()
    for key, item in value.items():
        if key in members:
            attr, child = members[key]
            setattr(obj, attr, to_object(item, child))
    return obj


def _text(value):
    return value.decode() if isinstance(value, bytes) else value


def from_object(obj, kind="Model", *, source=None):
    """Project an object into YAML. An optional source retains order and scalar spellings."""
    if obj is None:
        return source
    if kind == "YamlValue":
        if obj.mapping is not None:
            return from_object(obj.mapping, "[YamlEntry]", source=source)
        if obj.sequence is not None:
            return from_object(obj.sequence, "[YamlValue]", source=source)
        return source if source is not None else _text(obj.scalar)
    if kind == "NumberMap":
        return from_object(obj.entries, "[NumberEntry]", source=source)
    if _mapping(kind):
        child = FIELDS[kind[1:-1]]["value"]
        return {_text(entry.key): from_object(entry.value, child, source=(source or {}).get(_text(entry.key)))
                for entry in obj}
    if kind.startswith("["):
        return [from_object(item, kind[1:-1], source=None if source is None else source[i])
                for i, item in enumerate(obj)]
    if kind not in FIELDS:
        if source is not None and type(obj) is not type(source):
            return source
        return _text(obj.item() if hasattr(obj, "item") else obj)
    if kind == "Protocol" and obj.reference is not None:
        return _text(obj.reference)
    if kind == "Positions" and obj.filename is not None:
        return _text(obj.filename)
    members = _members(kind)
    result = {}
    for key in members if source is None else source:
        if key not in members:
            result[key] = source[key]
            continue
        attr, child = members[key]
        value = getattr(obj, attr)
        if value is not None or source is not None:
            result[key] = from_object(value, child, source=None if source is None else source[key])
    return result
