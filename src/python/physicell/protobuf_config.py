"""Translate YAML mappings to typed configuration messages without ProtoJSON aliases."""

import math
from collections.abc import Mapping
from pathlib import PurePath

from physicell_api import model_pb2, options_pb2


def _open_value(value):
    if value is None:
        return {"null_value": True}
    if isinstance(value, Mapping):
        return {"object": {"fields": {key: _open_value(item) for key, item in value.items()}}}
    if isinstance(value, (list, tuple)):
        return {"list": {"values": [_open_value(item) for item in value]}}
    if isinstance(value, bool):
        return {"flag": value}
    if isinstance(value, int):
        return {"integer" if value < 2**63 else "unsigned_integer": value}
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("expected a finite number")
        return {"number": value}
    return {"text": str(value)}


def _scalar(field, value, path):
    if field.message_type:
        return _record(field.message_type, value, path)
    if field.enum_type:
        for item in field.enum_type.values[1:]:
            if item.name[len(field.name) + 1:].lower() == value:
                return item.number
    elif field.type == field.TYPE_STRING:
        if isinstance(value, (str, PurePath)):
            return str(value)
    elif field.type == field.TYPE_BOOL:
        if str(value).strip().lower() in ("true", "false"):
            return str(value).strip().lower() == "true"
    elif not isinstance(value, bool) and isinstance(value, (int, float, str)):
        if field.type == field.TYPE_DOUBLE:
            number = float(value)
            if math.isfinite(number):
                return number
        elif not isinstance(value, float) or value.is_integer():
            return int(value)
    raise ValueError(f"{path}: invalid value {value!r}")


def _is_map(field):
    return field.message_type and field.message_type.GetOptions().map_entry


def _field(field, value, path):
    if _is_map(field):
        if not isinstance(value, Mapping):
            raise ValueError(f"{path}: expected a mapping")
        return {key: _scalar(field.message_type.fields[1], item, f"{path}.{key}") for key, item in value.items()}
    if field.is_repeated:
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"{path}: expected a sequence")
        return [_scalar(field, item, f"{path}[{i}]") for i, item in enumerate(value)]
    return _scalar(field, value, path)


def _partial(field, value):
    """Keep a collection together while any of its scalar inputs are unresolved."""
    if value is None:
        return True
    if _is_map(field):
        return isinstance(value, Mapping) and any(_partial(field.message_type.fields[1], v) for v in value.values())
    if field.message_type:
        attrs = field.message_type.GetOptions().Extensions
        if attrs[options_pb2.sequence] or attrs[options_pb2.dictionary]:
            inner = field.message_type.fields_by_name["values"]
            if field.is_repeated:
                return isinstance(value, (list, tuple)) and any(_partial(inner, item) for item in value)
            return _partial(inner, value)
        return False

    def unresolved(item):
        return item is None or (isinstance(item, Mapping) and set(item) == {"parameter", "units"})

    if field.is_repeated:
        return isinstance(value, (list, tuple)) and any(map(unresolved, value))
    return unresolved(value)


def _record(descriptor, data, path):
    if descriptor is options_pb2.YamlValue.DESCRIPTOR:
        return _open_value(data)
    if descriptor is options_pb2.YamlObject.DESCRIPTOR:
        if not isinstance(data, Mapping):
            raise ValueError(f"{path}: expected a mapping")
        return {"fields": {key: _open_value(value) for key, value in data.items()}}
    attrs = descriptor.GetOptions().Extensions
    if attrs[options_pb2.sequence] or attrs[options_pb2.dictionary]:
        return {"values": _field(descriptor.fields_by_name["values"], data, path)}
    if not isinstance(data, Mapping):
        raise ValueError(f"{path}: expected a mapping")
    fields, empty, overrides = {}, [], {}
    for key, value in data.items():
        field = descriptor.fields_by_name.get(key)
        if field is None or key == "yaml_fields":
            raise ValueError(f"{path}: unknown setting {key!r}")
        if _partial(field, value):
            overrides[key] = _open_value(value)
            continue
        fields[key] = _field(field, value, f"{path}.{key}")
        if field.is_repeated and not value:
            empty.append(key)
    if empty or overrides:
        fields["yaml_fields"] = {"empty": sorted(empty), "overrides": overrides}
    return fields


def to_protobuf(data, message_type=model_pb2.Model):
    """Encode a model or a partial YAML record, retaining explicit clears."""
    return message_type(**_record(message_type.DESCRIPTOR, data, message_type.DESCRIPTOR.name))


def _unpack(field, value):
    if field.message_type:
        return from_protobuf(value)
    if field.enum_type:
        if not value or value not in field.enum_type.values_by_number:
            raise ValueError(f"{field.full_name}: invalid enum {value}")
        return field.enum_type.values_by_number[value].name[len(field.name) + 1:].lower()
    return value


def _decode(field, value):
    if _is_map(field):
        return {key: _unpack(field.message_type.fields[1], item) for key, item in value.items()}
    if field.is_repeated:
        return [_unpack(field, item) for item in value]
    return _unpack(field, value)


def from_protobuf(message):
    """Return YAML-compatible data using the original field and policy spellings."""
    if isinstance(message, options_pb2.YamlValue):
        kind = message.WhichOneof("kind")
        if kind in (None, "null_value"):
            return None
        return _unpack(message.DESCRIPTOR.fields_by_name[kind], getattr(message, kind))
    if isinstance(message, options_pb2.YamlObject):
        return {key: from_protobuf(value) for key, value in message.fields.items()}
    if isinstance(message, options_pb2.YamlList):
        return [from_protobuf(value) for value in message.values]
    attrs = message.DESCRIPTOR.GetOptions().Extensions
    if attrs[options_pb2.sequence] or attrs[options_pb2.dictionary]:
        return _decode(message.DESCRIPTOR.fields_by_name["values"], message.values)
    data = {field.name: _decode(field, value) for field, value in message.ListFields() if field.name != "yaml_fields"}
    for name in message.yaml_fields.empty:
        field = message.DESCRIPTOR.fields_by_name.get(name)
        if not field or not field.is_repeated:
            raise ValueError(f"Unknown collection {name}")
        data.setdefault(name, {} if _is_map(field) else [])
    for name, value in message.yaml_fields.overrides.items():
        if name == "yaml_fields" or name not in message.DESCRIPTOR.fields_by_name:
            raise ValueError(f"Unknown setting {name}")
        data.setdefault(name, from_protobuf(value))
    return data
