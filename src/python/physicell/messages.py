"""YAML conversion and editable views over generated FlatBuffers objects."""

import re
from collections.abc import Mapping, MutableMapping, MutableSequence, Sequence
from copy import deepcopy
from functools import cache
from math import isfinite
from pathlib import PurePath

import numpy as np
import physicell_api as api
import yaml
from physicell_api._contract import (
    CHOICES,
    FIELDS,
    IDENTIFIERS,
    INLINE_FIELDS,
    MAP_KEYS,
    MAP_VALUES,
    PRESERVE_EMPTY,
    REFERENCES,
    REQUIRED,
    SCALAR_OR_VECTOR,
    SELECTOR_TARGETS,
    SEQUENCE_ROLES,
    TEXT_ROLES,
    VECTOR_LENGTHS,
)
from physicell_api._contract import FILE_IDENTIFIER as FILE_IDENTIFIER

_TABLE_NAMES = {getattr(api, name): name for name in FIELDS}
_MAPPING_TYPES = {f"[{name}]" for name, fields in FIELDS.items() if list(fields) == ["key", "value"]}


class SettingsLoader(getattr(yaml, "CBaseLoader", yaml.BaseLoader)):
    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise ValueError(f"{node.start_mark}: duplicate model setting")
        if "" in mapping:
            raise ValueError(f"{node.start_mark}: expected a nonempty mapping key")
        return mapping

    def get_single_data(self):
        root = self.get_single_node()
        if root is None:
            return None
        active, validated = set(), set()

        def visit(node, depth):
            if depth > 64 or node in active:
                raise ValueError("Cyclic or excessively nested configuration")
            if node in validated or isinstance(node, yaml.ScalarNode):
                return
            children = (value for _, value in node.value) if isinstance(node, yaml.MappingNode) else node.value
            active.add(node)
            for child in children:
                visit(child, depth + 1)
            active.remove(node)
            validated.add(node)

        visit(root, 0)
        return self.construct_document(root)


@cache
def members(table):
    # flatc initializes native attributes in field order, including absent
    # optionals. Pair schema keys with the generated object attributes.
    obj = getattr(api, table)()
    return {key: (attr, kind) for (key, kind), attr in zip(FIELDS[table].items(), vars(obj), strict=True)}


def _text(value):
    return value.decode() if isinstance(value, bytes) else value


_NUMERIC_FIELDS = {"double", "long", "uint", "ulong", "bool"}
_YAML_DOUBLE = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_YAML_INTEGER = re.compile(r"[+-]?[0-9]+")


def _scalar(value, kind, path, *, typed=False):
    if isinstance(value, Mapping) and {"parameter", "units"} <= value.keys():
        raise ValueError(f"{path}: Unresolved parameter reference {value['parameter']!r} in native settings")
    if isinstance(value, (Mapping, list, tuple, Vector)):
        raise ValueError(f"{path}: expected {kind}")
    if typed and kind in _NUMERIC_FIELDS and isinstance(value, str):
        raise ValueError(f"{path}: expected a Python {kind} value")
    try:
        if kind == "string":
            return str(_text(value))
        if kind == "bool":
            if isinstance(value, bool):
                return value
            if isinstance(value, str) and value.lower() in ("true", "false"):
                return value.lower() == "true"
            raise ValueError
        if isinstance(value, bool):
            raise ValueError
        if isinstance(value, str):
            literal = _YAML_DOUBLE if kind == "double" else _YAML_INTEGER
            if not literal.fullmatch(value):
                raise ValueError
        if kind == "double":
            number = float(value)
            if isfinite(number):
                return value if isinstance(value, int) else number
        else:
            low, high = {"long": (-2**63, 2**63), "uint": (0, 2**32), "ulong": (0, 2**64)}[kind]
            number = int(value)
            if isinstance(value, (int, str)) and low <= number < high:
                return number
    except (TypeError, ValueError, OverflowError):
        pass
    raise ValueError(f"{path}: expected {kind}, got {value!r}")


_SELECTORS = {
    table: {token: target for (owner, target), values in SELECTOR_TARGETS.items()
            if owner == table for token in values.split(",")}
    for table, _ in SELECTOR_TARGETS
}


def _selector(value, kind, path, *, typed=False):
    obj = getattr(api, kind)()
    if isinstance(value, str):
        token, target = value, None
    elif isinstance(value, Mapping) and len(value) == 1:
        (token, target), = value.items()
    else:
        raise ValueError(f"{path}: expected a rule selector")
    field = _SELECTORS[kind].get(token)
    if token not in CHOICES[kind, "kind"] or (field is None) != (target is None):
        raise ValueError(f"{path}: invalid {kind} selector {token!r}")
    obj.kind = token
    if field is not None:
        _assign(obj, kind, field, target, path, typed=typed)
    return obj


def to_object(value, kind="Model", path="native model", *, typed=False):
    """Bind concrete settings, reporting invalid fields at their YAML paths."""
    if value is None:
        return None
    if kind in FIELDS and isinstance(value, getattr(api, kind)):
        return value
    if typed and kind in FIELDS and kind != "NumberMap":
        raise ValueError(f"{path}: expected an api.{kind} instance")
    if kind in _SELECTORS:
        return _selector(value, kind, path, typed=typed)
    if kind == "YamlValue":
        if isinstance(value, Mapping):
            return api.YamlValue(mapping=to_object(value, "[YamlEntry]", path))
        if isinstance(value, (tuple, list, Vector)):
            return api.YamlValue(sequence=to_object(value, "[YamlValue]", path))
        return api.YamlValue(scalar=str(value))
    if kind == "NumberMap":
        obj = api.NumberMap()
        _assign(obj, kind, "entries", value, path, typed=typed)
        return obj
    if kind in _MAPPING_TYPES:
        if not isinstance(value, Mapping):
            raise ValueError(f"{path}: expected a mapping")
        return [_bind_record({"key": key, "value": item}, kind[1:-1], f"{path}.{key}", typed=typed)
                for key, item in value.items()]
    if kind.startswith("["):
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            raise ValueError(f"{path}: expected a list")
        return [to_object(item, kind[1:-1], f"{path}[{i}]", typed=typed) for i, item in enumerate(value)]
    if kind not in FIELDS:
        return _scalar(value, kind, path, typed=typed)
    if kind == "Protocol" and isinstance(value, str):
        return api.Protocol(reference=value)
    if kind == "Positions" and isinstance(value, str):
        return api.Positions(filename=value)
    if kind == "CustomDatum" and isinstance(value, (str, int, float)):
        return api.CustomDatum(value=_scalar(value, "double", path, typed=typed))
    if not isinstance(value, Mapping):
        raise ValueError(f"{path}: expected a {kind} mapping")
    return _bind_record(value, kind, path, typed=typed)


def _bind_record(value, kind, path, *, typed):
    obj = getattr(api, kind)()
    for key, item in value.items():
        _assign(obj, kind, key, item, path, typed=typed)
    return obj


@cache
def public_fields(kind):
    paths = {}
    for key, (_, child) in members(kind).items():
        if (kind, key) in INLINE_FIELDS:
            for name, path in public_fields(child).items():
                paths[name] = (key, *path)
        else:
            paths[key] = (key,)
    return paths


def _owner(obj, kind, key, create):
    for part in public_fields(kind)[key][:-1]:
        attr, kind = members(kind)[part]
        nested = getattr(obj, attr)
        if nested is None:
            if not create:
                raise KeyError(key)
            nested = getattr(api, kind)()
            setattr(obj, attr, nested)
        obj = nested
    return obj, kind


def _identifier(value, path):
    if not isinstance(value, str) or not re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*", value):
        raise ValueError(f"{path}: invalid identifier {value!r}, use lowercase snake_case")


def _entry(field, kind, name, value, path, *, typed=False):
    key = MAP_KEYS[field]
    if not isinstance(name, str) or not name:
        raise ValueError(f"{path}: expected a nonempty string key")
    if field in REFERENCES or field in IDENTIFIERS:
        _identifier(name, path)
    if projected := MAP_VALUES.get(field):
        return _bind_record({key: name, projected: value}, kind, path, typed=typed)
    row = to_object(value, kind, path, typed=typed)
    attr = members(kind)[key][0]
    if row is None or getattr(row, attr) is not None:
        raise ValueError(f"{path}: map owns {key}")
    if row is value:
        row = deepcopy(row)
    _assign(row, kind, key, name, path)
    return row


def bind_constructor(obj, kind, key, value):
    """Keep already typed Object API arguments, including NumPy vectors."""
    owner, table = _owner(obj, kind, key, True)
    attr, child = members(table)[key]
    if child in _NUMERIC_FIELDS and isinstance(value, str):
        raise ValueError(f"{kind}.{key}: expected a Python {child} value")
    if child.startswith("[") and child[1:-1] in _NUMERIC_FIELDS and isinstance(value, (list, tuple)) and (
        any(isinstance(item, str) for item in value)
    ):
        raise ValueError(f"{kind}.{key}: expected Python {child[1:-1]} values")
    if child in FIELDS or child in _NUMERIC_FIELDS or (table, key) in MAP_KEYS or (table, key) in SCALAR_OR_VECTOR or isinstance(value, Mapping) or (
        isinstance(value, (list, tuple)) and any(isinstance(x, Mapping) for x in value)
    ):
        _assign(owner, table, key, value, kind, typed=True)
    else:
        setattr(owner, attr, value)


def _assign(obj, kind, key, item, path, *, typed=False):
    if key not in public_fields(kind):
        raise ValueError(f"{path}: unexpected field {key!r}")
    obj, kind = _owner(obj, kind, key, item is not None)
    attr, child = members(kind)[key]
    if child == "string" and item is not None and not isinstance(item, (str, PurePath, Mapping)):
        raise ValueError(f"{path}.{key}: expected string")
    field = kind, key
    if item is not None and field in MAP_KEYS:
        if isinstance(item, Mapping):
            value = [_entry(field, child[1:-1], k, v, f"{path}.{key}.{k}", typed=typed) for k, v in item.items()]
        elif field in PRESERVE_EMPTY and isinstance(item, list) and not item:
            value = []
        elif SEQUENCE_ROLES.get(field) == "repeated_updates":
            value = [to_object(row, child[1:-1], f"{path}.{key}[{i}]", typed=typed) for i, row in enumerate(item)]
        else:
            raise ValueError(f"{path}.{key}: expected a mapping")
    else:
        if field in SCALAR_OR_VECTOR and item is not None and not isinstance(item, (Sequence, np.ndarray, Vector)):
            item = [item]
        if field in SCALAR_OR_VECTOR and isinstance(item, str):
            item = [item]
        value = item if isinstance(item, np.ndarray) else to_object(item, child, f"{path}.{key}", typed=typed)
    setattr(obj, attr, value)
    # Only retain lexical differences, never a second settings tree.
    if (child not in FIELDS and not child.startswith("[") and not isinstance(item, PurePath)
            and type(item) is not type(value)):
        obj.__dict__.setdefault("_tokens", {})[attr] = item
    elif hasattr(obj, "_tokens"):
        obj._tokens.pop(attr, None)


def _read(obj, attr, child):
    value = getattr(obj, attr)
    # flatc can return read-only NumPy views for numeric vectors. Materialize
    # the vector once on its owner so settings edits and Pack see the same list.
    if child.startswith("[") and (isinstance(value, tuple) or hasattr(value, "tolist")):
        value = list(value) if isinstance(value, tuple) else value.tolist()
        setattr(obj, attr, value)
    token = getattr(obj, "_tokens", {}).get(attr)
    if token is not None and _scalar(token, child, attr) == value:
        return token
    return _view(value, child)


class _View:
    def __repr__(self):
        return repr(plain(self))

    def __deepcopy__(self, memo):
        return plain(self)


class _MappingView(_View, MutableMapping):
    def setdefault(self, key, default=None):
        if key not in self:
            self[key] = default
        return self[key]

    def __len__(self):
        return sum(1 for _ in self)


class _TargetedSelector(_MappingView):
    def __init__(self, obj, token, field):
        self.obj = obj
        self.token = token
        self.field = field

    def __iter__(self):
        yield self.token

    def __getitem__(self, key):
        if key != self.token:
            raise KeyError(key)
        return _text(getattr(self.obj, self.field))

    def __setitem__(self, key, value):
        if key != self.token:
            raise KeyError(key)
        kind = _TABLE_NAMES[type(self.obj)]
        selector = _selector({key: value}, kind, kind)
        setattr(self.obj, self.field, getattr(selector, self.field))

    def __delitem__(self, key):
        if key != self.token:
            raise KeyError(key)
        raise TypeError("A targeted selector requires a target. Replace the whole selector instead.")


class Settings(_MappingView):
    def __init__(self, obj, hidden=None):
        self.hidden = hidden
        self.obj = obj
        self.kind = _TABLE_NAMES[type(obj)]
        self.fields = public_fields(self.kind)

    def __iter__(self):
        for key in self.fields:
            try:
                self._field(key)
            except KeyError:
                continue
            yield key

    def _field(self, key):
        if key == self.hidden:
            raise KeyError(key)
        obj, kind = _owner(self.obj, self.kind, key, False)
        attr, child = members(kind)[key]
        if getattr(obj, attr) is None:
            raise KeyError(key)
        return obj, kind, attr, child

    def __getitem__(self, key):
        obj, kind, attr, child = self._field(key)
        field = kind, key
        if field in MAP_KEYS:
            view = Entries(getattr(obj, attr), child[1:-1], field)
            if SEQUENCE_ROLES.get(field) == "repeated_updates" and len(set(view)) != len(view):
                return Vector(view.rows, view.kind)
            return view
        value = _read(obj, attr, child)
        if field in SCALAR_OR_VECTOR and len(value) == 1:
            return value[0]
        return value

    def __setitem__(self, key, value):
        if key == self.hidden:
            raise KeyError(key)
        _assign(self.obj, self.kind, key, value, self.kind)

    def __delitem__(self, key):
        if key not in self:
            raise KeyError(key)
        self[key] = None


class Entries(_MappingView):
    def __init__(self, rows, kind, field=None):
        self.field = field
        self.key = MAP_KEYS[field] if field else "key"
        self.value = MAP_VALUES.get(field) if field else "value"
        self.attr = members(kind)[self.key][0]
        self.rows = rows
        self.kind = kind

    def __iter__(self):
        return (_text(getattr(row, self.attr)) for row in self.rows)

    def _index(self, key):
        for i, name in enumerate(self):
            if key == name:
                return i
        raise KeyError(key)

    def __getitem__(self, key):
        row = self.rows[self._index(key)]
        if self.value is None:
            return Settings(row, self.key)
        return Settings(row)[self.value]

    def __setitem__(self, key, value):
        row = (_entry(self.field, self.kind, key, value, str(key)) if self.field else
               to_object({"key": key, "value": value}, self.kind))
        try:
            index = self._index(key)
        except KeyError:
            self.rows.append(row)
        else:
            self.rows[index] = row

    def __delitem__(self, key):
        del self.rows[self._index(key)]


class Vector(_View, MutableSequence):
    def __init__(self, rows, child):
        self.rows = rows
        self.child = child

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [_view(item, self.child) for item in self.rows[index]]
        return _view(self.rows[index], self.child)

    def __setitem__(self, index, value):
        self.rows[index] = to_object(value, f"[{self.child}]" if isinstance(index, slice) else self.child)

    def __delitem__(self, index):
        del self.rows[index]

    def insert(self, index, value):
        self.rows.insert(index, to_object(value, self.child))

    def __eq__(self, other):
        return list(self) == other

    def __mul__(self, count):
        return list(self) * count


def _view(obj, kind):
    if obj is None:
        return None
    if kind in _SELECTORS:
        token = _text(obj.kind)
        field = _SELECTORS[kind].get(token)
        return _TargetedSelector(obj, token, field) if field else token
    if kind == "YamlValue":
        if obj.mapping is not None:
            return Entries(obj.mapping, "YamlEntry")
        if obj.sequence is not None:
            return Vector(obj.sequence, "YamlValue")
        return _text(obj.scalar)
    if kind == "NumberMap":
        if obj.entries is None:
            obj.entries = []
        return Entries(obj.entries, "NumberEntry")
    if kind in _MAPPING_TYPES:
        return Entries(obj, kind[1:-1])
    if kind.startswith("["):
        return Vector(obj, kind[1:-1])
    if kind not in FIELDS:
        return _text(obj.item() if hasattr(obj, "item") else obj)
    if kind in ("Protocol", "Positions"):
        # Scalar shorthand cannot represent overrides on the same record.
        attr = "reference" if kind == "Protocol" else "filename"
        value = getattr(obj, attr)
        if value is not None and len(Settings(obj)) == 1:
            return _text(value)
    return Settings(obj)


def plain(value):
    """Materialize a snapshot for YAML export."""
    if isinstance(value, Mapping):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (Vector, list, tuple)):
        return [plain(v) for v in value]
    return value


def validate(obj, path="native model"):
    """Check the actual object graph, including edits made via generated attributes."""
    kind = _TABLE_NAMES[type(obj)]
    fields = members(kind)
    if kind == "YamlValue" and sum(getattr(obj, attr) is not None for attr, _ in fields.values()) != 1:
        raise ValueError(f"{path}: expected exactly one metadata value")
    unknown = vars(obj).keys() - {attr for attr, _ in fields.values()} - {"_tokens"}
    if unknown:
        raise ValueError(f"{path}: unexpected attributes {sorted(unknown)}")
    for key, (attr, child) in fields.items():
        value = getattr(obj, attr)
        field = f"{path}.{key}"
        if value is None:
            if (kind, key) in REQUIRED:
                raise ValueError(f"{field} is required")
            continue
        descriptor = kind, key
        if TEXT_ROLES.get(descriptor) == "label" and not value:
            raise ValueError(f"{field}: expected a nonempty label")
        if descriptor in VECTOR_LENGTHS and len(value) != VECTOR_LENGTHS[descriptor]:
            raise ValueError(f"{field}: expected length {VECTOR_LENGTHS[descriptor]}")
        if descriptor in MAP_KEYS:
            entries = Entries(value, child[1:-1], descriptor)
            seen = set()
            for name in entries:
                if not name or (name in seen and SEQUENCE_ROLES.get(descriptor) != "repeated_updates"):
                    raise ValueError(f"{field}: missing or duplicate key {name!r}")
                if descriptor in REFERENCES or descriptor in IDENTIFIERS:
                    _identifier(name, field)
                seen.add(name)
        elif descriptor in IDENTIFIERS or descriptor in REFERENCES:
            for name in value if child.startswith("[") else [value]:
                _identifier(_text(name), field)
        choices = CHOICES.get((kind, key))
        if choices and _text(value) not in choices:
            raise ValueError(f"{field}: expected one of {choices}")
        if child.startswith("["):
            if isinstance(value, np.ndarray):
                # flatc packs the raw array bytes without converting to the schema type.
                dtype = {"[double]": np.float64, "[long]": np.int64}.get(child)
                if dtype is None or value.ndim != 1 or value.dtype != dtype:
                    raise ValueError(f"{field}: incompatible NumPy shape or dtype for {child}")
            elif not isinstance(value, (tuple, list)):
                raise ValueError(f"{field}: expected a vector")
            keys = set() if child in _MAPPING_TYPES and descriptor not in MAP_KEYS else None
            for i, item in enumerate(value):
                _validate_value(item, child[1:-1], f"{field}[{i}]")
                if keys is not None:
                    name = _text(item.key)
                    if not name or name in keys or item.value is None:
                        raise ValueError(f"{field}[{i}]: invalid or duplicate mapping entry {name!r}")
                    keys.add(name)
        else:
            _validate_value(value, child, field)


def _validate_value(value, kind, path):
    if kind in FIELDS:
        if not isinstance(value, getattr(api, kind)):
            raise ValueError(f"{path}: expected {kind}")
        validate(value, path)
    elif kind == "string":
        if not isinstance(value, (str, bytes)) or "\0" in _text(value):
            raise ValueError(f"{path}: expected string without embedded nulls")
    else:
        if isinstance(value, (str, bytes)):
            raise ValueError(f"{path}: expected {kind}")
        _scalar(value.item() if hasattr(value, "item") else value, kind, path)
