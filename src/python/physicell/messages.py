"""YAML conversion and editable views over generated FlatBuffers objects."""

from collections.abc import Mapping, MutableMapping, MutableSequence, Sequence
from functools import cache
from math import isfinite
from pathlib import PurePath

import numpy as np
import physicell_api as api
import yaml
from physicell_api._contract import CHOICES, FIELDS, REQUIRED

_TABLE_NAMES = {getattr(api, name): name for name in FIELDS}
_MAPPING_TYPES = {f"[{name}]" for name, fields in FIELDS.items() if list(fields) == ["key", "value"]}


class SettingsLoader(getattr(yaml, "CBaseLoader", yaml.BaseLoader)):
    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise ValueError(f"{node.start_mark}: duplicate model setting")
        return mapping


@cache
def members(table):
    # flatc initializes native attributes in field order, including absent
    # optionals. Keep its casing for names such as ID, use_2D and mM.
    obj = getattr(api, table)()
    return {key: (attr, kind) for (key, kind), attr in zip(FIELDS[table].items(), vars(obj), strict=True)}


def _text(value):
    return value.decode() if isinstance(value, bytes) else value


def _scalar(value, kind, path):
    if isinstance(value, Mapping) and {"parameter", "units"} <= value.keys():
        raise ValueError(f"{path}: Unresolved parameter reference {value['parameter']!r} in native settings")
    if isinstance(value, (Mapping, list, tuple, Vector)):
        raise ValueError(f"{path}: expected {kind}")
    try:
        if kind == "string":
            return str(_text(value))
        if kind == "bool":
            if isinstance(value, bool):
                return value
            if isinstance(value, str) and value.strip().lower() in ("true", "false"):
                return value.strip().lower() == "true"
            raise ValueError
        if isinstance(value, bool):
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


def to_object(value, kind="Model", path="native model"):
    """Bind concrete settings, reporting invalid fields at their YAML paths."""
    if value is None:
        return None
    if kind in FIELDS and isinstance(value, getattr(api, kind)):
        return value
    if kind == "YamlValue":
        if isinstance(value, Mapping):
            return api.YamlValue(mapping=to_object(value, "[YamlEntry]", path))
        if isinstance(value, (tuple, list, Vector)):
            return api.YamlValue(sequence=to_object(value, "[YamlValue]", path))
        return api.YamlValue(scalar=str(value))
    if kind == "NumberMap":
        return api.NumberMap(entries=to_object(value, "[NumberEntry]", path))
    if kind in _MAPPING_TYPES:
        if not isinstance(value, Mapping):
            raise ValueError(f"{path}: expected a mapping")
        return [to_object({"key": key, "value": item}, kind[1:-1], f"{path}.{key}")
                for key, item in value.items()]
    if kind.startswith("["):
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            raise ValueError(f"{path}: expected a list")
        return [to_object(item, kind[1:-1], f"{path}[{i}]") for i, item in enumerate(value)]
    if kind not in FIELDS:
        return _scalar(value, kind, path)
    if kind == "Protocol" and isinstance(value, str):
        return api.Protocol(reference=value)
    if kind == "Positions" and isinstance(value, str):
        return api.Positions(filename=value)
    if not isinstance(value, Mapping):
        raise ValueError(f"{path}: expected a {kind} mapping")
    obj = getattr(api, kind)()
    for key, item in value.items():
        _assign(obj, kind, key, item, path)
    return obj


def _assign(obj, kind, key, item, path):
    if key not in members(kind):
        if key == "extensions" and kind == "Model":
            raise ValueError("Compiled model extensions have been removed. Remove extensions and use built-in model settings.")
        raise ValueError(f"{path}: unexpected field {key!r}")
    attr, child = members(kind)[key]
    # Some native text fields also accept numeric tokens (seeds, quantities).
    if (child == "string" and item is not None and not isinstance(item, (str, PurePath, Mapping))
            and key not in ("random_seed", "value", "initial_pN")):
        raise ValueError(f"{path}.{key}: expected string")
    value = to_object(item, child, f"{path}.{key}")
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


class Settings(_MappingView):
    def __init__(self, obj):
        self.obj = obj
        self.kind = _TABLE_NAMES[type(obj)]
        self.fields = members(self.kind)

    def __iter__(self):
        return (k for k, (attr, _) in self.fields.items() if getattr(self.obj, attr) is not None)

    def __getitem__(self, key):
        attr, child = self.fields[key]
        if getattr(self.obj, attr) is None:
            raise KeyError(key)
        return _read(self.obj, attr, child)

    def __setitem__(self, key, value):
        _assign(self.obj, self.kind, key, value, self.kind)

    def __delitem__(self, key):
        if key not in self:
            raise KeyError(key)
        self[key] = None


class Entries(_MappingView):
    def __init__(self, rows, kind):
        self.rows = rows
        self.kind = kind

    def __iter__(self):
        return (_text(row.key) for row in self.rows)

    def _index(self, key):
        for i, name in enumerate(self):
            if key == name:
                return i
        raise KeyError(key)

    def __getitem__(self, key):
        return _read(self.rows[self._index(key)], "value", FIELDS[self.kind]["value"])

    def __setitem__(self, key, value):
        row = to_object({"key": key, "value": value}, self.kind)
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
            keys = set() if child in _MAPPING_TYPES else None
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
