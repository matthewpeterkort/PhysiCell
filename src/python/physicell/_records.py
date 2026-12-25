"""Typed constructor signatures and domain checks over flatc's Object API."""

from dataclasses import MISSING, dataclass, fields
from functools import wraps

import physicell_api as api

from . import messages

_WRAPPERS = {}


def _public(value, kind, *, frozen=True):
    """Wrap nested records without copying or running their constructors again."""
    if value is None:
        return None
    if kind.startswith("["):
        child = kind[1:-1]
        if messages._mapping(kind):
            return {entry.key: _public(entry.value, messages.FIELDS[child]["value"]) for entry in value}
        if frozen:
            return tuple(_public(item, child) for item in value)
        return messages.Vector(value, child, read=_public)
    if kind in _WRAPPERS:
        return _WRAPPERS[kind]._wrap(value)
    return messages.from_object(value, kind)


def _property(table, field, binding, *, frozen, omit_empty, omit_default):
    name = field.name
    path, encode, decode = binding if isinstance(binding, tuple) else (binding, None, None)
    *parents, key = path.split(".")
    steps = []
    for parent in parents:
        attr, table = messages.members(table)[parent]
        steps.append((attr, getattr(api, table + "T")))
    attr, kind = messages.members(table)[key]

    def get(record):
        if "_object" not in vars(record):
            return vars(record)[name]
        obj = record._object
        for step, _ in steps:
            obj = getattr(obj, step)
            if obj is None:
                return None
        value = getattr(obj, attr)
        if value is None:
            return None if field.default is MISSING else field.default
        if decode:
            return decode(value)
        if not kind.startswith("[") and kind not in messages.FIELDS:
            return messages._read(obj, attr, kind)
        return _public(value, kind, frozen=frozen)

    def set_value(record, value):
        if "_object" not in vars(record):
            vars(record)[name] = value
            return
        obj = record._object
        for step, factory in steps:
            if getattr(obj, step) is None:
                if value is None:
                    return
                setattr(obj, step, factory())
            obj = getattr(obj, step)
        if (omit_empty and not value) or (omit_default and value == field.default):
            value = None
        if encode and value is not None:
            value = encode(value)
        messages._assign(obj, table, key, value, table)

    return property(get, set_value)


def record(native, *, frozen=True, kw_only=True, keep_empty=(), omit_defaults=(), **bindings):
    """Use dataclasses for signatures, defaults, equality and replace().

    Validate constructor arguments before any numeric conversion. Once bound,
    every field is a property on a single generated object.
    """
    def decorate(cls):
        table = native.__name__[:-1]
        cls = dataclass(cls, frozen=frozen, kw_only=kw_only)
        init = cls.__init__
        for field in fields(cls):
            binding = bindings.get(field.name, field.name)
            if not isinstance(binding, property):
                binding = _property(
                    table, field, binding, frozen=frozen,
                    omit_empty=field.default == () and field.name not in keep_empty,
                    omit_default=field.name in omit_defaults,
                )
            setattr(cls, field.name, binding)

        @wraps(init)
        def initialize(self, *args, **kwargs):
            init(self, *args, **kwargs)
            object.__setattr__(self, "_object", native())
            for field in fields(cls):
                object.__setattr__(self, field.name, vars(self).pop(field.name))
            if hasattr(self, "_bound"):
                self._bound()

        def wrap(cls, obj):
            result = cls.__new__(cls)
            object.__setattr__(result, "_object", obj)
            return result

        def to_object(self):
            """Return the live generated FlatBuffers object."""
            return self._object

        def settings(self):
            return messages.from_object(self._object, table)

        cls._settings = settings
        cls.__init__ = initialize
        cls._wrap = classmethod(wrap)
        cls.to_object = to_object
        _WRAPPERS[table] = cls
        return cls

    return decorate
