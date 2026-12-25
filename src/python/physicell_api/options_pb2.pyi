from google.protobuf import descriptor_pb2 as _descriptor_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import Any as _Any, ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor
SCHEMA_FIELD_NUMBER: int
schema: _descriptor.FieldDescriptor
DEFINITION_FIELD_NUMBER: int
definition: _descriptor.FieldDescriptor
SEQUENCE_FIELD_NUMBER: int
sequence: _descriptor.FieldDescriptor
DICTIONARY_FIELD_NUMBER: int
dictionary: _descriptor.FieldDescriptor
SECTION_FIELD_NUMBER: int
section: _descriptor.FieldDescriptor
NULLABLE_FIELD_NUMBER: int
nullable: _descriptor.FieldDescriptor
REQUIRED_INPUT_FIELD_NUMBER: int
required_input: _descriptor.FieldDescriptor
PLATE_KIND_FIELD_NUMBER: int
plate_kind: _descriptor.FieldDescriptor
NATIVE_LABEL_FIELD_NUMBER: int
native_label: _descriptor.FieldDescriptor

class YamlValue(_message.Message):
    __slots__ = ("text", "number", "flag", "integer", "unsigned_integer", "object", "list", "null_value")
    TEXT_FIELD_NUMBER: _ClassVar[int]
    NUMBER_FIELD_NUMBER: _ClassVar[int]
    FLAG_FIELD_NUMBER: _ClassVar[int]
    INTEGER_FIELD_NUMBER: _ClassVar[int]
    UNSIGNED_INTEGER_FIELD_NUMBER: _ClassVar[int]
    OBJECT_FIELD_NUMBER: _ClassVar[int]
    LIST_FIELD_NUMBER: _ClassVar[int]
    NULL_VALUE_FIELD_NUMBER: _ClassVar[int]
    text: str
    number: float
    flag: bool
    integer: int
    unsigned_integer: int
    object: YamlObject
    list: YamlList
    null_value: bool
    def __init__(self, text: _Optional[str] = ..., number: _Optional[float] = ..., flag: _Optional[bool] = ..., integer: _Optional[int] = ..., unsigned_integer: _Optional[int] = ..., object: _Optional[_Union[YamlObject, _Mapping[_Any, _Any]]] = ..., list: _Optional[_Union[YamlList, _Mapping[_Any, _Any]]] = ..., null_value: _Optional[bool] = ...) -> None: ...

class YamlObject(_message.Message):
    __slots__ = ("fields",)
    class FieldsEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: YamlValue
        def __init__(self, key: _Optional[str] = ..., value: _Optional[_Union[YamlValue, _Mapping[_Any, _Any]]] = ...) -> None: ...
    FIELDS_FIELD_NUMBER: _ClassVar[int]
    fields: _containers.MessageMap[str, YamlValue]
    def __init__(self, fields: _Optional[_Mapping[str, YamlValue]] = ...) -> None: ...

class YamlList(_message.Message):
    __slots__ = ("values",)
    VALUES_FIELD_NUMBER: _ClassVar[int]
    values: _containers.RepeatedCompositeFieldContainer[YamlValue]
    def __init__(self, values: _Optional[_Iterable[_Union[YamlValue, _Mapping[_Any, _Any]]]] = ...) -> None: ...

class YamlFields(_message.Message):
    __slots__ = ("empty", "overrides")
    class OverridesEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: YamlValue
        def __init__(self, key: _Optional[str] = ..., value: _Optional[_Union[YamlValue, _Mapping[_Any, _Any]]] = ...) -> None: ...
    EMPTY_FIELD_NUMBER: _ClassVar[int]
    OVERRIDES_FIELD_NUMBER: _ClassVar[int]
    empty: _containers.RepeatedScalarFieldContainer[str]
    overrides: _containers.MessageMap[str, YamlValue]
    def __init__(self, empty: _Optional[_Iterable[str]] = ..., overrides: _Optional[_Mapping[str, YamlValue]] = ...) -> None: ...

class NumberMap(_message.Message):
    __slots__ = ("values",)
    class ValuesEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: float
        def __init__(self, key: _Optional[str] = ..., value: _Optional[float] = ...) -> None: ...
    VALUES_FIELD_NUMBER: _ClassVar[int]
    values: _containers.ScalarMap[str, float]
    def __init__(self, values: _Optional[_Mapping[str, float]] = ...) -> None: ...

class StringList(_message.Message):
    __slots__ = ("values",)
    VALUES_FIELD_NUMBER: _ClassVar[int]
    values: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, values: _Optional[_Iterable[str]] = ...) -> None: ...
