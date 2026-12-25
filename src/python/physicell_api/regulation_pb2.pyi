from physicell_api import options_pb2 as _options_pb2
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Mapping as _Mapping
from typing import Any as _Any, ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class ReactionRegulator(_message.Message):
    __slots__ = ("source", "name", "effect", "half", "units", "hill", "yaml_fields")
    class Source(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
        __slots__ = ()
        SOURCE_UNSPECIFIED: _ClassVar[ReactionRegulator.Source]
        SOURCE_SPECIES: _ClassVar[ReactionRegulator.Source]
        SOURCE_SUBSTRATE: _ClassVar[ReactionRegulator.Source]
        SOURCE_PRESSURE: _ClassVar[ReactionRegulator.Source]
        SOURCE_REPLICATION_STRESS: _ClassVar[ReactionRegulator.Source]
        SOURCE_DNA_DAMAGE: _ClassVar[ReactionRegulator.Source]
        SOURCE_LESION: _ClassVar[ReactionRegulator.Source]
        SOURCE_STALLED_FORKS: _ClassVar[ReactionRegulator.Source]
        SOURCE_INHERITED_LOCI: _ClassVar[ReactionRegulator.Source]
        SOURCE_MEMBRANE_CONTACTS: _ClassVar[ReactionRegulator.Source]
        SOURCE_MAINTENANCE_SHORTFALL: _ClassVar[ReactionRegulator.Source]
        SOURCE_BASAL_TRACTION: _ClassVar[ReactionRegulator.Source]
        SOURCE_UNATTACHED_UNITS: _ClassVar[ReactionRegulator.Source]
        SOURCE_CHROMOSOME_IMBALANCE: _ClassVar[ReactionRegulator.Source]
        SOURCE_MISSEGREGATED_UNITS: _ClassVar[ReactionRegulator.Source]
    SOURCE_UNSPECIFIED: ReactionRegulator.Source
    SOURCE_SPECIES: ReactionRegulator.Source
    SOURCE_SUBSTRATE: ReactionRegulator.Source
    SOURCE_PRESSURE: ReactionRegulator.Source
    SOURCE_REPLICATION_STRESS: ReactionRegulator.Source
    SOURCE_DNA_DAMAGE: ReactionRegulator.Source
    SOURCE_LESION: ReactionRegulator.Source
    SOURCE_STALLED_FORKS: ReactionRegulator.Source
    SOURCE_INHERITED_LOCI: ReactionRegulator.Source
    SOURCE_MEMBRANE_CONTACTS: ReactionRegulator.Source
    SOURCE_MAINTENANCE_SHORTFALL: ReactionRegulator.Source
    SOURCE_BASAL_TRACTION: ReactionRegulator.Source
    SOURCE_UNATTACHED_UNITS: ReactionRegulator.Source
    SOURCE_CHROMOSOME_IMBALANCE: ReactionRegulator.Source
    SOURCE_MISSEGREGATED_UNITS: ReactionRegulator.Source
    class Effect(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
        __slots__ = ()
        EFFECT_UNSPECIFIED: _ClassVar[ReactionRegulator.Effect]
        EFFECT_ACTIVATE: _ClassVar[ReactionRegulator.Effect]
        EFFECT_INHIBIT: _ClassVar[ReactionRegulator.Effect]
    EFFECT_UNSPECIFIED: ReactionRegulator.Effect
    EFFECT_ACTIVATE: ReactionRegulator.Effect
    EFFECT_INHIBIT: ReactionRegulator.Effect
    SOURCE_FIELD_NUMBER: _ClassVar[int]
    NAME_FIELD_NUMBER: _ClassVar[int]
    EFFECT_FIELD_NUMBER: _ClassVar[int]
    HALF_FIELD_NUMBER: _ClassVar[int]
    UNITS_FIELD_NUMBER: _ClassVar[int]
    HILL_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    source: ReactionRegulator.Source
    name: str
    effect: ReactionRegulator.Effect
    half: float
    units: str
    hill: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, source: _Optional[_Union[ReactionRegulator.Source, str]] = ..., name: _Optional[str] = ..., effect: _Optional[_Union[ReactionRegulator.Effect, str]] = ..., half: _Optional[float] = ..., units: _Optional[str] = ..., hill: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...
