from physicell_api import cell_pb2 as _cell_pb2
from physicell_api import options_pb2 as _options_pb2
from physicell_api import plate_pb2 as _plate_pb2
from physicell_api import run_pb2 as _run_pb2
from physicell_api import well_pb2 as _well_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import Any as _Any, ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class InitialConditions(_message.Message):
    __slots__ = ("cell_positions", "yaml_fields")
    CELL_POSITIONS_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    cell_positions: _plate_pb2.CellPositions
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, cell_positions: _Optional[_Union[_plate_pb2.CellPositions, _Mapping[_Any, _Any]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class UserParameter(_message.Message):
    __slots__ = ("type", "units", "value", "yaml_fields")
    TYPE_FIELD_NUMBER: _ClassVar[int]
    UNITS_FIELD_NUMBER: _ClassVar[int]
    VALUE_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    type: str
    units: str
    value: _options_pb2.YamlValue
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, type: _Optional[str] = ..., units: _Optional[str] = ..., value: _Optional[_Union[_options_pb2.YamlValue, _Mapping[_Any, _Any]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class Model(_message.Message):
    __slots__ = ("domain", "overall", "options", "save", "microenvironment_setup", "initial_conditions", "cell_definitions", "user_parameters", "buffer_model", "matrix", "vascular_supply", "plate_surface", "finite_voronoi", "cell_rules", "cell_insertions", "medium_schedule", "boundary_schedule", "plate_washes", "well_fluid", "track_lineage", "track_medium", "custom_metadata", "settings", "yaml_fields")
    class UserParametersEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: UserParameter
        def __init__(self, key: _Optional[str] = ..., value: _Optional[_Union[UserParameter, _Mapping[_Any, _Any]]] = ...) -> None: ...
    DOMAIN_FIELD_NUMBER: _ClassVar[int]
    OVERALL_FIELD_NUMBER: _ClassVar[int]
    OPTIONS_FIELD_NUMBER: _ClassVar[int]
    SAVE_FIELD_NUMBER: _ClassVar[int]
    MICROENVIRONMENT_SETUP_FIELD_NUMBER: _ClassVar[int]
    INITIAL_CONDITIONS_FIELD_NUMBER: _ClassVar[int]
    CELL_DEFINITIONS_FIELD_NUMBER: _ClassVar[int]
    USER_PARAMETERS_FIELD_NUMBER: _ClassVar[int]
    BUFFER_MODEL_FIELD_NUMBER: _ClassVar[int]
    MATRIX_FIELD_NUMBER: _ClassVar[int]
    VASCULAR_SUPPLY_FIELD_NUMBER: _ClassVar[int]
    PLATE_SURFACE_FIELD_NUMBER: _ClassVar[int]
    FINITE_VORONOI_FIELD_NUMBER: _ClassVar[int]
    CELL_RULES_FIELD_NUMBER: _ClassVar[int]
    CELL_INSERTIONS_FIELD_NUMBER: _ClassVar[int]
    MEDIUM_SCHEDULE_FIELD_NUMBER: _ClassVar[int]
    BOUNDARY_SCHEDULE_FIELD_NUMBER: _ClassVar[int]
    PLATE_WASHES_FIELD_NUMBER: _ClassVar[int]
    WELL_FLUID_FIELD_NUMBER: _ClassVar[int]
    TRACK_LINEAGE_FIELD_NUMBER: _ClassVar[int]
    TRACK_MEDIUM_FIELD_NUMBER: _ClassVar[int]
    CUSTOM_METADATA_FIELD_NUMBER: _ClassVar[int]
    SETTINGS_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    domain: _run_pb2.Domain
    overall: _run_pb2.Overall
    options: _run_pb2.Options
    save: _run_pb2.Save
    microenvironment_setup: _run_pb2.Microenvironment
    initial_conditions: InitialConditions
    cell_definitions: _containers.RepeatedCompositeFieldContainer[_cell_pb2.CellDefinition]
    user_parameters: _containers.MessageMap[str, UserParameter]
    buffer_model: _well_pb2.BufferModel
    matrix: _well_pb2.FiberMatrix
    vascular_supply: _well_pb2.PerfusedVessels
    plate_surface: _well_pb2.PlateSurface
    finite_voronoi: _run_pb2.FiniteVoronoi
    cell_rules: _containers.RepeatedCompositeFieldContainer[_run_pb2.Ruleset]
    cell_insertions: _containers.RepeatedCompositeFieldContainer[Insertion]
    medium_schedule: _containers.RepeatedCompositeFieldContainer[_run_pb2.MediumEvent]
    boundary_schedule: _containers.RepeatedCompositeFieldContainer[_run_pb2.BoundaryEvent]
    plate_washes: _containers.RepeatedCompositeFieldContainer[_well_pb2.PlateWash]
    well_fluid: _well_pb2.WellFluid
    track_lineage: bool
    track_medium: bool
    custom_metadata: _options_pb2.YamlObject
    settings: _options_pb2.YamlObject
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, domain: _Optional[_Union[_run_pb2.Domain, _Mapping[_Any, _Any]]] = ..., overall: _Optional[_Union[_run_pb2.Overall, _Mapping[_Any, _Any]]] = ..., options: _Optional[_Union[_run_pb2.Options, _Mapping[_Any, _Any]]] = ..., save: _Optional[_Union[_run_pb2.Save, _Mapping[_Any, _Any]]] = ..., microenvironment_setup: _Optional[_Union[_run_pb2.Microenvironment, _Mapping[_Any, _Any]]] = ..., initial_conditions: _Optional[_Union[InitialConditions, _Mapping[_Any, _Any]]] = ..., cell_definitions: _Optional[_Iterable[_Union[_cell_pb2.CellDefinition, _Mapping[_Any, _Any]]]] = ..., user_parameters: _Optional[_Mapping[str, UserParameter]] = ..., buffer_model: _Optional[_Union[_well_pb2.BufferModel, _Mapping[_Any, _Any]]] = ..., matrix: _Optional[_Union[_well_pb2.FiberMatrix, _Mapping[_Any, _Any]]] = ..., vascular_supply: _Optional[_Union[_well_pb2.PerfusedVessels, _Mapping[_Any, _Any]]] = ..., plate_surface: _Optional[_Union[_well_pb2.PlateSurface, _Mapping[_Any, _Any]]] = ..., finite_voronoi: _Optional[_Union[_run_pb2.FiniteVoronoi, _Mapping[_Any, _Any]]] = ..., cell_rules: _Optional[_Iterable[_Union[_run_pb2.Ruleset, _Mapping[_Any, _Any]]]] = ..., cell_insertions: _Optional[_Iterable[_Union[Insertion, _Mapping[_Any, _Any]]]] = ..., medium_schedule: _Optional[_Iterable[_Union[_run_pb2.MediumEvent, _Mapping[_Any, _Any]]]] = ..., boundary_schedule: _Optional[_Iterable[_Union[_run_pb2.BoundaryEvent, _Mapping[_Any, _Any]]]] = ..., plate_washes: _Optional[_Iterable[_Union[_well_pb2.PlateWash, _Mapping[_Any, _Any]]]] = ..., well_fluid: _Optional[_Union[_well_pb2.WellFluid, _Mapping[_Any, _Any]]] = ..., track_lineage: _Optional[bool] = ..., track_medium: _Optional[bool] = ..., custom_metadata: _Optional[_Union[_options_pb2.YamlObject, _Mapping[_Any, _Any]]] = ..., settings: _Optional[_Union[_options_pb2.YamlObject, _Mapping[_Any, _Any]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class Parameter(_message.Message):
    __slots__ = ("parameter", "units", "yaml_fields")
    PARAMETER_FIELD_NUMBER: _ClassVar[int]
    UNITS_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    parameter: str
    units: str
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, parameter: _Optional[str] = ..., units: _Optional[str] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class Insertion(_message.Message):
    __slots__ = ("time", "positions", "cells", "defaults", "yaml_fields")
    TIME_FIELD_NUMBER: _ClassVar[int]
    POSITIONS_FIELD_NUMBER: _ClassVar[int]
    CELLS_FIELD_NUMBER: _ClassVar[int]
    DEFAULTS_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    time: float
    positions: str
    cells: _plate_pb2.PlateCellList
    defaults: _plate_pb2.PlateDefaults
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, time: _Optional[float] = ..., positions: _Optional[str] = ..., cells: _Optional[_Union[_plate_pb2.PlateCellList, _Mapping[_Any, _Any]]] = ..., defaults: _Optional[_Union[_plate_pb2.PlateDefaults, _Mapping[_Any, _Any]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...
