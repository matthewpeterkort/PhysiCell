from physicell_api import options_pb2 as _options_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import Any as _Any, ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class CellPositions(_message.Message):
    __slots__ = ("enabled", "defaults", "cells", "type", "folder", "filename", "csv_data", "yaml_fields")
    ENABLED_FIELD_NUMBER: _ClassVar[int]
    DEFAULTS_FIELD_NUMBER: _ClassVar[int]
    CELLS_FIELD_NUMBER: _ClassVar[int]
    TYPE_FIELD_NUMBER: _ClassVar[int]
    FOLDER_FIELD_NUMBER: _ClassVar[int]
    FILENAME_FIELD_NUMBER: _ClassVar[int]
    CSV_DATA_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    enabled: bool
    defaults: PlateDefaults
    cells: PlateCellList
    type: str
    folder: str
    filename: str
    csv_data: str
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, enabled: _Optional[bool] = ..., defaults: _Optional[_Union[PlateDefaults, _Mapping[_Any, _Any]]] = ..., cells: _Optional[_Union[PlateCellList, _Mapping[_Any, _Any]]] = ..., type: _Optional[str] = ..., folder: _Optional[str] = ..., filename: _Optional[str] = ..., csv_data: _Optional[str] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class PlateDefaults(_message.Message):
    __slots__ = ("cell_type", "yaml_fields")
    CELL_TYPE_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    cell_type: str
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, cell_type: _Optional[str] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class PlateCell(_message.Message):
    __slots__ = ("position_um", "cell_type", "phase_index", "phase_elapsed_min", "volume_um3", "motility_angle_rad", "plate_area_um2", "plate_traction_pN", "plate_gap_um", "plate_attached", "replication_fraction", "dna_lesions", "chromosome_units", "unattached_units", "merotelic_units", "dna_nucleotide_fmol", "dna_analog_fmol", "pools_fmol", "lesions_by_class", "behaviors", "yaml_fields")
    class PoolsFmolEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: float
        def __init__(self, key: _Optional[str] = ..., value: _Optional[float] = ...) -> None: ...
    class LesionsByClassEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: float
        def __init__(self, key: _Optional[str] = ..., value: _Optional[float] = ...) -> None: ...
    class BehaviorsEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: float
        def __init__(self, key: _Optional[str] = ..., value: _Optional[float] = ...) -> None: ...
    POSITION_UM_FIELD_NUMBER: _ClassVar[int]
    CELL_TYPE_FIELD_NUMBER: _ClassVar[int]
    PHASE_INDEX_FIELD_NUMBER: _ClassVar[int]
    PHASE_ELAPSED_MIN_FIELD_NUMBER: _ClassVar[int]
    VOLUME_UM3_FIELD_NUMBER: _ClassVar[int]
    MOTILITY_ANGLE_RAD_FIELD_NUMBER: _ClassVar[int]
    PLATE_AREA_UM2_FIELD_NUMBER: _ClassVar[int]
    PLATE_TRACTION_PN_FIELD_NUMBER: _ClassVar[int]
    PLATE_GAP_UM_FIELD_NUMBER: _ClassVar[int]
    PLATE_ATTACHED_FIELD_NUMBER: _ClassVar[int]
    REPLICATION_FRACTION_FIELD_NUMBER: _ClassVar[int]
    DNA_LESIONS_FIELD_NUMBER: _ClassVar[int]
    CHROMOSOME_UNITS_FIELD_NUMBER: _ClassVar[int]
    UNATTACHED_UNITS_FIELD_NUMBER: _ClassVar[int]
    MEROTELIC_UNITS_FIELD_NUMBER: _ClassVar[int]
    DNA_NUCLEOTIDE_FMOL_FIELD_NUMBER: _ClassVar[int]
    DNA_ANALOG_FMOL_FIELD_NUMBER: _ClassVar[int]
    POOLS_FMOL_FIELD_NUMBER: _ClassVar[int]
    LESIONS_BY_CLASS_FIELD_NUMBER: _ClassVar[int]
    BEHAVIORS_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    position_um: _containers.RepeatedScalarFieldContainer[float]
    cell_type: str
    phase_index: float
    phase_elapsed_min: float
    volume_um3: float
    motility_angle_rad: float
    plate_area_um2: float
    plate_traction_pN: float
    plate_gap_um: float
    plate_attached: float
    replication_fraction: float
    dna_lesions: float
    chromosome_units: float
    unattached_units: float
    merotelic_units: float
    dna_nucleotide_fmol: float
    dna_analog_fmol: float
    pools_fmol: _containers.ScalarMap[str, float]
    lesions_by_class: _containers.ScalarMap[str, float]
    behaviors: _containers.ScalarMap[str, float]
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, position_um: _Optional[_Iterable[float]] = ..., cell_type: _Optional[str] = ..., phase_index: _Optional[float] = ..., phase_elapsed_min: _Optional[float] = ..., volume_um3: _Optional[float] = ..., motility_angle_rad: _Optional[float] = ..., plate_area_um2: _Optional[float] = ..., plate_traction_pN: _Optional[float] = ..., plate_gap_um: _Optional[float] = ..., plate_attached: _Optional[float] = ..., replication_fraction: _Optional[float] = ..., dna_lesions: _Optional[float] = ..., chromosome_units: _Optional[float] = ..., unattached_units: _Optional[float] = ..., merotelic_units: _Optional[float] = ..., dna_nucleotide_fmol: _Optional[float] = ..., dna_analog_fmol: _Optional[float] = ..., pools_fmol: _Optional[_Mapping[str, float]] = ..., lesions_by_class: _Optional[_Mapping[str, float]] = ..., behaviors: _Optional[_Mapping[str, float]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class Plate(_message.Message):
    __slots__ = ("defaults", "cells", "yaml_fields")
    DEFAULTS_FIELD_NUMBER: _ClassVar[int]
    CELLS_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    defaults: PlateDefaults
    cells: PlateCellList
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, defaults: _Optional[_Union[PlateDefaults, _Mapping[_Any, _Any]]] = ..., cells: _Optional[_Union[PlateCellList, _Mapping[_Any, _Any]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class FounderField(_message.Message):
    __slots__ = ("unit", "evidence", "mean", "cv", "zero_fraction", "compartment_volume_um3_column", "yaml_fields")
    UNIT_FIELD_NUMBER: _ClassVar[int]
    EVIDENCE_FIELD_NUMBER: _ClassVar[int]
    MEAN_FIELD_NUMBER: _ClassVar[int]
    CV_FIELD_NUMBER: _ClassVar[int]
    ZERO_FRACTION_FIELD_NUMBER: _ClassVar[int]
    COMPARTMENT_VOLUME_UM3_COLUMN_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    unit: str
    evidence: str
    mean: float
    cv: float
    zero_fraction: float
    compartment_volume_um3_column: str
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, unit: _Optional[str] = ..., evidence: _Optional[str] = ..., mean: _Optional[float] = ..., cv: _Optional[float] = ..., zero_fraction: _Optional[float] = ..., compartment_volume_um3_column: _Optional[str] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class PlateCellList(_message.Message):
    __slots__ = ("values",)
    VALUES_FIELD_NUMBER: _ClassVar[int]
    values: _containers.RepeatedCompositeFieldContainer[PlateCell]
    def __init__(self, values: _Optional[_Iterable[_Union[PlateCell, _Mapping[_Any, _Any]]]] = ...) -> None: ...
