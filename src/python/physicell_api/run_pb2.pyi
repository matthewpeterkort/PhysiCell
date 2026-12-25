from physicell_api import options_pb2 as _options_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import Any as _Any, ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class FiniteVoronoi(_message.Message):
    __slots__ = ("radius_um", "preferred_height_um", "area_modulus_pN_per_um3", "perimeter_modulus_pN_per_um", "preferred_shape_index", "drag_pN_min_per_um", "alignment_per_min", "edge_propulsion_fraction", "normal_drag_pN_min_per_um", "basal_fibers", "area_tension_pN_per_um", "anchorage", "yaml_fields")
    RADIUS_UM_FIELD_NUMBER: _ClassVar[int]
    PREFERRED_HEIGHT_UM_FIELD_NUMBER: _ClassVar[int]
    AREA_MODULUS_PN_PER_UM3_FIELD_NUMBER: _ClassVar[int]
    PERIMETER_MODULUS_PN_PER_UM_FIELD_NUMBER: _ClassVar[int]
    PREFERRED_SHAPE_INDEX_FIELD_NUMBER: _ClassVar[int]
    DRAG_PN_MIN_PER_UM_FIELD_NUMBER: _ClassVar[int]
    ALIGNMENT_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    EDGE_PROPULSION_FRACTION_FIELD_NUMBER: _ClassVar[int]
    NORMAL_DRAG_PN_MIN_PER_UM_FIELD_NUMBER: _ClassVar[int]
    BASAL_FIBERS_FIELD_NUMBER: _ClassVar[int]
    AREA_TENSION_PN_PER_UM_FIELD_NUMBER: _ClassVar[int]
    ANCHORAGE_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    radius_um: float
    preferred_height_um: float
    area_modulus_pN_per_um3: float
    perimeter_modulus_pN_per_um: float
    preferred_shape_index: float
    drag_pN_min_per_um: float
    alignment_per_min: float
    edge_propulsion_fraction: float
    normal_drag_pN_min_per_um: float
    basal_fibers: BasalFibers
    area_tension_pN_per_um: float
    anchorage: SheetAnchorage
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, radius_um: _Optional[float] = ..., preferred_height_um: _Optional[float] = ..., area_modulus_pN_per_um3: _Optional[float] = ..., perimeter_modulus_pN_per_um: _Optional[float] = ..., preferred_shape_index: _Optional[float] = ..., drag_pN_min_per_um: _Optional[float] = ..., alignment_per_min: _Optional[float] = ..., edge_propulsion_fraction: _Optional[float] = ..., normal_drag_pN_min_per_um: _Optional[float] = ..., basal_fibers: _Optional[_Union[BasalFibers, _Mapping[_Any, _Any]]] = ..., area_tension_pN_per_um: _Optional[float] = ..., anchorage: _Optional[_Union[SheetAnchorage, _Mapping[_Any, _Any]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class SheetAnchorage(_message.Message):
    __slots__ = ("half_area_um2", "area_hill", "crowded_drag_ratio", "edge_drag_ratio", "yaml_fields")
    HALF_AREA_UM2_FIELD_NUMBER: _ClassVar[int]
    AREA_HILL_FIELD_NUMBER: _ClassVar[int]
    CROWDED_DRAG_RATIO_FIELD_NUMBER: _ClassVar[int]
    EDGE_DRAG_RATIO_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    half_area_um2: float
    area_hill: float
    crowded_drag_ratio: float
    edge_drag_ratio: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, half_area_um2: _Optional[float] = ..., area_hill: _Optional[float] = ..., crowded_drag_ratio: _Optional[float] = ..., edge_drag_ratio: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class BasalFibers(_message.Message):
    __slots__ = ("half_area_um2", "area_hill", "basal_fraction", "polar_fraction", "aligned_fraction", "yaml_fields")
    HALF_AREA_UM2_FIELD_NUMBER: _ClassVar[int]
    AREA_HILL_FIELD_NUMBER: _ClassVar[int]
    BASAL_FRACTION_FIELD_NUMBER: _ClassVar[int]
    POLAR_FRACTION_FIELD_NUMBER: _ClassVar[int]
    ALIGNED_FRACTION_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    half_area_um2: float
    area_hill: float
    basal_fraction: float
    polar_fraction: float
    aligned_fraction: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, half_area_um2: _Optional[float] = ..., area_hill: _Optional[float] = ..., basal_fraction: _Optional[float] = ..., polar_fraction: _Optional[float] = ..., aligned_fraction: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class Domain(_message.Message):
    __slots__ = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max", "dx", "dy", "dz", "use_2D", "yaml_fields")
    X_MIN_FIELD_NUMBER: _ClassVar[int]
    X_MAX_FIELD_NUMBER: _ClassVar[int]
    Y_MIN_FIELD_NUMBER: _ClassVar[int]
    Y_MAX_FIELD_NUMBER: _ClassVar[int]
    Z_MIN_FIELD_NUMBER: _ClassVar[int]
    Z_MAX_FIELD_NUMBER: _ClassVar[int]
    DX_FIELD_NUMBER: _ClassVar[int]
    DY_FIELD_NUMBER: _ClassVar[int]
    DZ_FIELD_NUMBER: _ClassVar[int]
    USE_2D_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_min: float
    z_max: float
    dx: float
    dy: float
    dz: float
    use_2D: bool
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, x_min: _Optional[float] = ..., x_max: _Optional[float] = ..., y_min: _Optional[float] = ..., y_max: _Optional[float] = ..., z_min: _Optional[float] = ..., z_max: _Optional[float] = ..., dx: _Optional[float] = ..., dy: _Optional[float] = ..., dz: _Optional[float] = ..., use_2D: _Optional[bool] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class Overall(_message.Message):
    __slots__ = ("max_time", "dt_diffusion", "dt_mechanics", "dt_phenotype", "time_units", "space_units", "yaml_fields")
    MAX_TIME_FIELD_NUMBER: _ClassVar[int]
    DT_DIFFUSION_FIELD_NUMBER: _ClassVar[int]
    DT_MECHANICS_FIELD_NUMBER: _ClassVar[int]
    DT_PHENOTYPE_FIELD_NUMBER: _ClassVar[int]
    TIME_UNITS_FIELD_NUMBER: _ClassVar[int]
    SPACE_UNITS_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    max_time: float
    dt_diffusion: float
    dt_mechanics: float
    dt_phenotype: float
    time_units: str
    space_units: str
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, max_time: _Optional[float] = ..., dt_diffusion: _Optional[float] = ..., dt_mechanics: _Optional[float] = ..., dt_phenotype: _Optional[float] = ..., time_units: _Optional[str] = ..., space_units: _Optional[str] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class Options(_message.Message):
    __slots__ = ("legacy_random_points_on_sphere_in_divide", "disable_automated_spring_adhesions", "virtual_wall_at_domain_edge", "gpu_mechanics_bin_width", "gpu_spring_degree", "gpu_mechanics_work", "random_seed", "yaml_fields")
    LEGACY_RANDOM_POINTS_ON_SPHERE_IN_DIVIDE_FIELD_NUMBER: _ClassVar[int]
    DISABLE_AUTOMATED_SPRING_ADHESIONS_FIELD_NUMBER: _ClassVar[int]
    VIRTUAL_WALL_AT_DOMAIN_EDGE_FIELD_NUMBER: _ClassVar[int]
    GPU_MECHANICS_BIN_WIDTH_FIELD_NUMBER: _ClassVar[int]
    GPU_SPRING_DEGREE_FIELD_NUMBER: _ClassVar[int]
    GPU_MECHANICS_WORK_FIELD_NUMBER: _ClassVar[int]
    RANDOM_SEED_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    legacy_random_points_on_sphere_in_divide: bool
    disable_automated_spring_adhesions: bool
    virtual_wall_at_domain_edge: bool
    gpu_mechanics_bin_width: int
    gpu_spring_degree: int
    gpu_mechanics_work: str
    random_seed: _options_pb2.YamlValue
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, legacy_random_points_on_sphere_in_divide: _Optional[bool] = ..., disable_automated_spring_adhesions: _Optional[bool] = ..., virtual_wall_at_domain_edge: _Optional[bool] = ..., gpu_mechanics_bin_width: _Optional[int] = ..., gpu_spring_degree: _Optional[int] = ..., gpu_mechanics_work: _Optional[str] = ..., random_seed: _Optional[_Union[_options_pb2.YamlValue, _Mapping[_Any, _Any]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class Save(_message.Message):
    __slots__ = ("folder", "full_data", "SVG", "legacy_data", "yaml_fields")
    FOLDER_FIELD_NUMBER: _ClassVar[int]
    FULL_DATA_FIELD_NUMBER: _ClassVar[int]
    SVG_FIELD_NUMBER: _ClassVar[int]
    LEGACY_DATA_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    folder: str
    full_data: FullData
    SVG: _options_pb2.YamlObject
    legacy_data: _options_pb2.YamlObject
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, folder: _Optional[str] = ..., full_data: _Optional[_Union[FullData, _Mapping[_Any, _Any]]] = ..., SVG: _Optional[_Union[_options_pb2.YamlObject, _Mapping[_Any, _Any]]] = ..., legacy_data: _Optional[_Union[_options_pb2.YamlObject, _Mapping[_Any, _Any]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class FullData(_message.Message):
    __slots__ = ("enable", "interval", "flux_columns", "lineage_columns", "yaml_fields")
    ENABLE_FIELD_NUMBER: _ClassVar[int]
    INTERVAL_FIELD_NUMBER: _ClassVar[int]
    FLUX_COLUMNS_FIELD_NUMBER: _ClassVar[int]
    LINEAGE_COLUMNS_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    enable: bool
    interval: float
    flux_columns: _options_pb2.StringList
    lineage_columns: _options_pb2.StringList
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, enable: _Optional[bool] = ..., interval: _Optional[float] = ..., flux_columns: _Optional[_Union[_options_pb2.StringList, _Mapping[_Any, _Any]]] = ..., lineage_columns: _Optional[_Union[_options_pb2.StringList, _Mapping[_Any, _Any]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class Microenvironment(_message.Message):
    __slots__ = ("substrates", "options", "yaml_fields")
    SUBSTRATES_FIELD_NUMBER: _ClassVar[int]
    OPTIONS_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    substrates: _containers.RepeatedCompositeFieldContainer[Substrate]
    options: FieldOptions
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, substrates: _Optional[_Iterable[_Union[Substrate, _Mapping[_Any, _Any]]]] = ..., options: _Optional[_Union[FieldOptions, _Mapping[_Any, _Any]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class Substrate(_message.Message):
    __slots__ = ("name", "units", "ID", "initial_condition", "physical_parameter_set", "Dirichlet_boundary_condition", "Dirichlet_options", "yaml_fields")
    NAME_FIELD_NUMBER: _ClassVar[int]
    UNITS_FIELD_NUMBER: _ClassVar[int]
    ID_FIELD_NUMBER: _ClassVar[int]
    INITIAL_CONDITION_FIELD_NUMBER: _ClassVar[int]
    PHYSICAL_PARAMETER_SET_FIELD_NUMBER: _ClassVar[int]
    DIRICHLET_BOUNDARY_CONDITION_FIELD_NUMBER: _ClassVar[int]
    DIRICHLET_OPTIONS_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    name: str
    units: str
    ID: int
    initial_condition: float
    physical_parameter_set: Physical
    Dirichlet_boundary_condition: FixedBoundary
    Dirichlet_options: _containers.RepeatedCompositeFieldContainer[FixedBoundary]
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, name: _Optional[str] = ..., units: _Optional[str] = ..., ID: _Optional[int] = ..., initial_condition: _Optional[float] = ..., physical_parameter_set: _Optional[_Union[Physical, _Mapping[_Any, _Any]]] = ..., Dirichlet_boundary_condition: _Optional[_Union[FixedBoundary, _Mapping[_Any, _Any]]] = ..., Dirichlet_options: _Optional[_Iterable[_Union[FixedBoundary, _Mapping[_Any, _Any]]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class Physical(_message.Message):
    __slots__ = ("diffusion_coefficient", "decay_rate", "yaml_fields")
    DIFFUSION_COEFFICIENT_FIELD_NUMBER: _ClassVar[int]
    DECAY_RATE_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    diffusion_coefficient: float
    decay_rate: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, diffusion_coefficient: _Optional[float] = ..., decay_rate: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class FixedBoundary(_message.Message):
    __slots__ = ("ID", "enabled", "value", "yaml_fields")
    ID_FIELD_NUMBER: _ClassVar[int]
    ENABLED_FIELD_NUMBER: _ClassVar[int]
    VALUE_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    ID: str
    enabled: bool
    value: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, ID: _Optional[str] = ..., enabled: _Optional[bool] = ..., value: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class FieldOptions(_message.Message):
    __slots__ = ("calculate_gradients", "track_internalized_substrates_in_each_agent", "initial_condition", "dirichlet_nodes", "yaml_fields")
    CALCULATE_GRADIENTS_FIELD_NUMBER: _ClassVar[int]
    TRACK_INTERNALIZED_SUBSTRATES_IN_EACH_AGENT_FIELD_NUMBER: _ClassVar[int]
    INITIAL_CONDITION_FIELD_NUMBER: _ClassVar[int]
    DIRICHLET_NODES_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    calculate_gradients: bool
    track_internalized_substrates_in_each_agent: bool
    initial_condition: ExternalInput
    dirichlet_nodes: _options_pb2.YamlObject
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, calculate_gradients: _Optional[bool] = ..., track_internalized_substrates_in_each_agent: _Optional[bool] = ..., initial_condition: _Optional[_Union[ExternalInput, _Mapping[_Any, _Any]]] = ..., dirichlet_nodes: _Optional[_Union[_options_pb2.YamlObject, _Mapping[_Any, _Any]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class ExternalInput(_message.Message):
    __slots__ = ("type", "folder", "filename", "enabled", "yaml_fields")
    TYPE_FIELD_NUMBER: _ClassVar[int]
    FOLDER_FIELD_NUMBER: _ClassVar[int]
    FILENAME_FIELD_NUMBER: _ClassVar[int]
    ENABLED_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    type: str
    folder: str
    filename: str
    enabled: bool
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, type: _Optional[str] = ..., folder: _Optional[str] = ..., filename: _Optional[str] = ..., enabled: _Optional[bool] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class MediumEvent(_message.Message):
    __slots__ = ("time", "fraction", "concentration", "substrate", "action", "yaml_fields")
    TIME_FIELD_NUMBER: _ClassVar[int]
    FRACTION_FIELD_NUMBER: _ClassVar[int]
    CONCENTRATION_FIELD_NUMBER: _ClassVar[int]
    SUBSTRATE_FIELD_NUMBER: _ClassVar[int]
    ACTION_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    time: float
    fraction: float
    concentration: float
    substrate: str
    action: str
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, time: _Optional[float] = ..., fraction: _Optional[float] = ..., concentration: _Optional[float] = ..., substrate: _Optional[str] = ..., action: _Optional[str] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class BoundaryEvent(_message.Message):
    __slots__ = ("time", "concentration", "substrate", "face", "yaml_fields")
    TIME_FIELD_NUMBER: _ClassVar[int]
    CONCENTRATION_FIELD_NUMBER: _ClassVar[int]
    SUBSTRATE_FIELD_NUMBER: _ClassVar[int]
    FACE_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    time: float
    concentration: float
    substrate: str
    face: str
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, time: _Optional[float] = ..., concentration: _Optional[float] = ..., substrate: _Optional[str] = ..., face: _Optional[str] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class Ruleset(_message.Message):
    __slots__ = ("version", "protocol", "format", "folder", "filename", "csv_data", "enabled", "yaml_fields")
    VERSION_FIELD_NUMBER: _ClassVar[int]
    PROTOCOL_FIELD_NUMBER: _ClassVar[int]
    FORMAT_FIELD_NUMBER: _ClassVar[int]
    FOLDER_FIELD_NUMBER: _ClassVar[int]
    FILENAME_FIELD_NUMBER: _ClassVar[int]
    CSV_DATA_FIELD_NUMBER: _ClassVar[int]
    ENABLED_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    version: float
    protocol: str
    format: str
    folder: str
    filename: str
    csv_data: str
    enabled: bool
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, version: _Optional[float] = ..., protocol: _Optional[str] = ..., format: _Optional[str] = ..., folder: _Optional[str] = ..., filename: _Optional[str] = ..., csv_data: _Optional[str] = ..., enabled: _Optional[bool] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...
