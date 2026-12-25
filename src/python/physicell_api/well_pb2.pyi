from physicell_api import options_pb2 as _options_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import Any as _Any, ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class ContactGuidance(_message.Message):
    __slots__ = ("strength", "yaml_fields")
    STRENGTH_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    strength: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, strength: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class CellSpreading(_message.Message):
    __slots__ = ("initial_area_um2", "target_area_um2", "relaxation_min", "minimum_height_um", "maximum_height_um", "division", "detachment", "traction", "yaml_fields")
    class Division(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
        __slots__ = ()
        DIVISION_UNSPECIFIED: _ClassVar[CellSpreading.Division]
        DIVISION_ROUND: _ClassVar[CellSpreading.Division]
        DIVISION_SPLIT: _ClassVar[CellSpreading.Division]
    DIVISION_UNSPECIFIED: CellSpreading.Division
    DIVISION_ROUND: CellSpreading.Division
    DIVISION_SPLIT: CellSpreading.Division
    class Detachment(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
        __slots__ = ()
        DETACHMENT_UNSPECIFIED: _ClassVar[CellSpreading.Detachment]
        DETACHMENT_ROUND: _ClassVar[CellSpreading.Detachment]
        DETACHMENT_RELAX: _ClassVar[CellSpreading.Detachment]
    DETACHMENT_UNSPECIFIED: CellSpreading.Detachment
    DETACHMENT_ROUND: CellSpreading.Detachment
    DETACHMENT_RELAX: CellSpreading.Detachment
    INITIAL_AREA_UM2_FIELD_NUMBER: _ClassVar[int]
    TARGET_AREA_UM2_FIELD_NUMBER: _ClassVar[int]
    RELAXATION_MIN_FIELD_NUMBER: _ClassVar[int]
    MINIMUM_HEIGHT_UM_FIELD_NUMBER: _ClassVar[int]
    MAXIMUM_HEIGHT_UM_FIELD_NUMBER: _ClassVar[int]
    DIVISION_FIELD_NUMBER: _ClassVar[int]
    DETACHMENT_FIELD_NUMBER: _ClassVar[int]
    TRACTION_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    initial_area_um2: float
    target_area_um2: float
    relaxation_min: float
    minimum_height_um: float
    maximum_height_um: float
    division: CellSpreading.Division
    detachment: CellSpreading.Detachment
    traction: BasalTraction
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, initial_area_um2: _Optional[float] = ..., target_area_um2: _Optional[float] = ..., relaxation_min: _Optional[float] = ..., minimum_height_um: _Optional[float] = ..., maximum_height_um: _Optional[float] = ..., division: _Optional[_Union[CellSpreading.Division, str]] = ..., detachment: _Optional[_Union[CellSpreading.Detachment, str]] = ..., traction: _Optional[_Union[BasalTraction, _Mapping[_Any, _Any]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class BasalTraction(_message.Message):
    __slots__ = ("cell_modulus_kPa", "contractile_strain", "ligand_half_per_um2", "relaxation_min", "initial_pN", "yaml_fields")
    CELL_MODULUS_KPA_FIELD_NUMBER: _ClassVar[int]
    CONTRACTILE_STRAIN_FIELD_NUMBER: _ClassVar[int]
    LIGAND_HALF_PER_UM2_FIELD_NUMBER: _ClassVar[int]
    RELAXATION_MIN_FIELD_NUMBER: _ClassVar[int]
    INITIAL_PN_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    cell_modulus_kPa: float
    contractile_strain: float
    ligand_half_per_um2: float
    relaxation_min: float
    initial_pN: _options_pb2.YamlValue
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, cell_modulus_kPa: _Optional[float] = ..., contractile_strain: _Optional[float] = ..., ligand_half_per_um2: _Optional[float] = ..., relaxation_min: _Optional[float] = ..., initial_pN: _Optional[_Union[_options_pb2.YamlValue, _Mapping[_Any, _Any]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class PlateAttachment(_message.Message):
    __slots__ = ("initial_gap_um", "initially_attached", "settling_um_per_min", "attachment_per_min", "detachment_per_min", "division", "death", "vertical_mobility", "extrusion", "yaml_fields")
    class Division(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
        __slots__ = ()
        DIVISION_UNSPECIFIED: _ClassVar[PlateAttachment.Division]
        DIVISION_INHERIT: _ClassVar[PlateAttachment.Division]
        DIVISION_RELEASE: _ClassVar[PlateAttachment.Division]
    DIVISION_UNSPECIFIED: PlateAttachment.Division
    DIVISION_INHERIT: PlateAttachment.Division
    DIVISION_RELEASE: PlateAttachment.Division
    class Death(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
        __slots__ = ()
        DEATH_UNSPECIFIED: _ClassVar[PlateAttachment.Death]
        DEATH_RETAIN: _ClassVar[PlateAttachment.Death]
        DEATH_RELEASE: _ClassVar[PlateAttachment.Death]
    DEATH_UNSPECIFIED: PlateAttachment.Death
    DEATH_RETAIN: PlateAttachment.Death
    DEATH_RELEASE: PlateAttachment.Death
    INITIAL_GAP_UM_FIELD_NUMBER: _ClassVar[int]
    INITIALLY_ATTACHED_FIELD_NUMBER: _ClassVar[int]
    SETTLING_UM_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    ATTACHMENT_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    DETACHMENT_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    DIVISION_FIELD_NUMBER: _ClassVar[int]
    DEATH_FIELD_NUMBER: _ClassVar[int]
    VERTICAL_MOBILITY_FIELD_NUMBER: _ClassVar[int]
    EXTRUSION_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    initial_gap_um: float
    initially_attached: bool
    settling_um_per_min: float
    attachment_per_min: float
    detachment_per_min: float
    division: PlateAttachment.Division
    death: PlateAttachment.Death
    vertical_mobility: float
    extrusion: LiveExtrusion
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, initial_gap_um: _Optional[float] = ..., initially_attached: _Optional[bool] = ..., settling_um_per_min: _Optional[float] = ..., attachment_per_min: _Optional[float] = ..., detachment_per_min: _Optional[float] = ..., division: _Optional[_Union[PlateAttachment.Division, str]] = ..., death: _Optional[_Union[PlateAttachment.Death, str]] = ..., vertical_mobility: _Optional[float] = ..., extrusion: _Optional[_Union[LiveExtrusion, _Mapping[_Any, _Any]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class LiveExtrusion(_message.Message):
    __slots__ = ("initiation_per_min", "pressure_half", "hill", "stroke_um", "speed_um_per_min", "yaml_fields")
    INITIATION_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    PRESSURE_HALF_FIELD_NUMBER: _ClassVar[int]
    HILL_FIELD_NUMBER: _ClassVar[int]
    STROKE_UM_FIELD_NUMBER: _ClassVar[int]
    SPEED_UM_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    initiation_per_min: float
    pressure_half: float
    hill: float
    stroke_um: float
    speed_um_per_min: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, initiation_per_min: _Optional[float] = ..., pressure_half: _Optional[float] = ..., hill: _Optional[float] = ..., stroke_um: _Optional[float] = ..., speed_um_per_min: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class WellFluid(_message.Message):
    __slots__ = ("initial_ml", "events", "layers", "surface_gases", "circulation", "geometry", "chemistry", "yaml_fields")
    INITIAL_ML_FIELD_NUMBER: _ClassVar[int]
    EVENTS_FIELD_NUMBER: _ClassVar[int]
    LAYERS_FIELD_NUMBER: _ClassVar[int]
    SURFACE_GASES_FIELD_NUMBER: _ClassVar[int]
    CIRCULATION_FIELD_NUMBER: _ClassVar[int]
    GEOMETRY_FIELD_NUMBER: _ClassVar[int]
    CHEMISTRY_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    initial_ml: float
    events: _containers.RepeatedCompositeFieldContainer[LiquidEvent]
    layers: int
    surface_gases: _containers.RepeatedCompositeFieldContainer[SurfaceGas]
    circulation: _containers.RepeatedCompositeFieldContainer[LiquidFlow]
    geometry: WellGeometry
    chemistry: ExtracellularChemistry
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, initial_ml: _Optional[float] = ..., events: _Optional[_Iterable[_Union[LiquidEvent, _Mapping[_Any, _Any]]]] = ..., layers: _Optional[int] = ..., surface_gases: _Optional[_Iterable[_Union[SurfaceGas, _Mapping[_Any, _Any]]]] = ..., circulation: _Optional[_Iterable[_Union[LiquidFlow, _Mapping[_Any, _Any]]]] = ..., geometry: _Optional[_Union[WellGeometry, _Mapping[_Any, _Any]]] = ..., chemistry: _Optional[_Union[ExtracellularChemistry, _Mapping[_Any, _Any]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class LiquidEvent(_message.Message):
    __slots__ = ("time", "withdraw_ml", "evaporate_ml", "add_ml", "fresh_mM", "return_sample", "duration_min", "withdrawal_mask", "addition_mask", "evaporation_mask", "yaml_fields")
    class FreshMMEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: float
        def __init__(self, key: _Optional[str] = ..., value: _Optional[float] = ...) -> None: ...
    TIME_FIELD_NUMBER: _ClassVar[int]
    WITHDRAW_ML_FIELD_NUMBER: _ClassVar[int]
    EVAPORATE_ML_FIELD_NUMBER: _ClassVar[int]
    ADD_ML_FIELD_NUMBER: _ClassVar[int]
    FRESH_MM_FIELD_NUMBER: _ClassVar[int]
    RETURN_SAMPLE_FIELD_NUMBER: _ClassVar[int]
    DURATION_MIN_FIELD_NUMBER: _ClassVar[int]
    WITHDRAWAL_MASK_FIELD_NUMBER: _ClassVar[int]
    ADDITION_MASK_FIELD_NUMBER: _ClassVar[int]
    EVAPORATION_MASK_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    time: float
    withdraw_ml: float
    evaporate_ml: float
    add_ml: float
    fresh_mM: _containers.ScalarMap[str, float]
    return_sample: bool
    duration_min: float
    withdrawal_mask: _containers.RepeatedScalarFieldContainer[float]
    addition_mask: _containers.RepeatedScalarFieldContainer[float]
    evaporation_mask: _containers.RepeatedScalarFieldContainer[float]
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, time: _Optional[float] = ..., withdraw_ml: _Optional[float] = ..., evaporate_ml: _Optional[float] = ..., add_ml: _Optional[float] = ..., fresh_mM: _Optional[_Mapping[str, float]] = ..., return_sample: _Optional[bool] = ..., duration_min: _Optional[float] = ..., withdrawal_mask: _Optional[_Iterable[float]] = ..., addition_mask: _Optional[_Iterable[float]] = ..., evaporation_mask: _Optional[_Iterable[float]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class SurfaceGas(_message.Message):
    __slots__ = ("substrate", "equilibrium_mM", "velocity_um_per_min", "yaml_fields")
    SUBSTRATE_FIELD_NUMBER: _ClassVar[int]
    EQUILIBRIUM_MM_FIELD_NUMBER: _ClassVar[int]
    VELOCITY_UM_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    substrate: str
    equilibrium_mM: float
    velocity_um_per_min: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, substrate: _Optional[str] = ..., equilibrium_mM: _Optional[float] = ..., velocity_um_per_min: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class LiquidFlow(_message.Message):
    __slots__ = ("from_voxel", "to_voxel", "flux_um3_per_min", "yaml_fields")
    FROM_VOXEL_FIELD_NUMBER: _ClassVar[int]
    TO_VOXEL_FIELD_NUMBER: _ClassVar[int]
    FLUX_UM3_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    from_voxel: int
    to_voxel: int
    flux_um3_per_min: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, from_voxel: _Optional[int] = ..., to_voxel: _Optional[int] = ..., flux_um3_per_min: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class WellGeometry(_message.Message):
    __slots__ = ("shape", "center_um", "radius_um", "depths_um", "yaml_fields")
    SHAPE_FIELD_NUMBER: _ClassVar[int]
    CENTER_UM_FIELD_NUMBER: _ClassVar[int]
    RADIUS_UM_FIELD_NUMBER: _ClassVar[int]
    DEPTHS_UM_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    shape: str
    center_um: _containers.RepeatedScalarFieldContainer[float]
    radius_um: float
    depths_um: _containers.RepeatedScalarFieldContainer[float]
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, shape: _Optional[str] = ..., center_um: _Optional[_Iterable[float]] = ..., radius_um: _Optional[float] = ..., depths_um: _Optional[_Iterable[float]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class ExtracellularChemistry(_message.Message):
    __slots__ = ("substeps", "inventories", "binding", "adsorption", "conversions", "yaml_fields")
    class InventoriesEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: _options_pb2.NumberMap
        def __init__(self, key: _Optional[str] = ..., value: _Optional[_Union[_options_pb2.NumberMap, _Mapping[_Any, _Any]]] = ...) -> None: ...
    SUBSTEPS_FIELD_NUMBER: _ClassVar[int]
    INVENTORIES_FIELD_NUMBER: _ClassVar[int]
    BINDING_FIELD_NUMBER: _ClassVar[int]
    ADSORPTION_FIELD_NUMBER: _ClassVar[int]
    CONVERSIONS_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    substeps: int
    inventories: _containers.MessageMap[str, _options_pb2.NumberMap]
    binding: _containers.RepeatedCompositeFieldContainer[MobileBinding]
    adsorption: _containers.RepeatedCompositeFieldContainer[SurfaceBinding]
    conversions: _containers.RepeatedCompositeFieldContainer[ExtracellularConversion]
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, substeps: _Optional[int] = ..., inventories: _Optional[_Mapping[str, _options_pb2.NumberMap]] = ..., binding: _Optional[_Iterable[_Union[MobileBinding, _Mapping[_Any, _Any]]]] = ..., adsorption: _Optional[_Iterable[_Union[SurfaceBinding, _Mapping[_Any, _Any]]]] = ..., conversions: _Optional[_Iterable[_Union[ExtracellularConversion, _Mapping[_Any, _Any]]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class MobileBinding(_message.Message):
    __slots__ = ("name", "solute", "partner", "complex", "association_per_mM_min", "dissociation_per_min", "yaml_fields")
    NAME_FIELD_NUMBER: _ClassVar[int]
    SOLUTE_FIELD_NUMBER: _ClassVar[int]
    PARTNER_FIELD_NUMBER: _ClassVar[int]
    COMPLEX_FIELD_NUMBER: _ClassVar[int]
    ASSOCIATION_PER_MM_MIN_FIELD_NUMBER: _ClassVar[int]
    DISSOCIATION_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    name: str
    solute: str
    partner: str
    complex: str
    association_per_mM_min: float
    dissociation_per_min: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, name: _Optional[str] = ..., solute: _Optional[str] = ..., partner: _Optional[str] = ..., complex: _Optional[str] = ..., association_per_mM_min: _Optional[float] = ..., dissociation_per_min: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class SurfaceBinding(_message.Message):
    __slots__ = ("name", "solute", "initial_occupancy", "association_per_mM_min", "dissociation_per_min", "loss_per_min", "capacity_fmol", "capacity_fmol_per_um2", "site_weights", "yaml_fields")
    NAME_FIELD_NUMBER: _ClassVar[int]
    SOLUTE_FIELD_NUMBER: _ClassVar[int]
    INITIAL_OCCUPANCY_FIELD_NUMBER: _ClassVar[int]
    ASSOCIATION_PER_MM_MIN_FIELD_NUMBER: _ClassVar[int]
    DISSOCIATION_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    LOSS_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    CAPACITY_FMOL_FIELD_NUMBER: _ClassVar[int]
    CAPACITY_FMOL_PER_UM2_FIELD_NUMBER: _ClassVar[int]
    SITE_WEIGHTS_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    name: str
    solute: str
    initial_occupancy: float
    association_per_mM_min: float
    dissociation_per_min: float
    loss_per_min: float
    capacity_fmol: float
    capacity_fmol_per_um2: float
    site_weights: _containers.RepeatedScalarFieldContainer[float]
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, name: _Optional[str] = ..., solute: _Optional[str] = ..., initial_occupancy: _Optional[float] = ..., association_per_mM_min: _Optional[float] = ..., dissociation_per_min: _Optional[float] = ..., loss_per_min: _Optional[float] = ..., capacity_fmol: _Optional[float] = ..., capacity_fmol_per_um2: _Optional[float] = ..., site_weights: _Optional[_Iterable[float]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class ExtracellularConversion(_message.Message):
    __slots__ = ("name", "reactant", "products", "rate_per_min", "yaml_fields")
    class ProductsEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: float
        def __init__(self, key: _Optional[str] = ..., value: _Optional[float] = ...) -> None: ...
    NAME_FIELD_NUMBER: _ClassVar[int]
    REACTANT_FIELD_NUMBER: _ClassVar[int]
    PRODUCTS_FIELD_NUMBER: _ClassVar[int]
    RATE_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    name: str
    reactant: str
    products: _containers.ScalarMap[str, float]
    rate_per_min: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, name: _Optional[str] = ..., reactant: _Optional[str] = ..., products: _Optional[_Mapping[str, float]] = ..., rate_per_min: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class BufferModel(_message.Message):
    __slots__ = ("acid_field", "initial_ph", "water_p_kw", "components", "share_voxel_response", "yaml_fields")
    ACID_FIELD_FIELD_NUMBER: _ClassVar[int]
    INITIAL_PH_FIELD_NUMBER: _ClassVar[int]
    WATER_P_KW_FIELD_NUMBER: _ClassVar[int]
    COMPONENTS_FIELD_NUMBER: _ClassVar[int]
    SHARE_VOXEL_RESPONSE_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    acid_field: str
    initial_ph: float
    water_p_kw: float
    components: _containers.RepeatedCompositeFieldContainer[BufferComponent]
    share_voxel_response: bool
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, acid_field: _Optional[str] = ..., initial_ph: _Optional[float] = ..., water_p_kw: _Optional[float] = ..., components: _Optional[_Iterable[_Union[BufferComponent, _Mapping[_Any, _Any]]]] = ..., share_voxel_response: _Optional[bool] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class BufferComponent(_message.Message):
    __slots__ = ("name", "pka", "kind", "total_mM", "co2_mM", "yaml_fields")
    class Kind(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
        __slots__ = ()
        KIND_UNSPECIFIED: _ClassVar[BufferComponent.Kind]
        KIND_CLOSED: _ClassVar[BufferComponent.Kind]
        KIND_OPEN_CO2: _ClassVar[BufferComponent.Kind]
    KIND_UNSPECIFIED: BufferComponent.Kind
    KIND_CLOSED: BufferComponent.Kind
    KIND_OPEN_CO2: BufferComponent.Kind
    NAME_FIELD_NUMBER: _ClassVar[int]
    PKA_FIELD_NUMBER: _ClassVar[int]
    KIND_FIELD_NUMBER: _ClassVar[int]
    TOTAL_MM_FIELD_NUMBER: _ClassVar[int]
    CO2_MM_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    name: str
    pka: float
    kind: BufferComponent.Kind
    total_mM: float
    co2_mM: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, name: _Optional[str] = ..., pka: _Optional[float] = ..., kind: _Optional[_Union[BufferComponent.Kind, str]] = ..., total_mM: _Optional[float] = ..., co2_mM: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class FiberMatrix(_message.Message):
    __slots__ = ("geometry", "yaml_fields")
    GEOMETRY_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    geometry: str
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, geometry: _Optional[str] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class PerfusedVessels(_message.Message):
    __slots__ = ("geometry", "exchange", "yaml_fields")
    GEOMETRY_FIELD_NUMBER: _ClassVar[int]
    EXCHANGE_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    geometry: str
    exchange: _containers.RepeatedCompositeFieldContainer[VesselExchange]
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, geometry: _Optional[str] = ..., exchange: _Optional[_Iterable[_Union[VesselExchange, _Mapping[_Any, _Any]]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class VesselExchange(_message.Message):
    __slots__ = ("substrate", "blood_concentration", "permeability", "yaml_fields")
    SUBSTRATE_FIELD_NUMBER: _ClassVar[int]
    BLOOD_CONCENTRATION_FIELD_NUMBER: _ClassVar[int]
    PERMEABILITY_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    substrate: str
    blood_concentration: float
    permeability: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, substrate: _Optional[str] = ..., blood_concentration: _Optional[float] = ..., permeability: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class CoatingDisk(_message.Message):
    __slots__ = ("center_x_um", "center_y_um", "radius_um", "exterior_fraction", "yaml_fields")
    CENTER_X_UM_FIELD_NUMBER: _ClassVar[int]
    CENTER_Y_UM_FIELD_NUMBER: _ClassVar[int]
    RADIUS_UM_FIELD_NUMBER: _ClassVar[int]
    EXTERIOR_FRACTION_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    center_x_um: float
    center_y_um: float
    radius_um: float
    exterior_fraction: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, center_x_um: _Optional[float] = ..., center_y_um: _Optional[float] = ..., radius_um: _Optional[float] = ..., exterior_fraction: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class PlateSurface(_message.Message):
    __slots__ = ("stiffness_kPa", "ligand_sites_per_um2", "coating_disk", "yaml_fields")
    STIFFNESS_KPA_FIELD_NUMBER: _ClassVar[int]
    LIGAND_SITES_PER_UM2_FIELD_NUMBER: _ClassVar[int]
    COATING_DISK_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    stiffness_kPa: float
    ligand_sites_per_um2: float
    coating_disk: CoatingDisk
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, stiffness_kPa: _Optional[float] = ..., ligand_sites_per_um2: _Optional[float] = ..., coating_disk: _Optional[_Union[CoatingDisk, _Mapping[_Any, _Any]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class PlateWash(_message.Message):
    __slots__ = ("time", "remove_suspended", "remove_unbound", "remove_attached", "yaml_fields")
    TIME_FIELD_NUMBER: _ClassVar[int]
    REMOVE_SUSPENDED_FIELD_NUMBER: _ClassVar[int]
    REMOVE_UNBOUND_FIELD_NUMBER: _ClassVar[int]
    REMOVE_ATTACHED_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    time: float
    remove_suspended: float
    remove_unbound: float
    remove_attached: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, time: _Optional[float] = ..., remove_suspended: _Optional[float] = ..., remove_unbound: _Optional[float] = ..., remove_attached: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...
