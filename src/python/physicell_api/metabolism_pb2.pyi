from physicell_api import options_pb2 as _options_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import Any as _Any, ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class MichaelisMentenList(_message.Message):
    __slots__ = ("values",)
    VALUES_FIELD_NUMBER: _ClassVar[int]
    values: _containers.RepeatedCompositeFieldContainer[MichaelisMenten]
    def __init__(self, values: _Optional[_Iterable[_Union[MichaelisMenten, _Mapping[_Any, _Any]]]] = ...) -> None: ...

class Metabolism(_message.Message):
    __slots__ = ("uptake", "membrane", "glycolysis", "conversions", "atp", "biosynthesis", "oxidation", "carbon_entry", "share_voxel_response", "support_footprint", "yaml_fields")
    UPTAKE_FIELD_NUMBER: _ClassVar[int]
    MEMBRANE_FIELD_NUMBER: _ClassVar[int]
    GLYCOLYSIS_FIELD_NUMBER: _ClassVar[int]
    CONVERSIONS_FIELD_NUMBER: _ClassVar[int]
    ATP_FIELD_NUMBER: _ClassVar[int]
    BIOSYNTHESIS_FIELD_NUMBER: _ClassVar[int]
    OXIDATION_FIELD_NUMBER: _ClassVar[int]
    CARBON_ENTRY_FIELD_NUMBER: _ClassVar[int]
    SHARE_VOXEL_RESPONSE_FIELD_NUMBER: _ClassVar[int]
    SUPPORT_FOOTPRINT_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    uptake: MichaelisMentenList
    membrane: _containers.RepeatedCompositeFieldContainer[MembraneExchange]
    glycolysis: Glycolysis
    conversions: _containers.RepeatedCompositeFieldContainer[Conversion]
    atp: ATPAccounting
    biosynthesis: Biosynthesis
    oxidation: Oxidation
    carbon_entry: CarbonEntry
    share_voxel_response: bool
    support_footprint: bool
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, uptake: _Optional[_Union[MichaelisMentenList, _Mapping[_Any, _Any]]] = ..., membrane: _Optional[_Iterable[_Union[MembraneExchange, _Mapping[_Any, _Any]]]] = ..., glycolysis: _Optional[_Union[Glycolysis, _Mapping[_Any, _Any]]] = ..., conversions: _Optional[_Iterable[_Union[Conversion, _Mapping[_Any, _Any]]]] = ..., atp: _Optional[_Union[ATPAccounting, _Mapping[_Any, _Any]]] = ..., biosynthesis: _Optional[_Union[Biosynthesis, _Mapping[_Any, _Any]]] = ..., oxidation: _Optional[_Union[Oxidation, _Mapping[_Any, _Any]]] = ..., carbon_entry: _Optional[_Union[CarbonEntry, _Mapping[_Any, _Any]]] = ..., share_voxel_response: _Optional[bool] = ..., support_footprint: _Optional[bool] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class MichaelisMenten(_message.Message):
    __slots__ = ("substrate", "max_rate", "half_saturation", "hypoxic_uptake_factor", "yaml_fields")
    SUBSTRATE_FIELD_NUMBER: _ClassVar[int]
    MAX_RATE_FIELD_NUMBER: _ClassVar[int]
    HALF_SATURATION_FIELD_NUMBER: _ClassVar[int]
    HYPOXIC_UPTAKE_FACTOR_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    substrate: str
    max_rate: float
    half_saturation: float
    hypoxic_uptake_factor: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, substrate: _Optional[str] = ..., max_rate: _Optional[float] = ..., half_saturation: _Optional[float] = ..., hypoxic_uptake_factor: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class MembraneExchange(_message.Message):
    __slots__ = ("substrate", "kin", "kout", "initial_concentration", "lysis_release_fraction", "ingestion_transfer_fraction", "transport_only", "carrier", "carriers", "yaml_fields")
    class CarriersEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: ReversibleCarrier
        def __init__(self, key: _Optional[str] = ..., value: _Optional[_Union[ReversibleCarrier, _Mapping[_Any, _Any]]] = ...) -> None: ...
    SUBSTRATE_FIELD_NUMBER: _ClassVar[int]
    KIN_FIELD_NUMBER: _ClassVar[int]
    KOUT_FIELD_NUMBER: _ClassVar[int]
    INITIAL_CONCENTRATION_FIELD_NUMBER: _ClassVar[int]
    LYSIS_RELEASE_FRACTION_FIELD_NUMBER: _ClassVar[int]
    INGESTION_TRANSFER_FRACTION_FIELD_NUMBER: _ClassVar[int]
    TRANSPORT_ONLY_FIELD_NUMBER: _ClassVar[int]
    CARRIER_FIELD_NUMBER: _ClassVar[int]
    CARRIERS_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    substrate: str
    kin: float
    kout: float
    initial_concentration: float
    lysis_release_fraction: float
    ingestion_transfer_fraction: float
    transport_only: bool
    carrier: ReversibleCarrier
    carriers: _containers.MessageMap[str, ReversibleCarrier]
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, substrate: _Optional[str] = ..., kin: _Optional[float] = ..., kout: _Optional[float] = ..., initial_concentration: _Optional[float] = ..., lysis_release_fraction: _Optional[float] = ..., ingestion_transfer_fraction: _Optional[float] = ..., transport_only: _Optional[bool] = ..., carrier: _Optional[_Union[ReversibleCarrier, _Mapping[_Any, _Any]]] = ..., carriers: _Optional[_Mapping[str, ReversibleCarrier]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class ReversibleCarrier(_message.Message):
    __slots__ = ("capacity_fmol_per_min", "half_mM", "competitor", "competitor_half_mM", "yaml_fields")
    CAPACITY_FMOL_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    HALF_MM_FIELD_NUMBER: _ClassVar[int]
    COMPETITOR_FIELD_NUMBER: _ClassVar[int]
    COMPETITOR_HALF_MM_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    capacity_fmol_per_min: float
    half_mM: float
    competitor: str
    competitor_half_mM: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, capacity_fmol_per_min: _Optional[float] = ..., half_mM: _Optional[float] = ..., competitor: _Optional[str] = ..., competitor_half_mM: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class Glycolysis(_message.Message):
    __slots__ = ("glucose", "lactate", "lactate_per_glucose", "hypoxic_lactate_per_glucose", "acid", "acid_per_lactate", "yaml_fields")
    GLUCOSE_FIELD_NUMBER: _ClassVar[int]
    LACTATE_FIELD_NUMBER: _ClassVar[int]
    LACTATE_PER_GLUCOSE_FIELD_NUMBER: _ClassVar[int]
    HYPOXIC_LACTATE_PER_GLUCOSE_FIELD_NUMBER: _ClassVar[int]
    ACID_FIELD_NUMBER: _ClassVar[int]
    ACID_PER_LACTATE_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    glucose: str
    lactate: str
    lactate_per_glucose: float
    hypoxic_lactate_per_glucose: float
    acid: str
    acid_per_lactate: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, glucose: _Optional[str] = ..., lactate: _Optional[str] = ..., lactate_per_glucose: _Optional[float] = ..., hypoxic_lactate_per_glucose: _Optional[float] = ..., acid: _Optional[str] = ..., acid_per_lactate: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class Conversion(_message.Message):
    __slots__ = ("substrate", "product", "yield_per_uptake", "hypoxic_yield_per_uptake", "yaml_fields")
    SUBSTRATE_FIELD_NUMBER: _ClassVar[int]
    PRODUCT_FIELD_NUMBER: _ClassVar[int]
    YIELD_PER_UPTAKE_FIELD_NUMBER: _ClassVar[int]
    HYPOXIC_YIELD_PER_UPTAKE_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    substrate: str
    product: str
    yield_per_uptake: float
    hypoxic_yield_per_uptake: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, substrate: _Optional[str] = ..., product: _Optional[str] = ..., yield_per_uptake: _Optional[float] = ..., hypoxic_yield_per_uptake: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class ATPAccounting(_message.Message):
    __slots__ = ("oxygen", "lactate", "p_to_o2", "leak_weight", "atp_linked_fraction", "leak_fraction", "glycolytic_atp_per_lactate", "coupling", "yaml_fields")
    OXYGEN_FIELD_NUMBER: _ClassVar[int]
    LACTATE_FIELD_NUMBER: _ClassVar[int]
    P_TO_O2_FIELD_NUMBER: _ClassVar[int]
    LEAK_WEIGHT_FIELD_NUMBER: _ClassVar[int]
    ATP_LINKED_FRACTION_FIELD_NUMBER: _ClassVar[int]
    LEAK_FRACTION_FIELD_NUMBER: _ClassVar[int]
    GLYCOLYTIC_ATP_PER_LACTATE_FIELD_NUMBER: _ClassVar[int]
    COUPLING_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    oxygen: str
    lactate: str
    p_to_o2: float
    leak_weight: float
    atp_linked_fraction: float
    leak_fraction: float
    glycolytic_atp_per_lactate: float
    coupling: ATPCoupling
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, oxygen: _Optional[str] = ..., lactate: _Optional[str] = ..., p_to_o2: _Optional[float] = ..., leak_weight: _Optional[float] = ..., atp_linked_fraction: _Optional[float] = ..., leak_fraction: _Optional[float] = ..., glycolytic_atp_per_lactate: _Optional[float] = ..., coupling: _Optional[_Union[ATPCoupling, _Mapping[_Any, _Any]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class ATPCoupling(_message.Message):
    __slots__ = ("energy_pool", "spent_energy_pool", "maintenance_fmol_per_min", "reference_volume_um3", "max_recharges_per_carrier_per_min", "size_basis", "maintenance_memory_min", "yaml_fields")
    class SizeBasis(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
        __slots__ = ()
        SIZE_BASIS_UNSPECIFIED: _ClassVar[ATPCoupling.SizeBasis]
        SIZE_BASIS_TOTAL: _ClassVar[ATPCoupling.SizeBasis]
        SIZE_BASIS_SOLID: _ClassVar[ATPCoupling.SizeBasis]
    SIZE_BASIS_UNSPECIFIED: ATPCoupling.SizeBasis
    SIZE_BASIS_TOTAL: ATPCoupling.SizeBasis
    SIZE_BASIS_SOLID: ATPCoupling.SizeBasis
    ENERGY_POOL_FIELD_NUMBER: _ClassVar[int]
    SPENT_ENERGY_POOL_FIELD_NUMBER: _ClassVar[int]
    MAINTENANCE_FMOL_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    REFERENCE_VOLUME_UM3_FIELD_NUMBER: _ClassVar[int]
    MAX_RECHARGES_PER_CARRIER_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    SIZE_BASIS_FIELD_NUMBER: _ClassVar[int]
    MAINTENANCE_MEMORY_MIN_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    energy_pool: str
    spent_energy_pool: str
    maintenance_fmol_per_min: float
    reference_volume_um3: float
    max_recharges_per_carrier_per_min: float
    size_basis: ATPCoupling.SizeBasis
    maintenance_memory_min: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, energy_pool: _Optional[str] = ..., spent_energy_pool: _Optional[str] = ..., maintenance_fmol_per_min: _Optional[float] = ..., reference_volume_um3: _Optional[float] = ..., max_recharges_per_carrier_per_min: _Optional[float] = ..., size_basis: _Optional[_Union[ATPCoupling.SizeBasis, str]] = ..., maintenance_memory_min: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class Biosynthesis(_message.Message):
    __slots__ = ("stoichiometry", "maintenance", "requested_biomass_rate", "volume_per_biomass_fmol", "yaml_fields")
    STOICHIOMETRY_FIELD_NUMBER: _ClassVar[int]
    MAINTENANCE_FIELD_NUMBER: _ClassVar[int]
    REQUESTED_BIOMASS_RATE_FIELD_NUMBER: _ClassVar[int]
    VOLUME_PER_BIOMASS_FMOL_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    stoichiometry: _containers.RepeatedCompositeFieldContainer[BiomassStoichiometry]
    maintenance: _containers.RepeatedCompositeFieldContainer[MaintenanceDemand]
    requested_biomass_rate: float
    volume_per_biomass_fmol: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, stoichiometry: _Optional[_Iterable[_Union[BiomassStoichiometry, _Mapping[_Any, _Any]]]] = ..., maintenance: _Optional[_Iterable[_Union[MaintenanceDemand, _Mapping[_Any, _Any]]]] = ..., requested_biomass_rate: _Optional[float] = ..., volume_per_biomass_fmol: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class BiomassStoichiometry(_message.Message):
    __slots__ = ("substrate", "coefficient", "yaml_fields")
    SUBSTRATE_FIELD_NUMBER: _ClassVar[int]
    COEFFICIENT_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    substrate: str
    coefficient: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, substrate: _Optional[str] = ..., coefficient: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class MaintenanceDemand(_message.Message):
    __slots__ = ("substrate", "rate", "yaml_fields")
    SUBSTRATE_FIELD_NUMBER: _ClassVar[int]
    RATE_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    substrate: str
    rate: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, substrate: _Optional[str] = ..., rate: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class Oxidation(_message.Message):
    __slots__ = ("substrate", "oxygen", "product", "oxygen_per_substrate", "product_per_substrate", "yaml_fields")
    SUBSTRATE_FIELD_NUMBER: _ClassVar[int]
    OXYGEN_FIELD_NUMBER: _ClassVar[int]
    PRODUCT_FIELD_NUMBER: _ClassVar[int]
    OXYGEN_PER_SUBSTRATE_FIELD_NUMBER: _ClassVar[int]
    PRODUCT_PER_SUBSTRATE_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    substrate: str
    oxygen: str
    product: str
    oxygen_per_substrate: float
    product_per_substrate: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, substrate: _Optional[str] = ..., oxygen: _Optional[str] = ..., product: _Optional[str] = ..., oxygen_per_substrate: _Optional[float] = ..., product_per_substrate: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class CarbonEntry(_message.Message):
    __slots__ = ("species", "reactions", "yaml_fields")
    SPECIES_FIELD_NUMBER: _ClassVar[int]
    REACTIONS_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    species: _containers.RepeatedCompositeFieldContainer[CarbonSpecies]
    reactions: _containers.RepeatedCompositeFieldContainer[CarbonReaction]
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, species: _Optional[_Iterable[_Union[CarbonSpecies, _Mapping[_Any, _Any]]]] = ..., reactions: _Optional[_Iterable[_Union[CarbonReaction, _Mapping[_Any, _Any]]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class CarbonSpecies(_message.Message):
    __slots__ = ("substrate", "carbon_atoms", "yaml_fields")
    SUBSTRATE_FIELD_NUMBER: _ClassVar[int]
    CARBON_ATOMS_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    substrate: str
    carbon_atoms: int
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, substrate: _Optional[str] = ..., carbon_atoms: _Optional[int] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class CarbonReaction(_message.Message):
    __slots__ = ("name", "inputs", "outputs", "requested_rate", "yaml_fields")
    NAME_FIELD_NUMBER: _ClassVar[int]
    INPUTS_FIELD_NUMBER: _ClassVar[int]
    OUTPUTS_FIELD_NUMBER: _ClassVar[int]
    REQUESTED_RATE_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    name: str
    inputs: _containers.RepeatedCompositeFieldContainer[CarbonTerm]
    outputs: _containers.RepeatedCompositeFieldContainer[CarbonTerm]
    requested_rate: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, name: _Optional[str] = ..., inputs: _Optional[_Iterable[_Union[CarbonTerm, _Mapping[_Any, _Any]]]] = ..., outputs: _Optional[_Iterable[_Union[CarbonTerm, _Mapping[_Any, _Any]]]] = ..., requested_rate: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class CarbonTerm(_message.Message):
    __slots__ = ("substrate", "coefficient", "yaml_fields")
    SUBSTRATE_FIELD_NUMBER: _ClassVar[int]
    COEFFICIENT_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    substrate: str
    coefficient: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, substrate: _Optional[str] = ..., coefficient: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class GrowthControl(_message.Message):
    __slots__ = ("nutrient", "crowding", "biomass", "yaml_fields")
    NUTRIENT_FIELD_NUMBER: _ClassVar[int]
    CROWDING_FIELD_NUMBER: _ClassVar[int]
    BIOMASS_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    nutrient: MinimumSupply
    crowding: PressureInhibition
    biomass: MinimumBiomass
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, nutrient: _Optional[_Union[MinimumSupply, _Mapping[_Any, _Any]]] = ..., crowding: _Optional[_Union[PressureInhibition, _Mapping[_Any, _Any]]] = ..., biomass: _Optional[_Union[MinimumBiomass, _Mapping[_Any, _Any]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class MinimumSupply(_message.Message):
    __slots__ = ("substrate", "half_response", "source", "power", "yaml_fields")
    class Source(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
        __slots__ = ()
        SOURCE_UNSPECIFIED: _ClassVar[MinimumSupply.Source]
        SOURCE_CONCENTRATION: _ClassVar[MinimumSupply.Source]
        SOURCE_UPTAKE: _ClassVar[MinimumSupply.Source]
    SOURCE_UNSPECIFIED: MinimumSupply.Source
    SOURCE_CONCENTRATION: MinimumSupply.Source
    SOURCE_UPTAKE: MinimumSupply.Source
    SUBSTRATE_FIELD_NUMBER: _ClassVar[int]
    HALF_RESPONSE_FIELD_NUMBER: _ClassVar[int]
    SOURCE_FIELD_NUMBER: _ClassVar[int]
    POWER_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    substrate: str
    half_response: float
    source: MinimumSupply.Source
    power: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, substrate: _Optional[str] = ..., half_response: _Optional[float] = ..., source: _Optional[_Union[MinimumSupply.Source, str]] = ..., power: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class PressureInhibition(_message.Message):
    __slots__ = ("half_response", "power", "yaml_fields")
    HALF_RESPONSE_FIELD_NUMBER: _ClassVar[int]
    POWER_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    half_response: float
    power: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, half_response: _Optional[float] = ..., power: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class MinimumBiomass(_message.Message):
    __slots__ = ("half_response", "power", "yaml_fields")
    HALF_RESPONSE_FIELD_NUMBER: _ClassVar[int]
    POWER_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    half_response: float
    power: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, half_response: _Optional[float] = ..., power: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class HypoxiaResponse(_message.Message):
    __slots__ = ("oxygen", "threshold", "induction_time", "recovery_time", "initial", "yaml_fields")
    OXYGEN_FIELD_NUMBER: _ClassVar[int]
    THRESHOLD_FIELD_NUMBER: _ClassVar[int]
    INDUCTION_TIME_FIELD_NUMBER: _ClassVar[int]
    RECOVERY_TIME_FIELD_NUMBER: _ClassVar[int]
    INITIAL_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    oxygen: str
    threshold: float
    induction_time: float
    recovery_time: float
    initial: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, oxygen: _Optional[str] = ..., threshold: _Optional[float] = ..., induction_time: _Optional[float] = ..., recovery_time: _Optional[float] = ..., initial: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...
