from physicell_api import options_pb2 as _options_pb2
from physicell_api import regulation_pb2 as _regulation_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import Any as _Any, ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class ProteinProductionList(_message.Message):
    __slots__ = ("values",)
    VALUES_FIELD_NUMBER: _ClassVar[int]
    values: _containers.RepeatedCompositeFieldContainer[ProteinProduction]
    def __init__(self, values: _Optional[_Iterable[_Union[ProteinProduction, _Mapping[_Any, _Any]]]] = ...) -> None: ...

class ProteinSynthesis(_message.Message):
    __slots__ = ("reference_volume_um3", "capacity_fmol_residues_per_min", "amino_acid_pool", "energy_pool", "spent_energy_pool", "proteins", "size_basis", "capacity_regulators", "solid_growth", "expression_capacities", "yaml_fields")
    class SizeBasis(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
        __slots__ = ()
        SIZE_BASIS_UNSPECIFIED: _ClassVar[ProteinSynthesis.SizeBasis]
        SIZE_BASIS_TOTAL: _ClassVar[ProteinSynthesis.SizeBasis]
        SIZE_BASIS_SOLID: _ClassVar[ProteinSynthesis.SizeBasis]
    SIZE_BASIS_UNSPECIFIED: ProteinSynthesis.SizeBasis
    SIZE_BASIS_TOTAL: ProteinSynthesis.SizeBasis
    SIZE_BASIS_SOLID: ProteinSynthesis.SizeBasis
    REFERENCE_VOLUME_UM3_FIELD_NUMBER: _ClassVar[int]
    CAPACITY_FMOL_RESIDUES_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    AMINO_ACID_POOL_FIELD_NUMBER: _ClassVar[int]
    ENERGY_POOL_FIELD_NUMBER: _ClassVar[int]
    SPENT_ENERGY_POOL_FIELD_NUMBER: _ClassVar[int]
    PROTEINS_FIELD_NUMBER: _ClassVar[int]
    SIZE_BASIS_FIELD_NUMBER: _ClassVar[int]
    CAPACITY_REGULATORS_FIELD_NUMBER: _ClassVar[int]
    SOLID_GROWTH_FIELD_NUMBER: _ClassVar[int]
    EXPRESSION_CAPACITIES_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    reference_volume_um3: float
    capacity_fmol_residues_per_min: float
    amino_acid_pool: str
    energy_pool: str
    spent_energy_pool: str
    proteins: ProteinProductionList
    size_basis: ProteinSynthesis.SizeBasis
    capacity_regulators: _containers.RepeatedCompositeFieldContainer[_regulation_pb2.ReactionRegulator]
    solid_growth: SolidGrowth
    expression_capacities: _containers.RepeatedCompositeFieldContainer[ExpressionCapacity]
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, reference_volume_um3: _Optional[float] = ..., capacity_fmol_residues_per_min: _Optional[float] = ..., amino_acid_pool: _Optional[str] = ..., energy_pool: _Optional[str] = ..., spent_energy_pool: _Optional[str] = ..., proteins: _Optional[_Union[ProteinProductionList, _Mapping[_Any, _Any]]] = ..., size_basis: _Optional[_Union[ProteinSynthesis.SizeBasis, str]] = ..., capacity_regulators: _Optional[_Iterable[_Union[_regulation_pb2.ReactionRegulator, _Mapping[_Any, _Any]]]] = ..., solid_growth: _Optional[_Union[SolidGrowth, _Mapping[_Any, _Any]]] = ..., expression_capacities: _Optional[_Iterable[_Union[ExpressionCapacity, _Mapping[_Any, _Any]]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class ProteinProduction(_message.Message):
    __slots__ = ("name", "synthesis_fmol_per_min", "residues_per_protein", "energy_per_protein", "half_life_min", "recycling_fraction", "priority", "regulators", "phase", "generation", "turnover_regulators", "immature_pool", "maturation_per_min", "degradation_reactions", "translation_activity", "counting", "yaml_fields")
    NAME_FIELD_NUMBER: _ClassVar[int]
    SYNTHESIS_FMOL_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    RESIDUES_PER_PROTEIN_FIELD_NUMBER: _ClassVar[int]
    ENERGY_PER_PROTEIN_FIELD_NUMBER: _ClassVar[int]
    HALF_LIFE_MIN_FIELD_NUMBER: _ClassVar[int]
    RECYCLING_FRACTION_FIELD_NUMBER: _ClassVar[int]
    PRIORITY_FIELD_NUMBER: _ClassVar[int]
    REGULATORS_FIELD_NUMBER: _ClassVar[int]
    PHASE_FIELD_NUMBER: _ClassVar[int]
    GENERATION_FIELD_NUMBER: _ClassVar[int]
    TURNOVER_REGULATORS_FIELD_NUMBER: _ClassVar[int]
    IMMATURE_POOL_FIELD_NUMBER: _ClassVar[int]
    MATURATION_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    DEGRADATION_REACTIONS_FIELD_NUMBER: _ClassVar[int]
    TRANSLATION_ACTIVITY_FIELD_NUMBER: _ClassVar[int]
    COUNTING_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    name: str
    synthesis_fmol_per_min: float
    residues_per_protein: int
    energy_per_protein: float
    half_life_min: float
    recycling_fraction: float
    priority: int
    regulators: _containers.RepeatedCompositeFieldContainer[_regulation_pb2.ReactionRegulator]
    phase: int
    generation: int
    turnover_regulators: _containers.RepeatedCompositeFieldContainer[_regulation_pb2.ReactionRegulator]
    immature_pool: str
    maturation_per_min: float
    degradation_reactions: _containers.RepeatedScalarFieldContainer[str]
    translation_activity: TranslationActivity
    counting: CountedProtein
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, name: _Optional[str] = ..., synthesis_fmol_per_min: _Optional[float] = ..., residues_per_protein: _Optional[int] = ..., energy_per_protein: _Optional[float] = ..., half_life_min: _Optional[float] = ..., recycling_fraction: _Optional[float] = ..., priority: _Optional[int] = ..., regulators: _Optional[_Iterable[_Union[_regulation_pb2.ReactionRegulator, _Mapping[_Any, _Any]]]] = ..., phase: _Optional[int] = ..., generation: _Optional[int] = ..., turnover_regulators: _Optional[_Iterable[_Union[_regulation_pb2.ReactionRegulator, _Mapping[_Any, _Any]]]] = ..., immature_pool: _Optional[str] = ..., maturation_per_min: _Optional[float] = ..., degradation_reactions: _Optional[_Iterable[str]] = ..., translation_activity: _Optional[_Union[TranslationActivity, _Mapping[_Any, _Any]]] = ..., counting: _Optional[_Union[CountedProtein, _Mapping[_Any, _Any]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class TranslationActivity(_message.Message):
    __slots__ = ("on_rate_per_min", "off_rate_per_min", "initial", "daughter", "yaml_fields")
    class Initial(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
        __slots__ = ()
        INITIAL_UNSPECIFIED: _ClassVar[TranslationActivity.Initial]
        INITIAL_ON: _ClassVar[TranslationActivity.Initial]
        INITIAL_OFF: _ClassVar[TranslationActivity.Initial]
        INITIAL_STATIONARY: _ClassVar[TranslationActivity.Initial]
    INITIAL_UNSPECIFIED: TranslationActivity.Initial
    INITIAL_ON: TranslationActivity.Initial
    INITIAL_OFF: TranslationActivity.Initial
    INITIAL_STATIONARY: TranslationActivity.Initial
    class Daughter(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
        __slots__ = ()
        DAUGHTER_UNSPECIFIED: _ClassVar[TranslationActivity.Daughter]
        DAUGHTER_INHERIT: _ClassVar[TranslationActivity.Daughter]
        DAUGHTER_STATIONARY: _ClassVar[TranslationActivity.Daughter]
    DAUGHTER_UNSPECIFIED: TranslationActivity.Daughter
    DAUGHTER_INHERIT: TranslationActivity.Daughter
    DAUGHTER_STATIONARY: TranslationActivity.Daughter
    ON_RATE_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    OFF_RATE_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    INITIAL_FIELD_NUMBER: _ClassVar[int]
    DAUGHTER_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    on_rate_per_min: float
    off_rate_per_min: float
    initial: TranslationActivity.Initial
    daughter: TranslationActivity.Daughter
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, on_rate_per_min: _Optional[float] = ..., off_rate_per_min: _Optional[float] = ..., initial: _Optional[_Union[TranslationActivity.Initial, str]] = ..., daughter: _Optional[_Union[TranslationActivity.Daughter, str]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class CountedProtein(_message.Message):
    __slots__ = ("initial_molecules", "yaml_fields")
    INITIAL_MOLECULES_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    initial_molecules: int
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, initial_molecules: _Optional[int] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class SolidGrowth(_message.Message):
    __slots__ = ("proteins", "solid_um3_per_fmol_residue", "nuclear_fraction", "yaml_fields")
    PROTEINS_FIELD_NUMBER: _ClassVar[int]
    SOLID_UM3_PER_FMOL_RESIDUE_FIELD_NUMBER: _ClassVar[int]
    NUCLEAR_FRACTION_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    proteins: _options_pb2.StringList
    solid_um3_per_fmol_residue: float
    nuclear_fraction: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, proteins: _Optional[_Union[_options_pb2.StringList, _Mapping[_Any, _Any]]] = ..., solid_um3_per_fmol_residue: _Optional[float] = ..., nuclear_fraction: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class ExpressionCapacity(_message.Message):
    __slots__ = ("name", "targets", "log_sigma", "rho", "yaml_fields")
    NAME_FIELD_NUMBER: _ClassVar[int]
    TARGETS_FIELD_NUMBER: _ClassVar[int]
    LOG_SIGMA_FIELD_NUMBER: _ClassVar[int]
    RHO_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    name: str
    targets: _containers.RepeatedScalarFieldContainer[str]
    log_sigma: float
    rho: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, name: _Optional[str] = ..., targets: _Optional[_Iterable[str]] = ..., log_sigma: _Optional[float] = ..., rho: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...
