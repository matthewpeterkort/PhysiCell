from physicell_api import chemistry_pb2 as _chemistry_pb2
from physicell_api import expression_pb2 as _expression_pb2
from physicell_api import metabolism_pb2 as _metabolism_pb2
from physicell_api import options_pb2 as _options_pb2
from physicell_api import well_pb2 as _well_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import Any as _Any, ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class CustomDatum(_message.Message):
    __slots__ = ("units", "conserved", "value", "yaml_fields")
    UNITS_FIELD_NUMBER: _ClassVar[int]
    CONSERVED_FIELD_NUMBER: _ClassVar[int]
    VALUE_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    units: str
    conserved: bool
    value: _options_pb2.YamlValue
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, units: _Optional[str] = ..., conserved: _Optional[bool] = ..., value: _Optional[_Union[_options_pb2.YamlValue, _Mapping[_Any, _Any]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class InitialParameterDistributions(_message.Message):
    __slots__ = ("enabled", "distributions", "yaml_fields")
    ENABLED_FIELD_NUMBER: _ClassVar[int]
    DISTRIBUTIONS_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    enabled: bool
    distributions: _containers.RepeatedCompositeFieldContainer[Distribution]
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, enabled: _Optional[bool] = ..., distributions: _Optional[_Iterable[_Union[Distribution, _Mapping[_Any, _Any]]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class CellDefinition(_message.Message):
    __slots__ = ("name", "parent_type", "ID", "phenotype", "custom_data", "initial_parameter_distributions", "yaml_fields")
    class CustomDataEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: CustomDatum
        def __init__(self, key: _Optional[str] = ..., value: _Optional[_Union[CustomDatum, _Mapping[_Any, _Any]]] = ...) -> None: ...
    NAME_FIELD_NUMBER: _ClassVar[int]
    PARENT_TYPE_FIELD_NUMBER: _ClassVar[int]
    ID_FIELD_NUMBER: _ClassVar[int]
    PHENOTYPE_FIELD_NUMBER: _ClassVar[int]
    CUSTOM_DATA_FIELD_NUMBER: _ClassVar[int]
    INITIAL_PARAMETER_DISTRIBUTIONS_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    name: str
    parent_type: str
    ID: int
    phenotype: Phenotype
    custom_data: _containers.MessageMap[str, CustomDatum]
    initial_parameter_distributions: InitialParameterDistributions
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, name: _Optional[str] = ..., parent_type: _Optional[str] = ..., ID: _Optional[int] = ..., phenotype: _Optional[_Union[Phenotype, _Mapping[_Any, _Any]]] = ..., custom_data: _Optional[_Mapping[str, CustomDatum]] = ..., initial_parameter_distributions: _Optional[_Union[InitialParameterDistributions, _Mapping[_Any, _Any]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class CellTransformations(_message.Message):
    __slots__ = ("transformation_rates", "yaml_fields")
    TRANSFORMATION_RATES_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    transformation_rates: _containers.RepeatedCompositeFieldContainer[NamedRate]
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, transformation_rates: _Optional[_Iterable[_Union[NamedRate, _Mapping[_Any, _Any]]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class CellIntegrity(_message.Message):
    __slots__ = ("damage_rate", "damage_repair_rate", "yaml_fields")
    DAMAGE_RATE_FIELD_NUMBER: _ClassVar[int]
    DAMAGE_REPAIR_RATE_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    damage_rate: float
    damage_repair_rate: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, damage_rate: _Optional[float] = ..., damage_repair_rate: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class Phenotype(_message.Message):
    __slots__ = ("intracellular_chemistry", "metabolism", "protein_synthesis", "volume", "cycle", "death", "secretion", "motility", "mechanics", "cell_interactions", "cell_transformations", "cell_integrity", "plate_attachment", "spreading", "growth", "adaptation", "matrix_response", "yaml_fields")
    INTRACELLULAR_CHEMISTRY_FIELD_NUMBER: _ClassVar[int]
    METABOLISM_FIELD_NUMBER: _ClassVar[int]
    PROTEIN_SYNTHESIS_FIELD_NUMBER: _ClassVar[int]
    VOLUME_FIELD_NUMBER: _ClassVar[int]
    CYCLE_FIELD_NUMBER: _ClassVar[int]
    DEATH_FIELD_NUMBER: _ClassVar[int]
    SECRETION_FIELD_NUMBER: _ClassVar[int]
    MOTILITY_FIELD_NUMBER: _ClassVar[int]
    MECHANICS_FIELD_NUMBER: _ClassVar[int]
    CELL_INTERACTIONS_FIELD_NUMBER: _ClassVar[int]
    CELL_TRANSFORMATIONS_FIELD_NUMBER: _ClassVar[int]
    CELL_INTEGRITY_FIELD_NUMBER: _ClassVar[int]
    PLATE_ATTACHMENT_FIELD_NUMBER: _ClassVar[int]
    SPREADING_FIELD_NUMBER: _ClassVar[int]
    GROWTH_FIELD_NUMBER: _ClassVar[int]
    ADAPTATION_FIELD_NUMBER: _ClassVar[int]
    MATRIX_RESPONSE_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    intracellular_chemistry: _chemistry_pb2.IntracellularChemistry
    metabolism: _metabolism_pb2.Metabolism
    protein_synthesis: _expression_pb2.ProteinSynthesis
    volume: CellVolume
    cycle: Cycle
    death: _containers.RepeatedCompositeFieldContainer[Death]
    secretion: _containers.RepeatedCompositeFieldContainer[Secretion]
    motility: Motility
    mechanics: Mechanics
    cell_interactions: CellInteractions
    cell_transformations: CellTransformations
    cell_integrity: CellIntegrity
    plate_attachment: _well_pb2.PlateAttachment
    spreading: _well_pb2.CellSpreading
    growth: _metabolism_pb2.GrowthControl
    adaptation: _metabolism_pb2.HypoxiaResponse
    matrix_response: _well_pb2.ContactGuidance
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, intracellular_chemistry: _Optional[_Union[_chemistry_pb2.IntracellularChemistry, _Mapping[_Any, _Any]]] = ..., metabolism: _Optional[_Union[_metabolism_pb2.Metabolism, _Mapping[_Any, _Any]]] = ..., protein_synthesis: _Optional[_Union[_expression_pb2.ProteinSynthesis, _Mapping[_Any, _Any]]] = ..., volume: _Optional[_Union[CellVolume, _Mapping[_Any, _Any]]] = ..., cycle: _Optional[_Union[Cycle, _Mapping[_Any, _Any]]] = ..., death: _Optional[_Iterable[_Union[Death, _Mapping[_Any, _Any]]]] = ..., secretion: _Optional[_Iterable[_Union[Secretion, _Mapping[_Any, _Any]]]] = ..., motility: _Optional[_Union[Motility, _Mapping[_Any, _Any]]] = ..., mechanics: _Optional[_Union[Mechanics, _Mapping[_Any, _Any]]] = ..., cell_interactions: _Optional[_Union[CellInteractions, _Mapping[_Any, _Any]]] = ..., cell_transformations: _Optional[_Union[CellTransformations, _Mapping[_Any, _Any]]] = ..., cell_integrity: _Optional[_Union[CellIntegrity, _Mapping[_Any, _Any]]] = ..., plate_attachment: _Optional[_Union[_well_pb2.PlateAttachment, _Mapping[_Any, _Any]]] = ..., spreading: _Optional[_Union[_well_pb2.CellSpreading, _Mapping[_Any, _Any]]] = ..., growth: _Optional[_Union[_metabolism_pb2.GrowthControl, _Mapping[_Any, _Any]]] = ..., adaptation: _Optional[_Union[_metabolism_pb2.HypoxiaResponse, _Mapping[_Any, _Any]]] = ..., matrix_response: _Optional[_Union[_well_pb2.ContactGuidance, _Mapping[_Any, _Any]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class CellVolume(_message.Message):
    __slots__ = ("total", "nuclear", "fluid_fraction", "fluid_change_rate", "cytoplasmic_biomass_change_rate", "nuclear_biomass_change_rate", "calcified_fraction", "calcification_rate", "relative_rupture_volume", "yaml_fields")
    TOTAL_FIELD_NUMBER: _ClassVar[int]
    NUCLEAR_FIELD_NUMBER: _ClassVar[int]
    FLUID_FRACTION_FIELD_NUMBER: _ClassVar[int]
    FLUID_CHANGE_RATE_FIELD_NUMBER: _ClassVar[int]
    CYTOPLASMIC_BIOMASS_CHANGE_RATE_FIELD_NUMBER: _ClassVar[int]
    NUCLEAR_BIOMASS_CHANGE_RATE_FIELD_NUMBER: _ClassVar[int]
    CALCIFIED_FRACTION_FIELD_NUMBER: _ClassVar[int]
    CALCIFICATION_RATE_FIELD_NUMBER: _ClassVar[int]
    RELATIVE_RUPTURE_VOLUME_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    total: float
    nuclear: float
    fluid_fraction: float
    fluid_change_rate: float
    cytoplasmic_biomass_change_rate: float
    nuclear_biomass_change_rate: float
    calcified_fraction: float
    calcification_rate: float
    relative_rupture_volume: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, total: _Optional[float] = ..., nuclear: _Optional[float] = ..., fluid_fraction: _Optional[float] = ..., fluid_change_rate: _Optional[float] = ..., cytoplasmic_biomass_change_rate: _Optional[float] = ..., nuclear_biomass_change_rate: _Optional[float] = ..., calcified_fraction: _Optional[float] = ..., calcification_rate: _Optional[float] = ..., relative_rupture_volume: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class Cycle(_message.Message):
    __slots__ = ("code", "initial_phase", "name", "phase_transition_rates", "phase_durations", "standard_asymmetric_division", "initial_elapsed", "yaml_fields")
    CODE_FIELD_NUMBER: _ClassVar[int]
    INITIAL_PHASE_FIELD_NUMBER: _ClassVar[int]
    NAME_FIELD_NUMBER: _ClassVar[int]
    PHASE_TRANSITION_RATES_FIELD_NUMBER: _ClassVar[int]
    PHASE_DURATIONS_FIELD_NUMBER: _ClassVar[int]
    STANDARD_ASYMMETRIC_DIVISION_FIELD_NUMBER: _ClassVar[int]
    INITIAL_ELAPSED_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    code: int
    initial_phase: int
    name: str
    phase_transition_rates: _containers.RepeatedCompositeFieldContainer[PhaseTransition]
    phase_durations: _containers.RepeatedCompositeFieldContainer[PhaseDuration]
    standard_asymmetric_division: DivisionProbabilities
    initial_elapsed: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, code: _Optional[int] = ..., initial_phase: _Optional[int] = ..., name: _Optional[str] = ..., phase_transition_rates: _Optional[_Iterable[_Union[PhaseTransition, _Mapping[_Any, _Any]]]] = ..., phase_durations: _Optional[_Iterable[_Union[PhaseDuration, _Mapping[_Any, _Any]]]] = ..., standard_asymmetric_division: _Optional[_Union[DivisionProbabilities, _Mapping[_Any, _Any]]] = ..., initial_elapsed: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class Mechanics(_message.Message):
    __slots__ = ("attachment_elastic_constant", "attachment_rate", "cell_BM_adhesion_strength", "cell_BM_repulsion_strength", "cell_cell_adhesion_strength", "cell_cell_repulsion_strength", "detachment_rate", "relative_maximum_adhesion_distance", "maximum_number_of_attachments", "cell_adhesion_affinities", "options", "yaml_fields")
    ATTACHMENT_ELASTIC_CONSTANT_FIELD_NUMBER: _ClassVar[int]
    ATTACHMENT_RATE_FIELD_NUMBER: _ClassVar[int]
    CELL_BM_ADHESION_STRENGTH_FIELD_NUMBER: _ClassVar[int]
    CELL_BM_REPULSION_STRENGTH_FIELD_NUMBER: _ClassVar[int]
    CELL_CELL_ADHESION_STRENGTH_FIELD_NUMBER: _ClassVar[int]
    CELL_CELL_REPULSION_STRENGTH_FIELD_NUMBER: _ClassVar[int]
    DETACHMENT_RATE_FIELD_NUMBER: _ClassVar[int]
    RELATIVE_MAXIMUM_ADHESION_DISTANCE_FIELD_NUMBER: _ClassVar[int]
    MAXIMUM_NUMBER_OF_ATTACHMENTS_FIELD_NUMBER: _ClassVar[int]
    CELL_ADHESION_AFFINITIES_FIELD_NUMBER: _ClassVar[int]
    OPTIONS_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    attachment_elastic_constant: float
    attachment_rate: float
    cell_BM_adhesion_strength: float
    cell_BM_repulsion_strength: float
    cell_cell_adhesion_strength: float
    cell_cell_repulsion_strength: float
    detachment_rate: float
    relative_maximum_adhesion_distance: float
    maximum_number_of_attachments: int
    cell_adhesion_affinities: _containers.RepeatedCompositeFieldContainer[NamedRate]
    options: _options_pb2.YamlObject
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, attachment_elastic_constant: _Optional[float] = ..., attachment_rate: _Optional[float] = ..., cell_BM_adhesion_strength: _Optional[float] = ..., cell_BM_repulsion_strength: _Optional[float] = ..., cell_cell_adhesion_strength: _Optional[float] = ..., cell_cell_repulsion_strength: _Optional[float] = ..., detachment_rate: _Optional[float] = ..., relative_maximum_adhesion_distance: _Optional[float] = ..., maximum_number_of_attachments: _Optional[int] = ..., cell_adhesion_affinities: _Optional[_Iterable[_Union[NamedRate, _Mapping[_Any, _Any]]]] = ..., options: _Optional[_Union[_options_pb2.YamlObject, _Mapping[_Any, _Any]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class Chemotaxis(_message.Message):
    __slots__ = ("direction", "substrate", "enabled", "yaml_fields")
    DIRECTION_FIELD_NUMBER: _ClassVar[int]
    SUBSTRATE_FIELD_NUMBER: _ClassVar[int]
    ENABLED_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    direction: int
    substrate: str
    enabled: bool
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, direction: _Optional[int] = ..., substrate: _Optional[str] = ..., enabled: _Optional[bool] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class ChemotacticSensitivity(_message.Message):
    __slots__ = ("value", "substrate", "yaml_fields")
    VALUE_FIELD_NUMBER: _ClassVar[int]
    SUBSTRATE_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    value: float
    substrate: str
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, value: _Optional[float] = ..., substrate: _Optional[str] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class AdvancedChemotaxis(_message.Message):
    __slots__ = ("enabled", "normalize_each_gradient", "chemotactic_sensitivities", "yaml_fields")
    ENABLED_FIELD_NUMBER: _ClassVar[int]
    NORMALIZE_EACH_GRADIENT_FIELD_NUMBER: _ClassVar[int]
    CHEMOTACTIC_SENSITIVITIES_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    enabled: bool
    normalize_each_gradient: bool
    chemotactic_sensitivities: _containers.RepeatedCompositeFieldContainer[ChemotacticSensitivity]
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, enabled: _Optional[bool] = ..., normalize_each_gradient: _Optional[bool] = ..., chemotactic_sensitivities: _Optional[_Iterable[_Union[ChemotacticSensitivity, _Mapping[_Any, _Any]]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class MotilityOptions(_message.Message):
    __slots__ = ("enabled", "use_2D", "chemotaxis", "advanced_chemotaxis", "yaml_fields")
    ENABLED_FIELD_NUMBER: _ClassVar[int]
    USE_2D_FIELD_NUMBER: _ClassVar[int]
    CHEMOTAXIS_FIELD_NUMBER: _ClassVar[int]
    ADVANCED_CHEMOTAXIS_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    enabled: bool
    use_2D: bool
    chemotaxis: Chemotaxis
    advanced_chemotaxis: AdvancedChemotaxis
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, enabled: _Optional[bool] = ..., use_2D: _Optional[bool] = ..., chemotaxis: _Optional[_Union[Chemotaxis, _Mapping[_Any, _Any]]] = ..., advanced_chemotaxis: _Optional[_Union[AdvancedChemotaxis, _Mapping[_Any, _Any]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class Motility(_message.Message):
    __slots__ = ("speed", "persistence_time", "migration_bias", "options", "yaml_fields")
    SPEED_FIELD_NUMBER: _ClassVar[int]
    PERSISTENCE_TIME_FIELD_NUMBER: _ClassVar[int]
    MIGRATION_BIAS_FIELD_NUMBER: _ClassVar[int]
    OPTIONS_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    speed: float
    persistence_time: float
    migration_bias: float
    options: MotilityOptions
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, speed: _Optional[float] = ..., persistence_time: _Optional[float] = ..., migration_bias: _Optional[float] = ..., options: _Optional[_Union[MotilityOptions, _Mapping[_Any, _Any]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class NamedRate(_message.Message):
    __slots__ = ("value", "name", "yaml_fields")
    VALUE_FIELD_NUMBER: _ClassVar[int]
    NAME_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    value: float
    name: str
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, value: _Optional[float] = ..., name: _Optional[str] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class Secretion(_message.Message):
    __slots__ = ("secretion_rate", "secretion_target", "uptake_rate", "net_export_rate", "name", "yaml_fields")
    SECRETION_RATE_FIELD_NUMBER: _ClassVar[int]
    SECRETION_TARGET_FIELD_NUMBER: _ClassVar[int]
    UPTAKE_RATE_FIELD_NUMBER: _ClassVar[int]
    NET_EXPORT_RATE_FIELD_NUMBER: _ClassVar[int]
    NAME_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    secretion_rate: float
    secretion_target: float
    uptake_rate: float
    net_export_rate: float
    name: str
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, secretion_rate: _Optional[float] = ..., secretion_target: _Optional[float] = ..., uptake_rate: _Optional[float] = ..., net_export_rate: _Optional[float] = ..., name: _Optional[str] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class CellInteractions(_message.Message):
    __slots__ = ("dead_phagocytosis_rate", "apoptotic_phagocytosis_rate", "necrotic_phagocytosis_rate", "other_dead_phagocytosis_rate", "attack_damage_rate", "attack_duration", "live_phagocytosis_rates", "attack_rates", "fusion_rates", "yaml_fields")
    DEAD_PHAGOCYTOSIS_RATE_FIELD_NUMBER: _ClassVar[int]
    APOPTOTIC_PHAGOCYTOSIS_RATE_FIELD_NUMBER: _ClassVar[int]
    NECROTIC_PHAGOCYTOSIS_RATE_FIELD_NUMBER: _ClassVar[int]
    OTHER_DEAD_PHAGOCYTOSIS_RATE_FIELD_NUMBER: _ClassVar[int]
    ATTACK_DAMAGE_RATE_FIELD_NUMBER: _ClassVar[int]
    ATTACK_DURATION_FIELD_NUMBER: _ClassVar[int]
    LIVE_PHAGOCYTOSIS_RATES_FIELD_NUMBER: _ClassVar[int]
    ATTACK_RATES_FIELD_NUMBER: _ClassVar[int]
    FUSION_RATES_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    dead_phagocytosis_rate: float
    apoptotic_phagocytosis_rate: float
    necrotic_phagocytosis_rate: float
    other_dead_phagocytosis_rate: float
    attack_damage_rate: float
    attack_duration: float
    live_phagocytosis_rates: _containers.RepeatedCompositeFieldContainer[NamedRate]
    attack_rates: _containers.RepeatedCompositeFieldContainer[NamedRate]
    fusion_rates: _containers.RepeatedCompositeFieldContainer[NamedRate]
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, dead_phagocytosis_rate: _Optional[float] = ..., apoptotic_phagocytosis_rate: _Optional[float] = ..., necrotic_phagocytosis_rate: _Optional[float] = ..., other_dead_phagocytosis_rate: _Optional[float] = ..., attack_damage_rate: _Optional[float] = ..., attack_duration: _Optional[float] = ..., live_phagocytosis_rates: _Optional[_Iterable[_Union[NamedRate, _Mapping[_Any, _Any]]]] = ..., attack_rates: _Optional[_Iterable[_Union[NamedRate, _Mapping[_Any, _Any]]]] = ..., fusion_rates: _Optional[_Iterable[_Union[NamedRate, _Mapping[_Any, _Any]]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class PhaseTransition(_message.Message):
    __slots__ = ("value", "start_index", "end_index", "fixed_duration", "yaml_fields")
    VALUE_FIELD_NUMBER: _ClassVar[int]
    START_INDEX_FIELD_NUMBER: _ClassVar[int]
    END_INDEX_FIELD_NUMBER: _ClassVar[int]
    FIXED_DURATION_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    value: float
    start_index: int
    end_index: int
    fixed_duration: bool
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, value: _Optional[float] = ..., start_index: _Optional[int] = ..., end_index: _Optional[int] = ..., fixed_duration: _Optional[bool] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class PhaseDuration(_message.Message):
    __slots__ = ("value", "index", "erlang_stages", "fixed_duration", "yaml_fields")
    VALUE_FIELD_NUMBER: _ClassVar[int]
    INDEX_FIELD_NUMBER: _ClassVar[int]
    ERLANG_STAGES_FIELD_NUMBER: _ClassVar[int]
    FIXED_DURATION_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    value: float
    index: int
    erlang_stages: int
    fixed_duration: bool
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, value: _Optional[float] = ..., index: _Optional[int] = ..., erlang_stages: _Optional[int] = ..., fixed_duration: _Optional[bool] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class DivisionProbabilities(_message.Message):
    __slots__ = ("enabled", "probabilities", "yaml_fields")
    ENABLED_FIELD_NUMBER: _ClassVar[int]
    PROBABILITIES_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    enabled: bool
    probabilities: _containers.RepeatedCompositeFieldContainer[NamedRate]
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, enabled: _Optional[bool] = ..., probabilities: _Optional[_Iterable[_Union[NamedRate, _Mapping[_Any, _Any]]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class DeathParameters(_message.Message):
    __slots__ = ("unlysed_fluid_change_rate", "lysed_fluid_change_rate", "cytoplasmic_biomass_change_rate", "nuclear_biomass_change_rate", "calcification_rate", "relative_rupture_volume", "yaml_fields")
    UNLYSED_FLUID_CHANGE_RATE_FIELD_NUMBER: _ClassVar[int]
    LYSED_FLUID_CHANGE_RATE_FIELD_NUMBER: _ClassVar[int]
    CYTOPLASMIC_BIOMASS_CHANGE_RATE_FIELD_NUMBER: _ClassVar[int]
    NUCLEAR_BIOMASS_CHANGE_RATE_FIELD_NUMBER: _ClassVar[int]
    CALCIFICATION_RATE_FIELD_NUMBER: _ClassVar[int]
    RELATIVE_RUPTURE_VOLUME_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    unlysed_fluid_change_rate: float
    lysed_fluid_change_rate: float
    cytoplasmic_biomass_change_rate: float
    nuclear_biomass_change_rate: float
    calcification_rate: float
    relative_rupture_volume: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, unlysed_fluid_change_rate: _Optional[float] = ..., lysed_fluid_change_rate: _Optional[float] = ..., cytoplasmic_biomass_change_rate: _Optional[float] = ..., nuclear_biomass_change_rate: _Optional[float] = ..., calcification_rate: _Optional[float] = ..., relative_rupture_volume: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class Death(_message.Message):
    __slots__ = ("death_rate", "code", "name", "parameters", "phase_transition_rates", "transition_rates", "phase_durations", "yaml_fields")
    DEATH_RATE_FIELD_NUMBER: _ClassVar[int]
    CODE_FIELD_NUMBER: _ClassVar[int]
    NAME_FIELD_NUMBER: _ClassVar[int]
    PARAMETERS_FIELD_NUMBER: _ClassVar[int]
    PHASE_TRANSITION_RATES_FIELD_NUMBER: _ClassVar[int]
    TRANSITION_RATES_FIELD_NUMBER: _ClassVar[int]
    PHASE_DURATIONS_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    death_rate: float
    code: int
    name: str
    parameters: DeathParameters
    phase_transition_rates: _containers.RepeatedCompositeFieldContainer[PhaseTransition]
    transition_rates: _containers.RepeatedCompositeFieldContainer[PhaseTransition]
    phase_durations: _containers.RepeatedCompositeFieldContainer[PhaseDuration]
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, death_rate: _Optional[float] = ..., code: _Optional[int] = ..., name: _Optional[str] = ..., parameters: _Optional[_Union[DeathParameters, _Mapping[_Any, _Any]]] = ..., phase_transition_rates: _Optional[_Iterable[_Union[PhaseTransition, _Mapping[_Any, _Any]]]] = ..., transition_rates: _Optional[_Iterable[_Union[PhaseTransition, _Mapping[_Any, _Any]]]] = ..., phase_durations: _Optional[_Iterable[_Union[PhaseDuration, _Mapping[_Any, _Any]]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class Distribution(_message.Message):
    __slots__ = ("min", "max", "mu", "sigma", "lower_bound", "upper_bound", "behavior", "type", "enabled", "check_base", "yaml_fields")
    MIN_FIELD_NUMBER: _ClassVar[int]
    MAX_FIELD_NUMBER: _ClassVar[int]
    MU_FIELD_NUMBER: _ClassVar[int]
    SIGMA_FIELD_NUMBER: _ClassVar[int]
    LOWER_BOUND_FIELD_NUMBER: _ClassVar[int]
    UPPER_BOUND_FIELD_NUMBER: _ClassVar[int]
    BEHAVIOR_FIELD_NUMBER: _ClassVar[int]
    TYPE_FIELD_NUMBER: _ClassVar[int]
    ENABLED_FIELD_NUMBER: _ClassVar[int]
    CHECK_BASE_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    min: float
    max: float
    mu: float
    sigma: float
    lower_bound: float
    upper_bound: float
    behavior: str
    type: str
    enabled: bool
    check_base: bool
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, min: _Optional[float] = ..., max: _Optional[float] = ..., mu: _Optional[float] = ..., sigma: _Optional[float] = ..., lower_bound: _Optional[float] = ..., upper_bound: _Optional[float] = ..., behavior: _Optional[str] = ..., type: _Optional[str] = ..., enabled: _Optional[bool] = ..., check_base: _Optional[bool] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...
