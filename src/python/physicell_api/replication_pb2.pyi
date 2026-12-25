from physicell_api import options_pb2 as _options_pb2
from physicell_api import regulation_pb2 as _regulation_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import Any as _Any, ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class Replication(_message.Message):
    __slots__ = ("phase", "exit_phase", "nucleotide", "target_fmol", "rate_fmol_per_min", "forks", "analog", "analog_weight", "stress_per_fmol", "shortage_stress_per_fmol", "repair_per_min", "arrest_threshold", "recovery_threshold", "death_rate_per_stress", "initial_progress", "initial_stress", "yaml_fields")
    PHASE_FIELD_NUMBER: _ClassVar[int]
    EXIT_PHASE_FIELD_NUMBER: _ClassVar[int]
    NUCLEOTIDE_FIELD_NUMBER: _ClassVar[int]
    TARGET_FMOL_FIELD_NUMBER: _ClassVar[int]
    RATE_FMOL_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    FORKS_FIELD_NUMBER: _ClassVar[int]
    ANALOG_FIELD_NUMBER: _ClassVar[int]
    ANALOG_WEIGHT_FIELD_NUMBER: _ClassVar[int]
    STRESS_PER_FMOL_FIELD_NUMBER: _ClassVar[int]
    SHORTAGE_STRESS_PER_FMOL_FIELD_NUMBER: _ClassVar[int]
    REPAIR_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    ARREST_THRESHOLD_FIELD_NUMBER: _ClassVar[int]
    RECOVERY_THRESHOLD_FIELD_NUMBER: _ClassVar[int]
    DEATH_RATE_PER_STRESS_FIELD_NUMBER: _ClassVar[int]
    INITIAL_PROGRESS_FIELD_NUMBER: _ClassVar[int]
    INITIAL_STRESS_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    phase: int
    exit_phase: int
    nucleotide: str
    target_fmol: float
    rate_fmol_per_min: float
    forks: ReplicationForks
    analog: str
    analog_weight: float
    stress_per_fmol: float
    shortage_stress_per_fmol: float
    repair_per_min: float
    arrest_threshold: float
    recovery_threshold: float
    death_rate_per_stress: float
    initial_progress: float
    initial_stress: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, phase: _Optional[int] = ..., exit_phase: _Optional[int] = ..., nucleotide: _Optional[str] = ..., target_fmol: _Optional[float] = ..., rate_fmol_per_min: _Optional[float] = ..., forks: _Optional[_Union[ReplicationForks, _Mapping[_Any, _Any]]] = ..., analog: _Optional[str] = ..., analog_weight: _Optional[float] = ..., stress_per_fmol: _Optional[float] = ..., shortage_stress_per_fmol: _Optional[float] = ..., repair_per_min: _Optional[float] = ..., arrest_threshold: _Optional[float] = ..., recovery_threshold: _Optional[float] = ..., death_rate_per_stress: _Optional[float] = ..., initial_progress: _Optional[float] = ..., initial_stress: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class ReplicationForks(_message.Message):
    __slots__ = ("entry_phase", "licensed_origins", "template_bp", "nucleotides_per_bp", "speed_bp_per_min", "stall_per_min", "restart_per_min", "initial_fired_origins", "licensing_kinase", "early_kinase", "late_kinase", "phosphorylation_per_mM_min", "dephosphorylation_per_min", "initial_phosphorylated", "early_firing_per_mM_min", "late_firing_per_mM_min", "stall_per_analog", "collapse_per_min", "bp_per_collapse", "gap_fill_bp_per_min", "daughter_fraction", "origin_licensing", "firing_regulators", "max_concurrent_forks", "additional_nucleotides_per_bp", "restart_regulators", "collapse_regulators", "recovery", "dormant_origins", "label_at_min", "polymerase", "tolerance", "repriming", "remodeling", "cleavage", "termination", "yaml_fields")
    class AdditionalNucleotidesPerBpEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: float
        def __init__(self, key: _Optional[str] = ..., value: _Optional[float] = ...) -> None: ...
    ENTRY_PHASE_FIELD_NUMBER: _ClassVar[int]
    LICENSED_ORIGINS_FIELD_NUMBER: _ClassVar[int]
    TEMPLATE_BP_FIELD_NUMBER: _ClassVar[int]
    NUCLEOTIDES_PER_BP_FIELD_NUMBER: _ClassVar[int]
    SPEED_BP_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    STALL_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    RESTART_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    INITIAL_FIRED_ORIGINS_FIELD_NUMBER: _ClassVar[int]
    LICENSING_KINASE_FIELD_NUMBER: _ClassVar[int]
    EARLY_KINASE_FIELD_NUMBER: _ClassVar[int]
    LATE_KINASE_FIELD_NUMBER: _ClassVar[int]
    PHOSPHORYLATION_PER_MM_MIN_FIELD_NUMBER: _ClassVar[int]
    DEPHOSPHORYLATION_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    INITIAL_PHOSPHORYLATED_FIELD_NUMBER: _ClassVar[int]
    EARLY_FIRING_PER_MM_MIN_FIELD_NUMBER: _ClassVar[int]
    LATE_FIRING_PER_MM_MIN_FIELD_NUMBER: _ClassVar[int]
    STALL_PER_ANALOG_FIELD_NUMBER: _ClassVar[int]
    COLLAPSE_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    BP_PER_COLLAPSE_FIELD_NUMBER: _ClassVar[int]
    GAP_FILL_BP_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    DAUGHTER_FRACTION_FIELD_NUMBER: _ClassVar[int]
    ORIGIN_LICENSING_FIELD_NUMBER: _ClassVar[int]
    FIRING_REGULATORS_FIELD_NUMBER: _ClassVar[int]
    MAX_CONCURRENT_FORKS_FIELD_NUMBER: _ClassVar[int]
    ADDITIONAL_NUCLEOTIDES_PER_BP_FIELD_NUMBER: _ClassVar[int]
    RESTART_REGULATORS_FIELD_NUMBER: _ClassVar[int]
    COLLAPSE_REGULATORS_FIELD_NUMBER: _ClassVar[int]
    RECOVERY_FIELD_NUMBER: _ClassVar[int]
    DORMANT_ORIGINS_FIELD_NUMBER: _ClassVar[int]
    LABEL_AT_MIN_FIELD_NUMBER: _ClassVar[int]
    POLYMERASE_FIELD_NUMBER: _ClassVar[int]
    TOLERANCE_FIELD_NUMBER: _ClassVar[int]
    REPRIMING_FIELD_NUMBER: _ClassVar[int]
    REMODELING_FIELD_NUMBER: _ClassVar[int]
    CLEAVAGE_FIELD_NUMBER: _ClassVar[int]
    TERMINATION_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    entry_phase: int
    licensed_origins: int
    template_bp: float
    nucleotides_per_bp: float
    speed_bp_per_min: float
    stall_per_min: float
    restart_per_min: float
    initial_fired_origins: int
    licensing_kinase: str
    early_kinase: str
    late_kinase: str
    phosphorylation_per_mM_min: float
    dephosphorylation_per_min: float
    initial_phosphorylated: float
    early_firing_per_mM_min: float
    late_firing_per_mM_min: float
    stall_per_analog: float
    collapse_per_min: float
    bp_per_collapse: float
    gap_fill_bp_per_min: float
    daughter_fraction: float
    origin_licensing: OriginLicensing
    firing_regulators: _containers.RepeatedCompositeFieldContainer[_regulation_pb2.ReactionRegulator]
    max_concurrent_forks: int
    additional_nucleotides_per_bp: _containers.ScalarMap[str, float]
    restart_regulators: _containers.RepeatedCompositeFieldContainer[_regulation_pb2.ReactionRegulator]
    collapse_regulators: _containers.RepeatedCompositeFieldContainer[_regulation_pb2.ReactionRegulator]
    recovery: ForkRecovery
    dormant_origins: DormantOrigins
    label_at_min: float
    polymerase: ForkPolymerase
    tolerance: ForkTolerance
    repriming: ForkRepriming
    remodeling: ForkRemodeling
    cleavage: ForkCleavage
    termination: ForkTermination
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, entry_phase: _Optional[int] = ..., licensed_origins: _Optional[int] = ..., template_bp: _Optional[float] = ..., nucleotides_per_bp: _Optional[float] = ..., speed_bp_per_min: _Optional[float] = ..., stall_per_min: _Optional[float] = ..., restart_per_min: _Optional[float] = ..., initial_fired_origins: _Optional[int] = ..., licensing_kinase: _Optional[str] = ..., early_kinase: _Optional[str] = ..., late_kinase: _Optional[str] = ..., phosphorylation_per_mM_min: _Optional[float] = ..., dephosphorylation_per_min: _Optional[float] = ..., initial_phosphorylated: _Optional[float] = ..., early_firing_per_mM_min: _Optional[float] = ..., late_firing_per_mM_min: _Optional[float] = ..., stall_per_analog: _Optional[float] = ..., collapse_per_min: _Optional[float] = ..., bp_per_collapse: _Optional[float] = ..., gap_fill_bp_per_min: _Optional[float] = ..., daughter_fraction: _Optional[float] = ..., origin_licensing: _Optional[_Union[OriginLicensing, _Mapping[_Any, _Any]]] = ..., firing_regulators: _Optional[_Iterable[_Union[_regulation_pb2.ReactionRegulator, _Mapping[_Any, _Any]]]] = ..., max_concurrent_forks: _Optional[int] = ..., additional_nucleotides_per_bp: _Optional[_Mapping[str, float]] = ..., restart_regulators: _Optional[_Iterable[_Union[_regulation_pb2.ReactionRegulator, _Mapping[_Any, _Any]]]] = ..., collapse_regulators: _Optional[_Iterable[_Union[_regulation_pb2.ReactionRegulator, _Mapping[_Any, _Any]]]] = ..., recovery: _Optional[_Union[ForkRecovery, _Mapping[_Any, _Any]]] = ..., dormant_origins: _Optional[_Union[DormantOrigins, _Mapping[_Any, _Any]]] = ..., label_at_min: _Optional[float] = ..., polymerase: _Optional[_Union[ForkPolymerase, _Mapping[_Any, _Any]]] = ..., tolerance: _Optional[_Union[ForkTolerance, _Mapping[_Any, _Any]]] = ..., repriming: _Optional[_Union[ForkRepriming, _Mapping[_Any, _Any]]] = ..., remodeling: _Optional[_Union[ForkRemodeling, _Mapping[_Any, _Any]]] = ..., cleavage: _Optional[_Union[ForkCleavage, _Mapping[_Any, _Any]]] = ..., termination: _Optional[_Union[ForkTermination, _Mapping[_Any, _Any]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class OriginLicensing(_message.Message):
    __slots__ = ("free_helicase", "loaded_helicase", "helicases_per_origin", "minimum_loaded_origins", "limit_loading", "yaml_fields")
    FREE_HELICASE_FIELD_NUMBER: _ClassVar[int]
    LOADED_HELICASE_FIELD_NUMBER: _ClassVar[int]
    HELICASES_PER_ORIGIN_FIELD_NUMBER: _ClassVar[int]
    MINIMUM_LOADED_ORIGINS_FIELD_NUMBER: _ClassVar[int]
    LIMIT_LOADING_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    free_helicase: str
    loaded_helicase: str
    helicases_per_origin: int
    minimum_loaded_origins: int
    limit_loading: bool
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, free_helicase: _Optional[str] = ..., loaded_helicase: _Optional[str] = ..., helicases_per_origin: _Optional[int] = ..., minimum_loaded_origins: _Optional[int] = ..., limit_loading: _Optional[bool] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class ForkRecovery(_message.Message):
    __slots__ = ("shortage_restart_per_min", "shortage_collapse_per_min", "analog_repair_per_min", "analog_collapse_per_min", "excised_analog", "repair_regulators", "yaml_fields")
    SHORTAGE_RESTART_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    SHORTAGE_COLLAPSE_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    ANALOG_REPAIR_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    ANALOG_COLLAPSE_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    EXCISED_ANALOG_FIELD_NUMBER: _ClassVar[int]
    REPAIR_REGULATORS_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    shortage_restart_per_min: float
    shortage_collapse_per_min: float
    analog_repair_per_min: float
    analog_collapse_per_min: float
    excised_analog: str
    repair_regulators: _containers.RepeatedCompositeFieldContainer[_regulation_pb2.ReactionRegulator]
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, shortage_restart_per_min: _Optional[float] = ..., shortage_collapse_per_min: _Optional[float] = ..., analog_repair_per_min: _Optional[float] = ..., analog_collapse_per_min: _Optional[float] = ..., excised_analog: _Optional[str] = ..., repair_regulators: _Optional[_Iterable[_Union[_regulation_pb2.ReactionRegulator, _Mapping[_Any, _Any]]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class DormantOrigins(_message.Message):
    __slots__ = ("kinase", "sites_per_stalled_fork", "firing_per_mM_min", "regulators", "yaml_fields")
    KINASE_FIELD_NUMBER: _ClassVar[int]
    SITES_PER_STALLED_FORK_FIELD_NUMBER: _ClassVar[int]
    FIRING_PER_MM_MIN_FIELD_NUMBER: _ClassVar[int]
    REGULATORS_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    kinase: str
    sites_per_stalled_fork: float
    firing_per_mM_min: float
    regulators: _containers.RepeatedCompositeFieldContainer[_regulation_pb2.ReactionRegulator]
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, kinase: _Optional[str] = ..., sites_per_stalled_fork: _Optional[float] = ..., firing_per_mM_min: _Optional[float] = ..., regulators: _Optional[_Iterable[_Union[_regulation_pb2.ReactionRegulator, _Mapping[_Any, _Any]]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class ForkPolymerase(_message.Message):
    __slots__ = ("enzyme", "nucleotide_km_mM", "analog_km_mM", "nucleotide_kcat_per_min", "analog_kcat_per_min", "yaml_fields")
    ENZYME_FIELD_NUMBER: _ClassVar[int]
    NUCLEOTIDE_KM_MM_FIELD_NUMBER: _ClassVar[int]
    ANALOG_KM_MM_FIELD_NUMBER: _ClassVar[int]
    NUCLEOTIDE_KCAT_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    ANALOG_KCAT_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    enzyme: str
    nucleotide_km_mM: float
    analog_km_mM: float
    nucleotide_kcat_per_min: float
    analog_kcat_per_min: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, enzyme: _Optional[str] = ..., nucleotide_km_mM: _Optional[float] = ..., analog_km_mM: _Optional[float] = ..., nucleotide_kcat_per_min: _Optional[float] = ..., analog_kcat_per_min: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class ForkTolerance(_message.Message):
    __slots__ = ("polymerase", "bound_polymerase", "recruitment_per_mM_min", "release_per_min", "tract_bp", "speed_bp_per_min", "regulators", "extension_regulators", "handoff_per_mM_min", "yaml_fields")
    POLYMERASE_FIELD_NUMBER: _ClassVar[int]
    BOUND_POLYMERASE_FIELD_NUMBER: _ClassVar[int]
    RECRUITMENT_PER_MM_MIN_FIELD_NUMBER: _ClassVar[int]
    RELEASE_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    TRACT_BP_FIELD_NUMBER: _ClassVar[int]
    SPEED_BP_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    REGULATORS_FIELD_NUMBER: _ClassVar[int]
    EXTENSION_REGULATORS_FIELD_NUMBER: _ClassVar[int]
    HANDOFF_PER_MM_MIN_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    polymerase: str
    bound_polymerase: str
    recruitment_per_mM_min: float
    release_per_min: float
    tract_bp: float
    speed_bp_per_min: float
    regulators: _containers.RepeatedCompositeFieldContainer[_regulation_pb2.ReactionRegulator]
    extension_regulators: _containers.RepeatedCompositeFieldContainer[_regulation_pb2.ReactionRegulator]
    handoff_per_mM_min: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, polymerase: _Optional[str] = ..., bound_polymerase: _Optional[str] = ..., recruitment_per_mM_min: _Optional[float] = ..., release_per_min: _Optional[float] = ..., tract_bp: _Optional[float] = ..., speed_bp_per_min: _Optional[float] = ..., regulators: _Optional[_Iterable[_Union[_regulation_pb2.ReactionRegulator, _Mapping[_Any, _Any]]]] = ..., extension_regulators: _Optional[_Iterable[_Union[_regulation_pb2.ReactionRegulator, _Mapping[_Any, _Any]]]] = ..., handoff_per_mM_min: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class ForkRepriming(_message.Message):
    __slots__ = ("primase", "fill_enzyme", "recruitment_per_mM_min", "gap_bp", "fill_bp_per_min", "exit_policy", "regulators", "yaml_fields")
    PRIMASE_FIELD_NUMBER: _ClassVar[int]
    FILL_ENZYME_FIELD_NUMBER: _ClassVar[int]
    RECRUITMENT_PER_MM_MIN_FIELD_NUMBER: _ClassVar[int]
    GAP_BP_FIELD_NUMBER: _ClassVar[int]
    FILL_BP_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    EXIT_POLICY_FIELD_NUMBER: _ClassVar[int]
    REGULATORS_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    primase: str
    fill_enzyme: str
    recruitment_per_mM_min: float
    gap_bp: float
    fill_bp_per_min: float
    exit_policy: str
    regulators: _containers.RepeatedCompositeFieldContainer[_regulation_pb2.ReactionRegulator]
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, primase: _Optional[str] = ..., fill_enzyme: _Optional[str] = ..., recruitment_per_mM_min: _Optional[float] = ..., gap_bp: _Optional[float] = ..., fill_bp_per_min: _Optional[float] = ..., exit_policy: _Optional[str] = ..., regulators: _Optional[_Iterable[_Union[_regulation_pb2.ReactionRegulator, _Mapping[_Any, _Any]]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class ForkRemodeling(_message.Message):
    __slots__ = ("remodeler", "restorer", "protector", "bound_protector", "nuclease", "energy_pool", "spent_energy_pool", "reversal_per_mM_min", "restore_per_mM_min", "binding_per_mM_min", "release_per_min", "collapse_per_min", "degradation_bp_per_min", "accessible_bp", "atp_per_reversal", "atp_per_restoration", "nuclease_turnover_per_min", "obstruction", "products", "regulators", "yaml_fields")
    class ProductsEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: str
        def __init__(self, key: _Optional[str] = ..., value: _Optional[str] = ...) -> None: ...
    REMODELER_FIELD_NUMBER: _ClassVar[int]
    RESTORER_FIELD_NUMBER: _ClassVar[int]
    PROTECTOR_FIELD_NUMBER: _ClassVar[int]
    BOUND_PROTECTOR_FIELD_NUMBER: _ClassVar[int]
    NUCLEASE_FIELD_NUMBER: _ClassVar[int]
    ENERGY_POOL_FIELD_NUMBER: _ClassVar[int]
    SPENT_ENERGY_POOL_FIELD_NUMBER: _ClassVar[int]
    REVERSAL_PER_MM_MIN_FIELD_NUMBER: _ClassVar[int]
    RESTORE_PER_MM_MIN_FIELD_NUMBER: _ClassVar[int]
    BINDING_PER_MM_MIN_FIELD_NUMBER: _ClassVar[int]
    RELEASE_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    COLLAPSE_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    DEGRADATION_BP_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    ACCESSIBLE_BP_FIELD_NUMBER: _ClassVar[int]
    ATP_PER_REVERSAL_FIELD_NUMBER: _ClassVar[int]
    ATP_PER_RESTORATION_FIELD_NUMBER: _ClassVar[int]
    NUCLEASE_TURNOVER_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    OBSTRUCTION_FIELD_NUMBER: _ClassVar[int]
    PRODUCTS_FIELD_NUMBER: _ClassVar[int]
    REGULATORS_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    remodeler: str
    restorer: str
    protector: str
    bound_protector: str
    nuclease: str
    energy_pool: str
    spent_energy_pool: str
    reversal_per_mM_min: float
    restore_per_mM_min: float
    binding_per_mM_min: float
    release_per_min: float
    collapse_per_min: float
    degradation_bp_per_min: float
    accessible_bp: float
    atp_per_reversal: float
    atp_per_restoration: float
    nuclease_turnover_per_min: float
    obstruction: str
    products: _containers.ScalarMap[str, str]
    regulators: _containers.RepeatedCompositeFieldContainer[_regulation_pb2.ReactionRegulator]
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, remodeler: _Optional[str] = ..., restorer: _Optional[str] = ..., protector: _Optional[str] = ..., bound_protector: _Optional[str] = ..., nuclease: _Optional[str] = ..., energy_pool: _Optional[str] = ..., spent_energy_pool: _Optional[str] = ..., reversal_per_mM_min: _Optional[float] = ..., restore_per_mM_min: _Optional[float] = ..., binding_per_mM_min: _Optional[float] = ..., release_per_min: _Optional[float] = ..., collapse_per_min: _Optional[float] = ..., degradation_bp_per_min: _Optional[float] = ..., accessible_bp: _Optional[float] = ..., atp_per_reversal: _Optional[float] = ..., atp_per_restoration: _Optional[float] = ..., nuclease_turnover_per_min: _Optional[float] = ..., obstruction: _Optional[str] = ..., products: _Optional[_Mapping[str, str]] = ..., regulators: _Optional[_Iterable[_Union[_regulation_pb2.ReactionRegulator, _Mapping[_Any, _Any]]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class ForkCleavage(_message.Message):
    __slots__ = ("nuclease", "rate_per_mM_min", "turnover_per_min", "regulators", "yaml_fields")
    NUCLEASE_FIELD_NUMBER: _ClassVar[int]
    RATE_PER_MM_MIN_FIELD_NUMBER: _ClassVar[int]
    TURNOVER_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    REGULATORS_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    nuclease: str
    rate_per_mM_min: float
    turnover_per_min: float
    regulators: _containers.RepeatedCompositeFieldContainer[_regulation_pb2.ReactionRegulator]
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, nuclease: _Optional[str] = ..., rate_per_mM_min: _Optional[float] = ..., turnover_per_min: _Optional[float] = ..., regulators: _Optional[_Iterable[_Union[_regulation_pb2.ReactionRegulator, _Mapping[_Any, _Any]]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class ForkTermination(_message.Message):
    __slots__ = ("extension_nt", "extension_per_min", "yaml_fields")
    EXTENSION_NT_FIELD_NUMBER: _ClassVar[int]
    EXTENSION_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    extension_nt: int
    extension_per_min: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, extension_nt: _Optional[int] = ..., extension_per_min: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class DNADamage(_message.Message):
    __slots__ = ("lesion_class", "lesions_per_collapse", "initial_lesions", "lesions_per_min", "repair_per_min", "synthesis_lesions_per_fmol", "analog_lesions_per_fmol", "shortage_lesions_per_fmol", "daughter_fraction", "induction_regulators", "repair_regulators", "yaml_fields")
    LESION_CLASS_FIELD_NUMBER: _ClassVar[int]
    LESIONS_PER_COLLAPSE_FIELD_NUMBER: _ClassVar[int]
    INITIAL_LESIONS_FIELD_NUMBER: _ClassVar[int]
    LESIONS_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    REPAIR_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    SYNTHESIS_LESIONS_PER_FMOL_FIELD_NUMBER: _ClassVar[int]
    ANALOG_LESIONS_PER_FMOL_FIELD_NUMBER: _ClassVar[int]
    SHORTAGE_LESIONS_PER_FMOL_FIELD_NUMBER: _ClassVar[int]
    DAUGHTER_FRACTION_FIELD_NUMBER: _ClassVar[int]
    INDUCTION_REGULATORS_FIELD_NUMBER: _ClassVar[int]
    REPAIR_REGULATORS_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    lesion_class: str
    lesions_per_collapse: float
    initial_lesions: float
    lesions_per_min: float
    repair_per_min: float
    synthesis_lesions_per_fmol: float
    analog_lesions_per_fmol: float
    shortage_lesions_per_fmol: float
    daughter_fraction: float
    induction_regulators: _containers.RepeatedCompositeFieldContainer[_regulation_pb2.ReactionRegulator]
    repair_regulators: _containers.RepeatedCompositeFieldContainer[_regulation_pb2.ReactionRegulator]
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, lesion_class: _Optional[str] = ..., lesions_per_collapse: _Optional[float] = ..., initial_lesions: _Optional[float] = ..., lesions_per_min: _Optional[float] = ..., repair_per_min: _Optional[float] = ..., synthesis_lesions_per_fmol: _Optional[float] = ..., analog_lesions_per_fmol: _Optional[float] = ..., shortage_lesions_per_fmol: _Optional[float] = ..., daughter_fraction: _Optional[float] = ..., induction_regulators: _Optional[_Iterable[_Union[_regulation_pb2.ReactionRegulator, _Mapping[_Any, _Any]]]] = ..., repair_regulators: _Optional[_Iterable[_Union[_regulation_pb2.ReactionRegulator, _Mapping[_Any, _Any]]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class LesionClass(_message.Message):
    __slots__ = ("lesion_class", "lesions_per_collapse", "initial_lesions", "lesions_per_min", "repair_per_min", "synthesis_lesions_per_fmol", "analog_lesions_per_fmol", "shortage_lesions_per_fmol", "daughter_fraction", "induction_regulators", "repair_regulators", "lesions_per_cleavage", "repair_routes", "yaml_fields")
    LESION_CLASS_FIELD_NUMBER: _ClassVar[int]
    LESIONS_PER_COLLAPSE_FIELD_NUMBER: _ClassVar[int]
    INITIAL_LESIONS_FIELD_NUMBER: _ClassVar[int]
    LESIONS_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    REPAIR_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    SYNTHESIS_LESIONS_PER_FMOL_FIELD_NUMBER: _ClassVar[int]
    ANALOG_LESIONS_PER_FMOL_FIELD_NUMBER: _ClassVar[int]
    SHORTAGE_LESIONS_PER_FMOL_FIELD_NUMBER: _ClassVar[int]
    DAUGHTER_FRACTION_FIELD_NUMBER: _ClassVar[int]
    INDUCTION_REGULATORS_FIELD_NUMBER: _ClassVar[int]
    REPAIR_REGULATORS_FIELD_NUMBER: _ClassVar[int]
    LESIONS_PER_CLEAVAGE_FIELD_NUMBER: _ClassVar[int]
    REPAIR_ROUTES_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    lesion_class: str
    lesions_per_collapse: float
    initial_lesions: float
    lesions_per_min: float
    repair_per_min: float
    synthesis_lesions_per_fmol: float
    analog_lesions_per_fmol: float
    shortage_lesions_per_fmol: float
    daughter_fraction: float
    induction_regulators: _containers.RepeatedCompositeFieldContainer[_regulation_pb2.ReactionRegulator]
    repair_regulators: _containers.RepeatedCompositeFieldContainer[_regulation_pb2.ReactionRegulator]
    lesions_per_cleavage: float
    repair_routes: _containers.RepeatedCompositeFieldContainer[LesionRepair]
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, lesion_class: _Optional[str] = ..., lesions_per_collapse: _Optional[float] = ..., initial_lesions: _Optional[float] = ..., lesions_per_min: _Optional[float] = ..., repair_per_min: _Optional[float] = ..., synthesis_lesions_per_fmol: _Optional[float] = ..., analog_lesions_per_fmol: _Optional[float] = ..., shortage_lesions_per_fmol: _Optional[float] = ..., daughter_fraction: _Optional[float] = ..., induction_regulators: _Optional[_Iterable[_Union[_regulation_pb2.ReactionRegulator, _Mapping[_Any, _Any]]]] = ..., repair_regulators: _Optional[_Iterable[_Union[_regulation_pb2.ReactionRegulator, _Mapping[_Any, _Any]]]] = ..., lesions_per_cleavage: _Optional[float] = ..., repair_routes: _Optional[_Iterable[_Union[LesionRepair, _Mapping[_Any, _Any]]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class LesionRepair(_message.Message):
    __slots__ = ("name", "enzyme", "rate_per_min", "turnover_per_min", "phase", "energy_pool", "spent_energy_pool", "energy_per_lesion", "regulators", "yaml_fields")
    NAME_FIELD_NUMBER: _ClassVar[int]
    ENZYME_FIELD_NUMBER: _ClassVar[int]
    RATE_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    TURNOVER_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    PHASE_FIELD_NUMBER: _ClassVar[int]
    ENERGY_POOL_FIELD_NUMBER: _ClassVar[int]
    SPENT_ENERGY_POOL_FIELD_NUMBER: _ClassVar[int]
    ENERGY_PER_LESION_FIELD_NUMBER: _ClassVar[int]
    REGULATORS_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    name: str
    enzyme: str
    rate_per_min: float
    turnover_per_min: float
    phase: int
    energy_pool: str
    spent_energy_pool: str
    energy_per_lesion: float
    regulators: _containers.RepeatedCompositeFieldContainer[_regulation_pb2.ReactionRegulator]
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, name: _Optional[str] = ..., enzyme: _Optional[str] = ..., rate_per_min: _Optional[float] = ..., turnover_per_min: _Optional[float] = ..., phase: _Optional[int] = ..., energy_pool: _Optional[str] = ..., spent_energy_pool: _Optional[str] = ..., energy_per_lesion: _Optional[float] = ..., regulators: _Optional[_Iterable[_Union[_regulation_pb2.ReactionRegulator, _Mapping[_Any, _Any]]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...
