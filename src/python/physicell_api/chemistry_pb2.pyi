from physicell_api import options_pb2 as _options_pb2
from physicell_api import regulation_pb2 as _regulation_pb2
from physicell_api import replication_pb2 as _replication_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import Any as _Any, ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class IntracellularChemistry(_message.Message):
    __slots__ = ("species", "reactions", "substeps", "replication", "dna_damage", "lesion_classes", "molecular_checkpoint", "intrinsic_apoptosis", "record_fluxes", "division_partition", "chromatin", "gene_expression", "mitosis", "yaml_fields")
    SPECIES_FIELD_NUMBER: _ClassVar[int]
    REACTIONS_FIELD_NUMBER: _ClassVar[int]
    SUBSTEPS_FIELD_NUMBER: _ClassVar[int]
    REPLICATION_FIELD_NUMBER: _ClassVar[int]
    DNA_DAMAGE_FIELD_NUMBER: _ClassVar[int]
    LESION_CLASSES_FIELD_NUMBER: _ClassVar[int]
    MOLECULAR_CHECKPOINT_FIELD_NUMBER: _ClassVar[int]
    INTRINSIC_APOPTOSIS_FIELD_NUMBER: _ClassVar[int]
    RECORD_FLUXES_FIELD_NUMBER: _ClassVar[int]
    DIVISION_PARTITION_FIELD_NUMBER: _ClassVar[int]
    CHROMATIN_FIELD_NUMBER: _ClassVar[int]
    GENE_EXPRESSION_FIELD_NUMBER: _ClassVar[int]
    MITOSIS_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    species: _containers.RepeatedCompositeFieldContainer[IntracellularSpecies]
    reactions: _containers.RepeatedCompositeFieldContainer[IntracellularReaction]
    substeps: int
    replication: _replication_pb2.Replication
    dna_damage: _replication_pb2.DNADamage
    lesion_classes: _containers.RepeatedCompositeFieldContainer[_replication_pb2.LesionClass]
    molecular_checkpoint: MolecularCheckpoint
    intrinsic_apoptosis: IntrinsicApoptosis
    record_fluxes: bool
    division_partition: _containers.RepeatedCompositeFieldContainer[DivisionPartition]
    chromatin: _containers.RepeatedCompositeFieldContainer[ChromatinLocus]
    gene_expression: _containers.RepeatedCompositeFieldContainer[GeneExpression]
    mitosis: Mitosis
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, species: _Optional[_Iterable[_Union[IntracellularSpecies, _Mapping[_Any, _Any]]]] = ..., reactions: _Optional[_Iterable[_Union[IntracellularReaction, _Mapping[_Any, _Any]]]] = ..., substeps: _Optional[int] = ..., replication: _Optional[_Union[_replication_pb2.Replication, _Mapping[_Any, _Any]]] = ..., dna_damage: _Optional[_Union[_replication_pb2.DNADamage, _Mapping[_Any, _Any]]] = ..., lesion_classes: _Optional[_Iterable[_Union[_replication_pb2.LesionClass, _Mapping[_Any, _Any]]]] = ..., molecular_checkpoint: _Optional[_Union[MolecularCheckpoint, _Mapping[_Any, _Any]]] = ..., intrinsic_apoptosis: _Optional[_Union[IntrinsicApoptosis, _Mapping[_Any, _Any]]] = ..., record_fluxes: _Optional[bool] = ..., division_partition: _Optional[_Iterable[_Union[DivisionPartition, _Mapping[_Any, _Any]]]] = ..., chromatin: _Optional[_Iterable[_Union[ChromatinLocus, _Mapping[_Any, _Any]]]] = ..., gene_expression: _Optional[_Iterable[_Union[GeneExpression, _Mapping[_Any, _Any]]]] = ..., mitosis: _Optional[_Union[Mitosis, _Mapping[_Any, _Any]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class IntracellularSpecies(_message.Message):
    __slots__ = ("name", "substrate", "initial_fmol", "inventory", "compartment", "yaml_fields")
    class Compartment(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
        __slots__ = ()
        COMPARTMENT_UNSPECIFIED: _ClassVar[IntracellularSpecies.Compartment]
        COMPARTMENT_CELL: _ClassVar[IntracellularSpecies.Compartment]
        COMPARTMENT_NUCLEUS: _ClassVar[IntracellularSpecies.Compartment]
        COMPARTMENT_CYTOPLASM: _ClassVar[IntracellularSpecies.Compartment]
    COMPARTMENT_UNSPECIFIED: IntracellularSpecies.Compartment
    COMPARTMENT_CELL: IntracellularSpecies.Compartment
    COMPARTMENT_NUCLEUS: IntracellularSpecies.Compartment
    COMPARTMENT_CYTOPLASM: IntracellularSpecies.Compartment
    class InventoryEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: float
        def __init__(self, key: _Optional[str] = ..., value: _Optional[float] = ...) -> None: ...
    NAME_FIELD_NUMBER: _ClassVar[int]
    SUBSTRATE_FIELD_NUMBER: _ClassVar[int]
    INITIAL_FMOL_FIELD_NUMBER: _ClassVar[int]
    INVENTORY_FIELD_NUMBER: _ClassVar[int]
    COMPARTMENT_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    name: str
    substrate: str
    initial_fmol: float
    inventory: _containers.ScalarMap[str, float]
    compartment: IntracellularSpecies.Compartment
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, name: _Optional[str] = ..., substrate: _Optional[str] = ..., initial_fmol: _Optional[float] = ..., inventory: _Optional[_Mapping[str, float]] = ..., compartment: _Optional[_Union[IntracellularSpecies.Compartment, str]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class IntracellularReaction(_message.Message):
    __slots__ = ("name", "reactants", "products", "law", "rate", "driver", "half_mM", "inhibitor", "catalyst", "inhibition_half_mM", "area_um2", "external", "phase", "generation", "cycle_state", "regulators", "yaml_fields")
    class Law(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
        __slots__ = ()
        LAW_UNSPECIFIED: _ClassVar[IntracellularReaction.Law]
        LAW_CONSTANT: _ClassVar[IntracellularReaction.Law]
        LAW_FIRST_ORDER: _ClassVar[IntracellularReaction.Law]
        LAW_SATURATION: _ClassVar[IntracellularReaction.Law]
        LAW_MASS_ACTION: _ClassVar[IntracellularReaction.Law]
        LAW_ENZYME: _ClassVar[IntracellularReaction.Law]
        LAW_PERMEATION: _ClassVar[IntracellularReaction.Law]
    LAW_UNSPECIFIED: IntracellularReaction.Law
    LAW_CONSTANT: IntracellularReaction.Law
    LAW_FIRST_ORDER: IntracellularReaction.Law
    LAW_SATURATION: IntracellularReaction.Law
    LAW_MASS_ACTION: IntracellularReaction.Law
    LAW_ENZYME: IntracellularReaction.Law
    LAW_PERMEATION: IntracellularReaction.Law
    class CycleState(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
        __slots__ = ()
        CYCLE_STATE_UNSPECIFIED: _ClassVar[IntracellularReaction.CycleState]
        CYCLE_STATE_QUIESCENT: _ClassVar[IntracellularReaction.CycleState]
        CYCLE_STATE_CYCLING: _ClassVar[IntracellularReaction.CycleState]
    CYCLE_STATE_UNSPECIFIED: IntracellularReaction.CycleState
    CYCLE_STATE_QUIESCENT: IntracellularReaction.CycleState
    CYCLE_STATE_CYCLING: IntracellularReaction.CycleState
    class ReactantsEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: float
        def __init__(self, key: _Optional[str] = ..., value: _Optional[float] = ...) -> None: ...
    class ProductsEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: float
        def __init__(self, key: _Optional[str] = ..., value: _Optional[float] = ...) -> None: ...
    NAME_FIELD_NUMBER: _ClassVar[int]
    REACTANTS_FIELD_NUMBER: _ClassVar[int]
    PRODUCTS_FIELD_NUMBER: _ClassVar[int]
    LAW_FIELD_NUMBER: _ClassVar[int]
    RATE_FIELD_NUMBER: _ClassVar[int]
    DRIVER_FIELD_NUMBER: _ClassVar[int]
    HALF_MM_FIELD_NUMBER: _ClassVar[int]
    INHIBITOR_FIELD_NUMBER: _ClassVar[int]
    CATALYST_FIELD_NUMBER: _ClassVar[int]
    INHIBITION_HALF_MM_FIELD_NUMBER: _ClassVar[int]
    AREA_UM2_FIELD_NUMBER: _ClassVar[int]
    EXTERNAL_FIELD_NUMBER: _ClassVar[int]
    PHASE_FIELD_NUMBER: _ClassVar[int]
    GENERATION_FIELD_NUMBER: _ClassVar[int]
    CYCLE_STATE_FIELD_NUMBER: _ClassVar[int]
    REGULATORS_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    name: str
    reactants: _containers.ScalarMap[str, float]
    products: _containers.ScalarMap[str, float]
    law: IntracellularReaction.Law
    rate: float
    driver: str
    half_mM: float
    inhibitor: str
    catalyst: str
    inhibition_half_mM: float
    area_um2: float
    external: bool
    phase: int
    generation: int
    cycle_state: IntracellularReaction.CycleState
    regulators: _containers.RepeatedCompositeFieldContainer[_regulation_pb2.ReactionRegulator]
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, name: _Optional[str] = ..., reactants: _Optional[_Mapping[str, float]] = ..., products: _Optional[_Mapping[str, float]] = ..., law: _Optional[_Union[IntracellularReaction.Law, str]] = ..., rate: _Optional[float] = ..., driver: _Optional[str] = ..., half_mM: _Optional[float] = ..., inhibitor: _Optional[str] = ..., catalyst: _Optional[str] = ..., inhibition_half_mM: _Optional[float] = ..., area_um2: _Optional[float] = ..., external: _Optional[bool] = ..., phase: _Optional[int] = ..., generation: _Optional[int] = ..., cycle_state: _Optional[_Union[IntracellularReaction.CycleState, str]] = ..., regulators: _Optional[_Iterable[_Union[_regulation_pb2.ReactionRegulator, _Mapping[_Any, _Any]]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class MolecularCheckpoint(_message.Message):
    __slots__ = ("phase", "next_phase", "activity", "pause_mM", "resume_mM", "commit_mM", "mode", "yaml_fields")
    class Mode(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
        __slots__ = ()
        MODE_UNSPECIFIED: _ClassVar[MolecularCheckpoint.Mode]
        MODE_MOLECULAR: _ClassVar[MolecularCheckpoint.Mode]
        MODE_GATED_CLOCK: _ClassVar[MolecularCheckpoint.Mode]
    MODE_UNSPECIFIED: MolecularCheckpoint.Mode
    MODE_MOLECULAR: MolecularCheckpoint.Mode
    MODE_GATED_CLOCK: MolecularCheckpoint.Mode
    PHASE_FIELD_NUMBER: _ClassVar[int]
    NEXT_PHASE_FIELD_NUMBER: _ClassVar[int]
    ACTIVITY_FIELD_NUMBER: _ClassVar[int]
    PAUSE_MM_FIELD_NUMBER: _ClassVar[int]
    RESUME_MM_FIELD_NUMBER: _ClassVar[int]
    COMMIT_MM_FIELD_NUMBER: _ClassVar[int]
    MODE_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    phase: int
    next_phase: int
    activity: str
    pause_mM: float
    resume_mM: float
    commit_mM: float
    mode: MolecularCheckpoint.Mode
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, phase: _Optional[int] = ..., next_phase: _Optional[int] = ..., activity: _Optional[str] = ..., pause_mM: _Optional[float] = ..., resume_mM: _Optional[float] = ..., commit_mM: _Optional[float] = ..., mode: _Optional[_Union[MolecularCheckpoint.Mode, str]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class IntrinsicApoptosis(_message.Message):
    __slots__ = ("pore", "mitochondrial_c", "cytosolic_c", "apaf", "loaded_apaf", "pro9", "active9", "pro3", "active3", "mitochondrial_fraction", "cytosolic_fraction", "conductance_um3_per_pore_min", "assembly_per_mM_min", "activation9_per_mM_min", "activation3_per_mM_min", "apaf_subunits", "cleavage_target", "cleavage_per_mM_min", "mode", "target_sites", "pore_counting", "caspase9_timer", "yaml_fields")
    class Mode(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
        __slots__ = ()
        MODE_UNSPECIFIED: _ClassVar[IntrinsicApoptosis.Mode]
        MODE_OBSERVE: _ClassVar[IntrinsicApoptosis.Mode]
        MODE_LAST_SITE_CLEAVAGE: _ClassVar[IntrinsicApoptosis.Mode]
    MODE_UNSPECIFIED: IntrinsicApoptosis.Mode
    MODE_OBSERVE: IntrinsicApoptosis.Mode
    MODE_LAST_SITE_CLEAVAGE: IntrinsicApoptosis.Mode
    class PoreCounting(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
        __slots__ = ()
        PORE_COUNTING_UNSPECIFIED: _ClassVar[IntrinsicApoptosis.PoreCounting]
        PORE_COUNTING_CONTINUOUS: _ClassVar[IntrinsicApoptosis.PoreCounting]
        PORE_COUNTING_WHOLE: _ClassVar[IntrinsicApoptosis.PoreCounting]
        PORE_COUNTING_STOCHASTIC: _ClassVar[IntrinsicApoptosis.PoreCounting]
    PORE_COUNTING_UNSPECIFIED: IntrinsicApoptosis.PoreCounting
    PORE_COUNTING_CONTINUOUS: IntrinsicApoptosis.PoreCounting
    PORE_COUNTING_WHOLE: IntrinsicApoptosis.PoreCounting
    PORE_COUNTING_STOCHASTIC: IntrinsicApoptosis.PoreCounting
    PORE_FIELD_NUMBER: _ClassVar[int]
    MITOCHONDRIAL_C_FIELD_NUMBER: _ClassVar[int]
    CYTOSOLIC_C_FIELD_NUMBER: _ClassVar[int]
    APAF_FIELD_NUMBER: _ClassVar[int]
    LOADED_APAF_FIELD_NUMBER: _ClassVar[int]
    PRO9_FIELD_NUMBER: _ClassVar[int]
    ACTIVE9_FIELD_NUMBER: _ClassVar[int]
    PRO3_FIELD_NUMBER: _ClassVar[int]
    ACTIVE3_FIELD_NUMBER: _ClassVar[int]
    MITOCHONDRIAL_FRACTION_FIELD_NUMBER: _ClassVar[int]
    CYTOSOLIC_FRACTION_FIELD_NUMBER: _ClassVar[int]
    CONDUCTANCE_UM3_PER_PORE_MIN_FIELD_NUMBER: _ClassVar[int]
    ASSEMBLY_PER_MM_MIN_FIELD_NUMBER: _ClassVar[int]
    ACTIVATION9_PER_MM_MIN_FIELD_NUMBER: _ClassVar[int]
    ACTIVATION3_PER_MM_MIN_FIELD_NUMBER: _ClassVar[int]
    APAF_SUBUNITS_FIELD_NUMBER: _ClassVar[int]
    CLEAVAGE_TARGET_FIELD_NUMBER: _ClassVar[int]
    CLEAVAGE_PER_MM_MIN_FIELD_NUMBER: _ClassVar[int]
    MODE_FIELD_NUMBER: _ClassVar[int]
    TARGET_SITES_FIELD_NUMBER: _ClassVar[int]
    PORE_COUNTING_FIELD_NUMBER: _ClassVar[int]
    CASPASE9_TIMER_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    pore: str
    mitochondrial_c: str
    cytosolic_c: str
    apaf: str
    loaded_apaf: str
    pro9: str
    active9: str
    pro3: str
    active3: str
    mitochondrial_fraction: float
    cytosolic_fraction: float
    conductance_um3_per_pore_min: float
    assembly_per_mM_min: float
    activation9_per_mM_min: float
    activation3_per_mM_min: float
    apaf_subunits: int
    cleavage_target: str
    cleavage_per_mM_min: float
    mode: IntrinsicApoptosis.Mode
    target_sites: int
    pore_counting: IntrinsicApoptosis.PoreCounting
    caspase9_timer: Caspase9Timer
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, pore: _Optional[str] = ..., mitochondrial_c: _Optional[str] = ..., cytosolic_c: _Optional[str] = ..., apaf: _Optional[str] = ..., loaded_apaf: _Optional[str] = ..., pro9: _Optional[str] = ..., active9: _Optional[str] = ..., pro3: _Optional[str] = ..., active3: _Optional[str] = ..., mitochondrial_fraction: _Optional[float] = ..., cytosolic_fraction: _Optional[float] = ..., conductance_um3_per_pore_min: _Optional[float] = ..., assembly_per_mM_min: _Optional[float] = ..., activation9_per_mM_min: _Optional[float] = ..., activation3_per_mM_min: _Optional[float] = ..., apaf_subunits: _Optional[int] = ..., cleavage_target: _Optional[str] = ..., cleavage_per_mM_min: _Optional[float] = ..., mode: _Optional[_Union[IntrinsicApoptosis.Mode, str]] = ..., target_sites: _Optional[int] = ..., pore_counting: _Optional[_Union[IntrinsicApoptosis.PoreCounting, str]] = ..., caspase9_timer: _Optional[_Union[Caspase9Timer, _Mapping[_Any, _Any]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class Caspase9Timer(_message.Message):
    __slots__ = ("released9", "release_per_min", "yaml_fields")
    RELEASED9_FIELD_NUMBER: _ClassVar[int]
    RELEASE_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    released9: str
    release_per_min: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, released9: _Optional[str] = ..., release_per_min: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class DivisionPartition(_message.Message):
    __slots__ = ("name", "pools", "fraction", "shares", "mode", "orientation", "yaml_fields")
    class Mode(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
        __slots__ = ()
        MODE_UNSPECIFIED: _ClassVar[DivisionPartition.Mode]
        MODE_FIXED_FRACTION: _ClassVar[DivisionPartition.Mode]
        MODE_EMPIRICAL: _ClassVar[DivisionPartition.Mode]
        MODE_BINOMIAL: _ClassVar[DivisionPartition.Mode]
    MODE_UNSPECIFIED: DivisionPartition.Mode
    MODE_FIXED_FRACTION: DivisionPartition.Mode
    MODE_EMPIRICAL: DivisionPartition.Mode
    MODE_BINOMIAL: DivisionPartition.Mode
    class Orientation(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
        __slots__ = ()
        ORIENTATION_UNSPECIFIED: _ClassVar[DivisionPartition.Orientation]
        ORIENTATION_RANDOM_SISTER: _ClassVar[DivisionPartition.Orientation]
    ORIENTATION_UNSPECIFIED: DivisionPartition.Orientation
    ORIENTATION_RANDOM_SISTER: DivisionPartition.Orientation
    NAME_FIELD_NUMBER: _ClassVar[int]
    POOLS_FIELD_NUMBER: _ClassVar[int]
    FRACTION_FIELD_NUMBER: _ClassVar[int]
    SHARES_FIELD_NUMBER: _ClassVar[int]
    MODE_FIELD_NUMBER: _ClassVar[int]
    ORIENTATION_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    name: str
    pools: _containers.RepeatedScalarFieldContainer[str]
    fraction: float
    shares: _containers.RepeatedCompositeFieldContainer[_options_pb2.NumberMap]
    mode: DivisionPartition.Mode
    orientation: DivisionPartition.Orientation
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, name: _Optional[str] = ..., pools: _Optional[_Iterable[str]] = ..., fraction: _Optional[float] = ..., shares: _Optional[_Iterable[_Union[_options_pb2.NumberMap, _Mapping[_Any, _Any]]]] = ..., mode: _Optional[_Union[DivisionPartition.Mode, str]] = ..., orientation: _Optional[_Union[DivisionPartition.Orientation, str]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class ChromatinLocus(_message.Message):
    __slots__ = ("name", "transcription", "initial_accessible", "initial_reversible", "initial_persistent", "write_per_min", "lock_per_min", "reopen_per_min", "erase_per_min", "accessible_output", "reversible_output", "persistent_output", "maintenance", "writer", "eraser", "yaml_fields")
    NAME_FIELD_NUMBER: _ClassVar[int]
    TRANSCRIPTION_FIELD_NUMBER: _ClassVar[int]
    INITIAL_ACCESSIBLE_FIELD_NUMBER: _ClassVar[int]
    INITIAL_REVERSIBLE_FIELD_NUMBER: _ClassVar[int]
    INITIAL_PERSISTENT_FIELD_NUMBER: _ClassVar[int]
    WRITE_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    LOCK_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    REOPEN_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    ERASE_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    ACCESSIBLE_OUTPUT_FIELD_NUMBER: _ClassVar[int]
    REVERSIBLE_OUTPUT_FIELD_NUMBER: _ClassVar[int]
    PERSISTENT_OUTPUT_FIELD_NUMBER: _ClassVar[int]
    MAINTENANCE_FIELD_NUMBER: _ClassVar[int]
    WRITER_FIELD_NUMBER: _ClassVar[int]
    ERASER_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    name: str
    transcription: _containers.RepeatedScalarFieldContainer[str]
    initial_accessible: float
    initial_reversible: float
    initial_persistent: float
    write_per_min: float
    lock_per_min: float
    reopen_per_min: float
    erase_per_min: float
    accessible_output: float
    reversible_output: float
    persistent_output: float
    maintenance: float
    writer: _containers.RepeatedCompositeFieldContainer[_regulation_pb2.ReactionRegulator]
    eraser: _containers.RepeatedCompositeFieldContainer[_regulation_pb2.ReactionRegulator]
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, name: _Optional[str] = ..., transcription: _Optional[_Iterable[str]] = ..., initial_accessible: _Optional[float] = ..., initial_reversible: _Optional[float] = ..., initial_persistent: _Optional[float] = ..., write_per_min: _Optional[float] = ..., lock_per_min: _Optional[float] = ..., reopen_per_min: _Optional[float] = ..., erase_per_min: _Optional[float] = ..., accessible_output: _Optional[float] = ..., reversible_output: _Optional[float] = ..., persistent_output: _Optional[float] = ..., maintenance: _Optional[float] = ..., writer: _Optional[_Iterable[_Union[_regulation_pb2.ReactionRegulator, _Mapping[_Any, _Any]]]] = ..., eraser: _Optional[_Iterable[_Union[_regulation_pb2.ReactionRegulator, _Mapping[_Any, _Any]]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class GeneExpression(_message.Message):
    __slots__ = ("transcript", "synthesis", "decay", "initial_molecules", "on_rate_per_min", "off_rate_per_min", "initial", "daughter", "daughter_fraction", "yaml_fields")
    class Initial(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
        __slots__ = ()
        INITIAL_UNSPECIFIED: _ClassVar[GeneExpression.Initial]
        INITIAL_ON: _ClassVar[GeneExpression.Initial]
        INITIAL_OFF: _ClassVar[GeneExpression.Initial]
        INITIAL_STATIONARY: _ClassVar[GeneExpression.Initial]
    INITIAL_UNSPECIFIED: GeneExpression.Initial
    INITIAL_ON: GeneExpression.Initial
    INITIAL_OFF: GeneExpression.Initial
    INITIAL_STATIONARY: GeneExpression.Initial
    class Daughter(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
        __slots__ = ()
        DAUGHTER_UNSPECIFIED: _ClassVar[GeneExpression.Daughter]
        DAUGHTER_INHERIT: _ClassVar[GeneExpression.Daughter]
        DAUGHTER_STATIONARY: _ClassVar[GeneExpression.Daughter]
    DAUGHTER_UNSPECIFIED: GeneExpression.Daughter
    DAUGHTER_INHERIT: GeneExpression.Daughter
    DAUGHTER_STATIONARY: GeneExpression.Daughter
    TRANSCRIPT_FIELD_NUMBER: _ClassVar[int]
    SYNTHESIS_FIELD_NUMBER: _ClassVar[int]
    DECAY_FIELD_NUMBER: _ClassVar[int]
    INITIAL_MOLECULES_FIELD_NUMBER: _ClassVar[int]
    ON_RATE_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    OFF_RATE_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    INITIAL_FIELD_NUMBER: _ClassVar[int]
    DAUGHTER_FIELD_NUMBER: _ClassVar[int]
    DAUGHTER_FRACTION_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    transcript: str
    synthesis: str
    decay: str
    initial_molecules: int
    on_rate_per_min: float
    off_rate_per_min: float
    initial: GeneExpression.Initial
    daughter: GeneExpression.Daughter
    daughter_fraction: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, transcript: _Optional[str] = ..., synthesis: _Optional[str] = ..., decay: _Optional[str] = ..., initial_molecules: _Optional[int] = ..., on_rate_per_min: _Optional[float] = ..., off_rate_per_min: _Optional[float] = ..., initial: _Optional[_Union[GeneExpression.Initial, str]] = ..., daughter: _Optional[_Union[GeneExpression.Daughter, str]] = ..., daughter_fraction: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class Mitosis(_message.Message):
    __slots__ = ("phase", "reference_units", "attachment_per_min", "detachment_per_min", "merotelic_probability", "correction_per_min", "nondisjunction_probability", "daughter_gain_probability", "cytokinesis_failure_probability", "attachment_regulators", "merotely_regulators", "correction_regulators", "failure_regulators", "slippage", "yaml_fields")
    PHASE_FIELD_NUMBER: _ClassVar[int]
    REFERENCE_UNITS_FIELD_NUMBER: _ClassVar[int]
    ATTACHMENT_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    DETACHMENT_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    MEROTELIC_PROBABILITY_FIELD_NUMBER: _ClassVar[int]
    CORRECTION_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    NONDISJUNCTION_PROBABILITY_FIELD_NUMBER: _ClassVar[int]
    DAUGHTER_GAIN_PROBABILITY_FIELD_NUMBER: _ClassVar[int]
    CYTOKINESIS_FAILURE_PROBABILITY_FIELD_NUMBER: _ClassVar[int]
    ATTACHMENT_REGULATORS_FIELD_NUMBER: _ClassVar[int]
    MEROTELY_REGULATORS_FIELD_NUMBER: _ClassVar[int]
    CORRECTION_REGULATORS_FIELD_NUMBER: _ClassVar[int]
    FAILURE_REGULATORS_FIELD_NUMBER: _ClassVar[int]
    SLIPPAGE_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    phase: int
    reference_units: int
    attachment_per_min: float
    detachment_per_min: float
    merotelic_probability: float
    correction_per_min: float
    nondisjunction_probability: float
    daughter_gain_probability: float
    cytokinesis_failure_probability: float
    attachment_regulators: _containers.RepeatedCompositeFieldContainer[_regulation_pb2.ReactionRegulator]
    merotely_regulators: _containers.RepeatedCompositeFieldContainer[_regulation_pb2.ReactionRegulator]
    correction_regulators: _containers.RepeatedCompositeFieldContainer[_regulation_pb2.ReactionRegulator]
    failure_regulators: _containers.RepeatedCompositeFieldContainer[_regulation_pb2.ReactionRegulator]
    slippage: MitoticSlippage
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, phase: _Optional[int] = ..., reference_units: _Optional[int] = ..., attachment_per_min: _Optional[float] = ..., detachment_per_min: _Optional[float] = ..., merotelic_probability: _Optional[float] = ..., correction_per_min: _Optional[float] = ..., nondisjunction_probability: _Optional[float] = ..., daughter_gain_probability: _Optional[float] = ..., cytokinesis_failure_probability: _Optional[float] = ..., attachment_regulators: _Optional[_Iterable[_Union[_regulation_pb2.ReactionRegulator, _Mapping[_Any, _Any]]]] = ..., merotely_regulators: _Optional[_Iterable[_Union[_regulation_pb2.ReactionRegulator, _Mapping[_Any, _Any]]]] = ..., correction_regulators: _Optional[_Iterable[_Union[_regulation_pb2.ReactionRegulator, _Mapping[_Any, _Any]]]] = ..., failure_regulators: _Optional[_Iterable[_Union[_regulation_pb2.ReactionRegulator, _Mapping[_Any, _Any]]]] = ..., slippage: _Optional[_Union[MitoticSlippage, _Mapping[_Any, _Any]]] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...

class MitoticSlippage(_message.Message):
    __slots__ = ("cyclin", "below_mM", "yaml_fields")
    CYCLIN_FIELD_NUMBER: _ClassVar[int]
    BELOW_MM_FIELD_NUMBER: _ClassVar[int]
    YAML_FIELDS_FIELD_NUMBER: _ClassVar[int]
    cyclin: str
    below_mM: float
    yaml_fields: _options_pb2.YamlFields
    def __init__(self, cyclin: _Optional[str] = ..., below_mM: _Optional[float] = ..., yaml_fields: _Optional[_Union[_options_pb2.YamlFields, _Mapping[_Any, _Any]]] = ...) -> None: ...
