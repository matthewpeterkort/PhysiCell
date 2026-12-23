"""Configure intracellular reactions and replication in minutes and femtomoles."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from math import fsum, isfinite
from sys import float_info
from typing import Any, Literal

from .biology import _read_bool
from .fork_response import (
    ForkCleavage,
    ForkPolymerase,
    ForkRemodeling,
    ForkRepriming,
    ForkTermination,
    ForkTolerance,
    validate_routes,
)

_ROUTES = ("polymerase", "tolerance", "repriming", "remodeling", "cleavage", "termination")


def _substeps(value):
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    if type(value) is not int or not 1 <= value <= 1024:
        raise ValueError("Chemistry substeps must be an integer from 1 through 1024")
    return value


def _phase(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 255:
        raise ValueError("Expected a nonnegative integer live phase index up to 255")
    return value


def _read_phase(value: str | int) -> int:
    return _phase(int(value) if isinstance(value, str) else value)


@dataclass(frozen=True, kw_only=True)
class ReactionRegulator:
    """One activating or inhibiting Hill response. Half is in the source's stated units."""

    source: Literal["species", "substrate", "pressure", "replication_stress", "dna_damage", "lesion", "stalled_forks", "inherited_loci", "membrane_contacts", "maintenance_shortfall", "basal_traction", "unattached_units", "chromosome_imbalance", "missegregated_units"]
    name: str | None = None
    effect: Literal["activate", "inhibit"]
    half: float
    units: str
    hill: float

    def __post_init__(self):
        units = {"species": "mM", "substrate": self.units, "pressure": "none",
                 "replication_stress": "none", "dna_damage": "lesions", "lesion": "lesions", "stalled_forks": "forks",
                 "inherited_loci": "loci", "membrane_contacts": "cells", "basal_traction": "pN", "maintenance_shortfall": "none",
                 "unattached_units": "groups", "chromosome_imbalance": "groups", "missegregated_units": "groups"}
        if not self.units or units.get(self.source) != self.units:
            raise ValueError(f"Invalid regulator source or units for {self.source}")
        if (self.source in {"species", "substrate", "lesion"}) != (self.name is not None) or self.name == "":
            raise ValueError("Only species, substrate and lesion regulators require a name")
        if self.effect not in ("activate", "inhibit") or not all(isfinite(x) and x > 0 for x in (self.half, self.hill)):
            raise ValueError("Regulation requires an effect, a positive half and a positive Hill exponent")

    @classmethod
    def _read(cls, row: Mapping[str, Any]) -> ReactionRegulator:
        return cls(**{**row, "half": float(row["half"]), "hill": float(row["hill"])})


@dataclass(frozen=True, kw_only=True)
class DNADamage:
    """Expected lesions per cell. Replication yields use realized synthesis, analog and shortfall amounts."""

    lesion_class: str | None = None
    lesions_per_collapse: float = 0
    initial_lesions: float = 0
    lesions_per_min: float = 0
    repair_per_min: float = 0
    synthesis_lesions_per_fmol: float = 0
    analog_lesions_per_fmol: float = 0
    shortage_lesions_per_fmol: float = 0
    daughter_fraction: float = 0.5
    induction_regulators: Sequence[ReactionRegulator] = ()
    repair_regulators: Sequence[ReactionRegulator] = ()

    def __post_init__(self):
        rates = (self.initial_lesions, self.lesions_per_min, self.repair_per_min, self.synthesis_lesions_per_fmol,
                 self.analog_lesions_per_fmol, self.shortage_lesions_per_fmol, self.lesions_per_collapse)
        if self.lesions_per_collapse and not self.lesion_class:
            raise ValueError("Collapse-linked damage requires a named lesion_class")
        if not 0 <= self.daughter_fraction <= 1 or not all(isfinite(x) and x >= 0 for x in rates):
            raise ValueError("Invalid DNA lesion count, rate, yield or daughter fraction")
        if (self.induction_regulators and not self.lesions_per_min) or (self.repair_regulators and not self.repair_per_min):
            raise ValueError("DNA damage regulators require the corresponding positive rate")

    @classmethod
    def _read(cls, row: Mapping[str, Any]) -> DNADamage:
        return cls(**{
            key: tuple(ReactionRegulator._read(item) for item in value)
            if key in ("induction_regulators", "repair_regulators") else value if key == "lesion_class" else float(value)
            for key, value in row.items()
        })


@dataclass(frozen=True, kw_only=True)
class LesionRepair:
    """Competing first-order repair with a shared enzyme turnover limit."""

    name: str
    enzyme: str
    rate_per_min: float
    turnover_per_min: float
    phase: int | None = None
    energy_pool: str | None = None
    spent_energy_pool: str | None = None
    energy_per_lesion: float | None = None
    regulators: Sequence[ReactionRegulator] = ()

    def __post_init__(self):
        _rates(self, ("name", "enzyme", "energy_pool", "spent_energy_pool", "regulators"))
        if not self.name or not self.enzyme:
            raise ValueError("Repair requires a name and enzyme")
        if self.phase is not None:
            _phase(self.phase)
        if any(v is not None for v in (self.energy_pool, self.spent_energy_pool, self.energy_per_lesion)):
            if (not self.energy_pool or not self.spent_energy_pool or not self.energy_per_lesion
                    or self.energy_pool == self.spent_energy_pool):
                raise ValueError("Specify distinct repair carriers and positive cost")

    @classmethod
    def _read(cls, row):
        values = dict(row)
        for key in ("rate_per_min", "turnover_per_min", "energy_per_lesion", "phase"):
            if isinstance(values.get(key), str):
                values[key] = int(values[key]) if key == "phase" else float(values[key])
        values["regulators"] = tuple(ReactionRegulator._read(r) for r in row.get("regulators", ()))
        return cls(**values)


@dataclass(frozen=True, kw_only=True)
class LesionClass(DNADamage):
    lesion_class: str
    daughter_fraction: float
    lesions_per_cleavage: float = 0
    repair_routes: Sequence[LesionRepair] = ()

    def __post_init__(self):
        super().__post_init__()
        if (not self.lesion_class or isinstance(self.lesions_per_cleavage, bool)
                or not isfinite(self.lesions_per_cleavage) or self.lesions_per_cleavage < 0
                or len({r.name for r in self.repair_routes}) != len(self.repair_routes)):
            raise ValueError("Expected a named lesion class, finite yields and distinct repair routes")

    @classmethod
    def _read(cls, row):
        values = dict(row)
        routes = tuple(LesionRepair._read(r) for r in values.pop("repair_routes", ()))
        if "daughter_fraction" not in values:
            raise ValueError("Specify a daughter fraction for each lesion class")
        return replace(super()._read(values), repair_routes=routes)


@dataclass(frozen=True, kw_only=True)
class MolecularCheckpoint:
    """Control a single live transition with the concentration of an active intracellular species."""

    phase: int
    next_phase: int
    activity: str
    pause_mM: float
    resume_mM: float
    commit_mM: float
    mode: Literal["molecular", "gated_clock"]

    def __post_init__(self):
        if _phase(self.phase) == _phase(self.next_phase) or not self.activity:
            raise ValueError("A molecular checkpoint needs distinct phases and an activity species")
        if not 0 <= self.pause_mM < self.resume_mM <= self.commit_mM or not isfinite(self.commit_mM):
            raise ValueError("Expected 0 <= pause_mM < resume_mM <= commit_mM")
        if self.mode not in ("molecular", "gated_clock"):
            raise ValueError("Checkpoint mode must be molecular or gated_clock")

    @classmethod
    def _read(cls, row: Mapping[str, Any]) -> MolecularCheckpoint:
        values = dict(row)
        for key in ("phase", "next_phase"):
            values[key] = _read_phase(row[key])
        for key in ("pause_mM", "resume_mM", "commit_mM"):
            values[key] = float(row[key])
        return cls(**values)


@dataclass(frozen=True, kw_only=True)
class IntracellularSpecies:
    """An amount in fmol. The compartment selects the volume for concentration reads."""

    name: str
    substrate: str | None = None
    initial_fmol: float | None = None
    inventory: Mapping[str, float] = field(default_factory=dict)
    compartment: Literal["cell", "nucleus", "cytoplasm"] | None = None

    def __post_init__(self):
        if self.compartment not in (None, "cell", "nucleus", "cytoplasm"):
            raise ValueError(f"Unknown compartment for {self.name}")
        if self.substrate is not None and self.compartment is not None:
            raise ValueError("Membrane aliases cannot redefine their compartment")

    @classmethod
    def _read(cls, row: Mapping[str, Any]) -> IntracellularSpecies:
        values = dict(row)
        if "initial_fmol" in values:
            if isinstance(values["initial_fmol"], bool):
                raise ValueError("initial_fmol must be a numeric amount")
            values["initial_fmol"] = float(values["initial_fmol"])
        if "inventory" in values:
            if any(isinstance(value, bool) for value in values["inventory"].values()):
                raise ValueError("inventory weights must be numeric")
            values["inventory"] = {key: float(value) for key, value in values["inventory"].items()}
        return cls(**values)


@dataclass(frozen=True, kw_only=True)
class IntracellularReaction:
    """A rate and its stoichiometry, with optional concentration-based inhibition.

    Constant and saturation rates are in fmol/min. First-order rates are in 1/min.
    Mass action rates are in 1/(mM min) for two partners, including a homodimer.
    An enzyme rate is its turnover per minute per active catalyst molecule.
    Permeation uses a directional permeability in um/min and a fixed area_um2 per cell.
    An external reaction can add to or remove from a declared inventory.
    """

    name: str
    reactants: Mapping[str, float] = field(default_factory=dict)
    products: Mapping[str, float] = field(default_factory=dict)
    law: Literal["constant", "first_order", "saturation", "mass_action", "enzyme", "permeation"] = "constant"
    rate: float
    driver: str | None = None
    half_mM: float | None = None
    inhibitor: str | None = None
    catalyst: str | None = None
    inhibition_half_mM: float | None = None
    area_um2: float | None = None
    external: bool = False
    phase: int | None = None
    generation: int | None = None
    cycle_state: Literal["quiescent", "cycling"] | None = None
    regulators: Sequence[ReactionRegulator] = ()

    def __post_init__(self):
        if self.phase is not None:
            _phase(self.phase)
        if self.generation is not None:
            _count(self.generation, minimum=0)
        if self.cycle_state not in (None, "quiescent", "cycling"):
            raise ValueError("Expected cycling or quiescent for cycle_state")
        if self.law not in ("constant", "first_order", "saturation", "mass_action", "enzyme", "permeation"):
            raise ValueError("Invalid reaction law")
        if self.law == "permeation":
            if (self.area_um2 is None or not isfinite(self.area_um2) or self.area_um2 <= 0
                    or not isfinite(self.rate) or self.rate < 0 or self.external or self.half_mM is not None
                    or not self.driver or self.reactants != {self.driver: 1} or tuple(self.products.values()) != (1,)):
                raise ValueError("Permeation requires a permeability, positive area_um2 and a unit transfer")
        elif self.area_um2 is not None:
            raise ValueError("area_um2 requires permeation")
        if self.law == "enzyme":
            if (not self.catalyst or self.catalyst in self.reactants or self.catalyst in self.products
                    or self.driver not in self.reactants or self.half_mM is None or not isfinite(self.half_mM)
                    or self.half_mM <= 0 or not isfinite(self.rate) or self.rate < 0):
                raise ValueError("Enzyme kinetics require turnover, catalyst, a consumed driver and positive Km")
        elif self.catalyst is not None:
            raise ValueError("Only enzyme kinetics accept a catalyst")
        if self.law == "mass_action" and (
            self.driver is not None or self.half_mM is not None or tuple(self.reactants.values()) not in ((1, 1), (2,))
            or not isfinite(self.rate) or self.rate < 0
        ):
            raise ValueError("Mass action needs two unit reactants or two copies and a nonnegative rate without a driver")

    @classmethod
    def _read(cls, row: Mapping[str, Any]) -> IntracellularReaction:
        values = dict(row)
        for key in ("rate", "half_mM", "inhibition_half_mM", "area_um2"):
            if key in values:
                values[key] = float(values[key])
        for key in ("reactants", "products"):
            if key in values:
                values[key] = {name: float(value) for name, value in values[key].items()}
        if "external" in values:
            values["external"] = _read_bool("external", values["external"])
        if "phase" in values:
            values["phase"] = _read_phase(values["phase"])
        if isinstance(values.get("generation"), str):
            values["generation"] = int(values["generation"])
        if "regulators" in values:
            values["regulators"] = tuple(ReactionRegulator._read(item) for item in values["regulators"])
        return cls(**values)


@dataclass(frozen=True, kw_only=True)
class OriginLicensing:
    """Count prepared sites from a conserved helicase pool loaded during G1."""

    free_helicase: str
    loaded_helicase: str
    helicases_per_origin: int
    minimum_loaded_origins: int
    limit_loading: bool = False

    def __post_init__(self):
        if not isinstance(self.limit_loading, bool):
            raise ValueError("limit_loading must be boolean")
        _count(self.helicases_per_origin)
        _count(self.minimum_loaded_origins, minimum=0)
        if not self.free_helicase or not self.loaded_helicase or self.free_helicase == self.loaded_helicase:
            raise ValueError("Origin licensing needs distinct free and loaded helicase pools")

    @classmethod
    def _read(cls, row):
        values = _kinetic_values(row, {"free_helicase", "loaded_helicase", "limit_loading"},
                                 {"helicases_per_origin", "minimum_loaded_origins"})
        if "limit_loading" in row:
            values["limit_loading"] = _read_bool("limit_loading", row["limit_loading"])
        return cls(**values)

    def validate_pools(self, species, reactions, forks):
        pools = {s.name: s for s in species if s.substrate is None and s.inventory}
        free, bound = pools.get(self.free_helicase), pools.get(self.loaded_helicase)
        if free is None or bound is None or free.inventory != bound.inventory:
            raise ValueError("Origin licensing needs internal pools with equal helicase inventories")
        if self.limit_loading:
            if sum(self.loaded_helicase in r.products for r in reactions) != 1:
                raise ValueError("Physical origin capacity requires a single loading reaction")
            if (bound.initial_fmol or 0) > forks.licensed_origins * self.helicases_per_origin / 602214076:
                raise ValueError("Initial loading exceeds physical origin capacity")
        if (bound.initial_fmol or 0) * 602214076 / self.helicases_per_origin < forks.initial_fired_origins:
            raise ValueError("Initial fired origins exceed the loaded helicase supply")
        for reaction in reactions:
            if self.loaded_helicase in reaction.reactants or (self.loaded_helicase in reaction.products and
                    (reaction.external or reaction.phase != forks.entry_phase)):
                raise ValueError("Loaded helicase requires conserved loading in the entry phase")


@dataclass(frozen=True, kw_only=True)
class ForkRecovery:
    """Separate transitions from substrate shortage and analog blockage."""

    shortage_restart_per_min: float
    shortage_collapse_per_min: float = 0
    analog_repair_per_min: float = 0
    analog_collapse_per_min: float = 0
    excised_analog: str | None = None
    repair_regulators: Sequence[ReactionRegulator] = ()

    def __post_init__(self):
        _rates(self, ("excised_analog", "repair_regulators"))
        if self.excised_analog is not None and (
                not isinstance(self.excised_analog, str) or not self.excised_analog.strip()):
            raise ValueError("Excised analog must name a product pool")
        if bool(self.analog_repair_per_min) != bool(self.excised_analog) or (
                self.repair_regulators and not self.analog_repair_per_min):
            raise ValueError("Analog repair requires a positive rate and a product pool")
        if any(r.source == "maintenance_shortfall" for r in self.repair_regulators):
            raise ValueError("Maintenance shortfall can regulate translation capacity only")

    @classmethod
    def _read(cls, row):
        values = _kinetic_values(row, ("excised_analog", "repair_regulators"), set())
        values["repair_regulators"] = tuple(ReactionRegulator._read(r) for r in row.get("repair_regulators", ()))
        return cls(**values)


@dataclass(frozen=True, kw_only=True)
class DormantOrigins:
    """Spare licenses accessible near stalled forks, with an independent S-phase firing route."""

    kinase: str
    sites_per_stalled_fork: float
    firing_per_mM_min: float
    regulators: Sequence[ReactionRegulator] = ()

    def __post_init__(self):
        _rates(self, ("kinase", "regulators"))
        if not isinstance(self.kinase, str) or not self.kinase.strip():
            raise ValueError("Dormant origins require a kinase")
        if not self.sites_per_stalled_fork or not self.firing_per_mM_min:
            raise ValueError("Dormant origins require positive sites per stalled fork and firing rate")
        if any(r.source == "maintenance_shortfall" for r in self.regulators):
            raise ValueError("Maintenance shortfall can regulate translation capacity only")

    @classmethod
    def _read(cls, row):
        values = _kinetic_values(row, ("kinase", "regulators"), set())
        values["regulators"] = tuple(ReactionRegulator._read(r) for r in row.get("regulators", ()))
        return cls(**values)


@dataclass(frozen=True, kw_only=True)
class ReplicationForks:
    """Licensed origins, fork speed, incorporation-linked stops and tract carryover."""

    entry_phase: int
    licensed_origins: int
    template_bp: float
    nucleotides_per_bp: float
    speed_bp_per_min: float
    stall_per_min: float
    restart_per_min: float
    initial_fired_origins: int = 0
    licensing_kinase: str | None = None
    early_kinase: str | None = None
    late_kinase: str | None = None
    phosphorylation_per_mM_min: float | None = None
    dephosphorylation_per_min: float | None = None
    initial_phosphorylated: float | None = None
    early_firing_per_mM_min: float = 0
    late_firing_per_mM_min: float = 0
    stall_per_analog: float = 0
    collapse_per_min: float = 0
    bp_per_collapse: float = 0
    gap_fill_bp_per_min: float | None = None
    daughter_fraction: float | None = None
    origin_licensing: OriginLicensing | None = None
    firing_regulators: Sequence[ReactionRegulator] = ()
    max_concurrent_forks: int | None = None
    additional_nucleotides_per_bp: Mapping[str, float] | None = None
    restart_regulators: Sequence[ReactionRegulator] = ()
    collapse_regulators: Sequence[ReactionRegulator] = ()
    recovery: ForkRecovery | None = None
    dormant_origins: DormantOrigins | None = None
    label_at_min: float | None = None
    polymerase: ForkPolymerase | None = None
    tolerance: ForkTolerance | None = None
    repriming: ForkRepriming | None = None
    remodeling: ForkRemodeling | None = None
    cleavage: ForkCleavage | None = None
    termination: ForkTermination | None = None

    def __post_init__(self):
        _phase(self.entry_phase)
        _count(self.licensed_origins)
        _count(self.initial_fired_origins, minimum=0)
        if self.max_concurrent_forks is not None:
            _count(self.max_concurrent_forks, minimum=max(2, 2 * self.initial_fired_origins))
        _rates(self, (*_KINASES, *_FORK_REGULATORS, "origin_licensing", "additional_nucleotides_per_bp", "recovery", "dormant_origins", *_ROUTES))
        if self.tolerance and self.tolerance.handoff_per_mM_min is not None and not self.polymerase:
            raise ValueError("Handoff requires a replicative polymerase")
        if self.origin_licensing and self.origin_licensing.minimum_loaded_origins > self.licensed_origins:
            raise ValueError("Origin licensing checkpoint exceeds the number of sites")
        if any(r.source == "maintenance_shortfall" for name in _FORK_REGULATORS for r in getattr(self, name)):
            raise ValueError("Maintenance shortfall can regulate translation capacity only")
        if (self.restart_regulators and not self.restart_per_min) or (self.collapse_regulators and not self.collapse_per_min):
            raise ValueError("Fork restart and collapse regulators require a positive corresponding rate")
        if (self.initial_fired_origins > self.licensed_origins or self.template_bp <= 0
                or not 0 < self.nucleotides_per_bp <= 2 or self.speed_bp_per_min <= 0
                or self.stall_per_analog > 1 or (self.initial_phosphorylated or 0) > 1):
            raise ValueError("Invalid replication fork count, speed, template or fraction")
        if self.additional_nucleotides_per_bp is not None:
            requirements = self.additional_nucleotides_per_bp
            if not isinstance(requirements, Mapping) or any(
                not isinstance(pool, str) or not pool.strip() or isinstance(amount, bool)
                or not isinstance(amount, (int, float)) or not isfinite(amount) or not 0 < amount <= 2
                for pool, amount in requirements.items()
            ):
                raise ValueError("Additional nucleotide requirements must name pools and positive bases per bp")
            if self.nucleotides_per_bp + fsum(requirements.values()) > 2 + 8 * float_info.epsilon:
                raise ValueError("Copying both strands requires at most two nucleotides per template bp")
        early = bool(self.early_firing_per_mM_min)
        late = bool(self.late_firing_per_mM_min)
        kinetics = (self.phosphorylation_per_mM_min, self.dephosphorylation_per_min, self.initial_phosphorylated)
        if (not (early or late) or early != bool(self.licensing_kinase) or early != bool(self.early_kinase)
                or late != bool(self.late_kinase) or (early and None in kinetics) or (not early and any(kinetics))):
            raise ValueError("Specify the kinase pools and kinetics of each origin firing route")
        if (self.recovery and not self.stall_per_analog
                and (self.recovery.analog_repair_per_min or self.recovery.analog_collapse_per_min)):
            raise ValueError("Analog fork recovery requires an enabled analog stall")
        if self.can_collapse:
            if not (self.bp_per_collapse and self.gap_fill_bp_per_min is not None
                    and self.daughter_fraction is not None and self.daughter_fraction <= 1):
                raise ValueError("Collapse requires tract length, gap filling and partition")
        elif self.bp_per_collapse or self.gap_fill_bp_per_min or self.daughter_fraction not in (None, 0.5):
            raise ValueError("Tract carryover requires fork collapse")

    @property
    def can_collapse(self):
        return bool(self.collapse_per_min or self.cleavage and self.cleavage.rate_per_mM_min
                    or self.remodeling and self.remodeling.collapse_per_min or self.recovery and (
            self.recovery.shortage_collapse_per_min or self.recovery.analog_collapse_per_min))

    @property
    def target_fmol(self):
        return self.template_bp * self.nucleotides_per_bp / 602214076

    @classmethod
    def _read(cls, row):
        values = _kinetic_values(row, (*_KINASES, *_FORK_REGULATORS, "origin_licensing",
                                      "additional_nucleotides_per_bp", "recovery", "dormant_origins", *_ROUTES),
                                 {"entry_phase", "licensed_origins", "initial_fired_origins", "max_concurrent_forks"})
        if isinstance(extra := values.get("additional_nucleotides_per_bp"), Mapping):
            values["additional_nucleotides_per_bp"] = {
                k: float(v) if isinstance(v, str) else v for k, v in extra.items()
            }
        if "origin_licensing" in values:
            values["origin_licensing"] = OriginLicensing._read(values["origin_licensing"])
        if "polymerase" in values:
            values["polymerase"] = ForkPolymerase._read(values["polymerase"])
        if "tolerance" in values:
            values["tolerance"] = ForkTolerance._read(values["tolerance"])
        if "repriming" in values:
            values["repriming"] = ForkRepriming._read(values["repriming"])
        if "cleavage" in values:
            values["cleavage"] = ForkCleavage._read(values["cleavage"])
        if "termination" in values:
            values["termination"] = ForkTermination._read(values["termination"])
        if "remodeling" in values:
            values["remodeling"] = ForkRemodeling._read(values["remodeling"])
        if "dormant_origins" in values:
            values["dormant_origins"] = DormantOrigins._read(values["dormant_origins"])
        if "recovery" in values:
            values["recovery"] = ForkRecovery._read(values["recovery"])
        for name in _FORK_REGULATORS:
            values[name] = tuple(ReactionRegulator._read(r) for r in row.get(name, ()))
        return cls(**values)


_KINASES = ("licensing_kinase", "early_kinase", "late_kinase")
_FORK_REGULATORS = ("firing_regulators", "restart_regulators", "collapse_regulators")
_PROTEINS = ("pore", "mitochondrial_c", "cytosolic_c", "apaf", "loaded_apaf", "pro9", "active9", "pro3", "active3")


def _count(value, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= 2**24:
        raise ValueError(f"Expected a whole count between {minimum} and 2^24")


def _rates(config, labels):
    for key, value in asdict(config).items():
        if key not in labels and value is not None and (isinstance(value, bool) or not isfinite(value) or value < 0):
            raise ValueError(f"Invalid nonnegative quantity {key}")


def _kinetic_values(row, labels, integers):
    return {k: v if k in labels else (int(v) if isinstance(v, str) else v) if k in integers else float(v)
            for k, v in row.items()}


@dataclass(frozen=True, kw_only=True)
class Caspase9Timer:
    """Release processed caspase-9 from bound active9 to an inactive pool."""

    released9: str
    release_per_min: float

    def __post_init__(self):
        _rates(self, ("released9",))
        if not isinstance(self.released9, str) or not self.released9.strip() or not self.release_per_min:
            raise ValueError("Caspase-9 timer requires a released pool and a positive release rate")


@dataclass(frozen=True, kw_only=True)
class IntrinsicApoptosis:
    """Compartment transfer and proteolysis. Only last_site_cleavage requests death."""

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
    mode: Literal["observe", "last_site_cleavage"]
    target_sites: int | None = None
    pore_counting: Literal["continuous", "whole", "stochastic"] | None = None
    caspase9_timer: Caspase9Timer | None = None

    def __post_init__(self):
        _count(self.apaf_subunits)
        _rates(self, (*_PROTEINS, "cleavage_target", "mode", "pore_counting", "caspase9_timer"))
        if self.pore_counting not in (None, "continuous", "whole", "stochastic"):
            raise ValueError("pore_counting requires continuous, whole or stochastic")
        if (not self.cleavage_target or not self.mitochondrial_fraction or not self.cytosolic_fraction
                or self.mitochondrial_fraction + self.cytosolic_fraction > 1):
            raise ValueError("Invalid apoptosis compartments or cleavage target")
        if self.mode == "last_site_cleavage":
            _count(self.target_sites)
        elif self.mode != "observe" or self.target_sites is not None:
            raise ValueError("Declare target_sites only for last_site_cleavage")

    def validate_assembly(self, chemistry):
        if self.pore_counting != "stochastic":
            return
        pore = self.pore
        amount = next(s.initial_fmol for s in chemistry.species if s.name == pore) or 0
        molecules = amount * 602_214_076
        if (molecules > 1_000_000 or abs(molecules - round(molecules)) > 1e-8
                or any(pore in rule.pools for rule in chemistry.division_partition)):
            raise ValueError("Stochastic pores require whole initial molecules and automatic binomial partition")
        sources = [r for r in chemistry.reactions if pore in r.products]
        sinks = [r for r in chemistry.reactions if pore in r.reactants]
        if (len(sources) != 1 or len(sinks) != 1 or sources[0].law != "mass_action"
                or sources[0].products != {pore: 1} or sinks[0].law != "first_order"
                or sinks[0].driver != pore or sinks[0].reactants != {pore: 1}
                or sources[0].reactants != sinks[0].products):
            raise ValueError("Stochastic pores need one binary association and its first-order reverse")

    def validate_pools(self, species):
        pools = {s.name: s.inventory for s in species if s.substrate is None and s.inventory}
        names = [getattr(self, key) for key in _PROTEINS]
        if self.caspase9_timer:
            names.append(self.caspase9_timer.released9)
        if len(set(names)) != len(names) or not set(names) <= pools.keys():
            raise ValueError("Intrinsic apoptosis requires distinct, inventoried protein pools")
        combined = dict(pools[self.cytosolic_c])
        for key, amount in pools[self.apaf].items():
            combined[key] = combined.get(key, 0) + amount
        active9 = dict(pools[self.pro9])
        if self.caspase9_timer:
            if pools[self.caspase9_timer.released9] != active9:
                raise ValueError("Released caspase-9 must preserve the procaspase inventory")
            for key, amount in combined.items():
                active9[key] = active9.get(key, 0) + self.apaf_subunits * amount
        if (pools[self.mitochondrial_c] != pools[self.cytosolic_c] or combined != pools[self.loaded_apaf]
                or active9 != pools[self.active9] or pools[self.pro3] != pools[self.active3]):
            raise ValueError("Intrinsic apoptosis transfer would violate protein inventory")

    @classmethod
    def _read(cls, row):
        values = _kinetic_values(row, (*_PROTEINS, "cleavage_target", "mode", "pore_counting", "caspase9_timer"),
                                 {"apaf_subunits", "target_sites"})
        if "caspase9_timer" in values:
            values["caspase9_timer"] = Caspase9Timer(**_kinetic_values(values["caspase9_timer"], ("released9",), set()))
        return cls(**values)


@dataclass(frozen=True, kw_only=True)
class Replication:
    """Gate a cycle exit on completed replication and a stress checkpoint."""

    phase: int
    exit_phase: int
    nucleotide: str
    target_fmol: float | None = None
    rate_fmol_per_min: float | None = None
    forks: ReplicationForks | None = None
    analog: str | None = None
    analog_weight: float | None = None
    stress_per_fmol: float = 0
    shortage_stress_per_fmol: float = 0
    repair_per_min: float = 0
    arrest_threshold: float = 0
    recovery_threshold: float | None = None
    death_rate_per_stress: float = 0
    initial_progress: float = 0
    initial_stress: float = 0

    def __post_init__(self):
        if _phase(self.phase) == _phase(self.exit_phase) or not self.nucleotide or self.analog == self.nucleotide:
            raise ValueError("Replication needs distinct phases and precursor pools")
        if not 0 <= self.initial_progress <= 1:
            raise ValueError("Invalid initial replication progress")
        if self.forks is None:
            if any(x is None or not isfinite(x) or x <= 0 for x in (self.target_fmol, self.rate_fmol_per_min)):
                raise ValueError("Replication requires positive capacity and speed")
        elif (self.target_fmol is not None or self.rate_fmol_per_min is not None
              or self.forks.entry_phase == self.phase or (self.forks.stall_per_analog and not self.analog)
              or (self.initial_progress and not self.forks.initial_fired_origins)):
            raise ValueError("Fork-based replication derives capacity and needs compatible phases and pools")
        elif self.forks.polymerase and (not self.analog or self.analog_weight not in (None, 1)):
            raise ValueError("Polymerase competition requires an analog and excludes non-unit analog_weight")

    @classmethod
    def _read(cls, row: Mapping[str, Any]) -> Replication:
        values = dict(row)
        for key, value in row.items():
            if key in {"phase", "exit_phase"}:
                values[key] = int(value)
            elif key == "forks":
                values[key] = ReplicationForks._read(value)
            elif key not in {"analog", "nucleotide"}:
                values[key] = float(value)
        return cls(**values)


_SPINDLE_REGULATORS = ("attachment_regulators", "merotely_regulators", "correction_regulators", "failure_regulators")


@dataclass(frozen=True, kw_only=True)
class MitoticSlippage:
    """Exit an unsatisfied checkpoint if the specified cyclin falls below this whole-cell concentration."""

    cyclin: str
    below_mM: float

    def __post_init__(self):
        _rates(self, ("cyclin",))
        if not isinstance(self.cyclin, str) or not self.cyclin.strip() or not self.below_mM:
            raise ValueError("Slippage needs a named cyclin and positive threshold in mM")


@dataclass(frozen=True, kw_only=True)
class Mitosis:
    """One kinetochore attachment and segregation decision per equal-sized template group."""

    phase: int
    reference_units: int
    attachment_per_min: float
    detachment_per_min: float
    merotelic_probability: float
    correction_per_min: float
    nondisjunction_probability: float
    daughter_gain_probability: float
    cytokinesis_failure_probability: float
    attachment_regulators: Sequence[ReactionRegulator] = ()
    merotely_regulators: Sequence[ReactionRegulator] = ()
    correction_regulators: Sequence[ReactionRegulator] = ()
    failure_regulators: Sequence[ReactionRegulator] = ()
    slippage: MitoticSlippage | None = None

    def __post_init__(self):
        _phase(self.phase)
        _count(self.reference_units)
        _rates(self, (*_SPINDLE_REGULATORS, "slippage"))
        if self.reference_units > 2**23 or self.phase == 0:
            raise ValueError("Mitosis needs a positive exit phase and representable chromosome group count")
        if any(value > 1 for value in (self.merotelic_probability, self.nondisjunction_probability,
                                      self.daughter_gain_probability, self.cytokinesis_failure_probability)):
            raise ValueError("Mitotic probabilities must be in [0, 1]")
        if self.slippage is not None and not isinstance(self.slippage, MitoticSlippage):
            raise ValueError("Expected MitoticSlippage")

    def validate(self, chemistry):
        s = chemistry.replication
        gate = chemistry.molecular_checkpoint
        if (not s or not s.phase or s.exit_phase != s.phase + 1 or self.phase < s.exit_phase
                or (gate and gate.phase == self.phase)):
            raise ValueError("Mitosis requires replication and a final division phase with an independent gate")
        if self.slippage and self.slippage.cyclin not in {s.name for s in chemistry.species if s.substrate is None}:
            raise ValueError("Slippage requires an internal cyclin pool")

    def regulators(self):
        return tuple(item for group in _SPINDLE_REGULATORS for item in getattr(self, group))

    @classmethod
    def _read(cls, row):
        try:
            if any(isinstance(value, bool) for value in row.values()):
                raise ValueError("Mitotic controls require numeric values")
            values = _kinetic_values(row, (*_SPINDLE_REGULATORS, "slippage"), {"phase", "reference_units"})
            if "slippage" in values:
                values["slippage"] = MitoticSlippage(**_kinetic_values(values["slippage"], ("cyclin",), set()))
            for group in _SPINDLE_REGULATORS:
                values[group] = tuple(ReactionRegulator._read(item) for item in row.get(group, ()))
            return cls(**values)
        except (TypeError, AttributeError) as exc:
            raise ValueError(f"Invalid mitosis configuration: {exc}") from exc


@dataclass(frozen=True, kw_only=True)
class DivisionPartition:
    """Partition named pools together at division under one inheritance law."""

    name: str
    pools: Sequence[str]
    fraction: float | None = None
    shares: Sequence[Mapping[str, float]] = ()
    mode: Literal["fixed_fraction", "empirical", "binomial"] = "fixed_fraction"
    orientation: Literal["random_sister"] = "random_sister"

    def __post_init__(self):
        if (not isinstance(self.name, str) or not self.name.strip() or not self.pools or isinstance(self.pools, str)
                or any(not isinstance(pool, str) or not pool.strip() for pool in self.pools)
                or len(set(self.pools)) != len(self.pools) or self.mode not in ("fixed_fraction", "empirical", "binomial")
                or self.orientation != "random_sister"):
            raise ValueError("Invalid division_partition rule")
        object.__setattr__(self, "pools", tuple(self.pools))
        if self.mode == "fixed_fraction":
            if (isinstance(self.fraction, bool) or not isinstance(self.fraction, (int, float))
                    or not isfinite(self.fraction) or not 0 <= self.fraction <= 1 or self.shares):
                raise ValueError("fixed_fraction requires one fraction and does not accept empirical shares")
        elif self.mode == "empirical":
            if self.fraction is not None or not self.shares or isinstance(self.shares, (str, bytes)):
                raise ValueError("empirical partition requires share rows and no fixed fraction")
            normalized = []
            for row in self.shares:
                if not isinstance(row, Mapping) or set(row) != set(self.pools):
                    raise ValueError("Each empirical share row must define every partition pool exactly once")
                if any(isinstance(row[pool], bool) for pool in self.pools):
                    raise ValueError("Empirical daughter shares must be numeric fractions")
                shares = {pool: float(row[pool]) for pool in self.pools}
                if not all(isfinite(value) and 0 <= value <= 1 for value in shares.values()):
                    raise ValueError("Empirical daughter shares must be finite fractions in [0, 1]")
                normalized.append(shares)
            object.__setattr__(self, "shares", tuple(normalized))
        elif self.fraction is not None or self.shares or len(self.pools) != 1:
            raise ValueError("binomial partition requires one pool and does not accept share fractions")

    @classmethod
    def _read(cls, row):
        values = dict(row)
        if isinstance(values.get("fraction"), str):
            values["fraction"] = float(values["fraction"])
        if "shares" in values:
            values["shares"] = tuple(dict(share) for share in values["shares"])
        return cls(**values)


@dataclass(frozen=True, kw_only=True)
class ChromatinLocus:
    """A conserved occupancy over accessible, reversible and persistent states."""

    name: str
    transcription: Sequence[str]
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
    writer: Sequence[ReactionRegulator] = ()
    eraser: Sequence[ReactionRegulator] = ()

    def __post_init__(self):
        _rates(self, ("name", "transcription", "writer", "eraser"))
        total = self.initial_accessible + self.initial_reversible + self.initial_persistent
        if (not isinstance(self.name, str) or not self.name or not self.transcription
                or isinstance(self.transcription, str) or abs(total - 1) > 1e-9 or self.maintenance > 1):
            raise ValueError("Invalid chromatin name, transcription, occupancy or maintenance")

    @classmethod
    def _read(cls, row):
        values = _kinetic_values(row, ("name", "transcription", "writer", "eraser"), set())
        for group in ("writer", "eraser"):
            values[group] = tuple(ReactionRegulator._read(signal) for signal in row.get(group, ()))
        return cls(**values)


@dataclass(frozen=True, kw_only=True)
class GeneExpression:
    """Switch a named transcription reaction and partition discrete transcripts at division."""

    transcript: str
    synthesis: str
    decay: str
    initial_molecules: int
    on_rate_per_min: float
    off_rate_per_min: float
    initial: Literal["on", "off", "stationary"]
    daughter: Literal["inherit", "stationary"]
    daughter_fraction: float

    def __post_init__(self):
        _count(self.initial_molecules, minimum=0)
        if self.initial_molecules > 1_000_000:
            raise ValueError("Transcript count exceeds one million molecules")
        for value in (self.transcript, self.synthesis, self.decay):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Gene expression needs named transcript, synthesis and decay")
        for value in (self.on_rate_per_min, self.off_rate_per_min, self.daughter_fraction):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
                raise ValueError("Promoter switching rates and daughter fraction must be finite and nonnegative")
        if (self.daughter_fraction > 1 or not isfinite(self.on_rate_per_min + self.off_rate_per_min)
                or self.initial not in ("on", "off", "stationary")
                or self.daughter not in ("inherit", "stationary")
                or (self.on_rate_per_min + self.off_rate_per_min == 0
                    and "stationary" in (self.initial, self.daughter))):
            raise ValueError("Invalid promoter state or inheritance")

    @classmethod
    def _read(cls, row):
        values = dict(row)
        for key in ("on_rate_per_min", "off_rate_per_min", "daughter_fraction", "initial_molecules"):
            if isinstance(values.get(key), str):
                values[key] = (int if key == "initial_molecules" else float)(values[key])
        try:
            return cls(**values)
        except TypeError as exc:
            raise ValueError(f"Invalid gene_expression entry: {exc}") from exc

    def validate(self, chemistry):
        name = self.transcript
        species = next((s for s in chemistry.species if s.name == name), None)
        if (not species or species.substrate is not None or species.initial_fmol not in (None, 0)
                or name in chemistry.continuous_pools() or any(name in r.pools for r in chemistry.division_partition)):
            raise ValueError(f"Transcript needs a dedicated internal pool initialized by gene_expression: {name}")
        reactions = {r.name: r for r in chemistry.reactions}
        make, lose = reactions.get(self.synthesis), reactions.get(self.decay)
        if (not make or not lose or make.law != "constant" or make.products.get(name) != 1
                or name in make.reactants or lose.law != "first_order" or lose.driver != name
                or lose.reactants != {name: 1} or name in lose.products
                or any(name in r.reactants or name in r.products for r in chemistry.reactions
                       if r.name not in (self.synthesis, self.decay))):
            raise ValueError(f"Invalid or competing transcript synthesis or decay reaction for {name}")
        for rate in (make.rate, lose.rate):
            if isinstance(rate, bool) or not isfinite(rate) or rate < 0:
                raise ValueError("Transcription and decay need finite nonnegative rates")


@dataclass(frozen=True, kw_only=True)
class IntracellularChemistry:
    """Species and reactions scoped to a cell type."""

    species: Sequence[IntracellularSpecies]
    reactions: Sequence[IntracellularReaction] = ()
    substeps: int = 1
    replication: Replication | None = None
    dna_damage: DNADamage | None = None
    lesion_classes: Sequence[LesionClass] = ()
    molecular_checkpoint: MolecularCheckpoint | None = None
    intrinsic_apoptosis: IntrinsicApoptosis | None = None
    record_fluxes: bool = False
    division_partition: Sequence[DivisionPartition] = ()
    chromatin: Sequence[ChromatinLocus] = ()
    gene_expression: Sequence[GeneExpression] = ()
    mitosis: Mitosis | None = None

    def continuous_pools(self):
        """Pools with continuous consumption outside the ordinary reaction list."""
        mechanisms = {pool for cls in self.lesion_classes for route in cls.repair_routes
                      for pool in (route.energy_pool, route.spent_energy_pool, route.enzyme) if pool}
        if self.replication:
            mechanisms.update((self.replication.nucleotide, self.replication.analog))
            if self.replication.forks:
                mechanisms.update(self.replication.forks.additional_nucleotides_per_bp or ())
        if self.intrinsic_apoptosis:
            mechanisms.update(getattr(self.intrinsic_apoptosis, key) for key in _PROTEINS)
            mechanisms.add(self.intrinsic_apoptosis.cleavage_target)
            if timer := self.intrinsic_apoptosis.caspase9_timer:
                mechanisms.add(timer.released9)
        if self.replication and self.replication.forks and (loading := self.replication.forks.origin_licensing):
            mechanisms.update((loading.free_helicase, loading.loaded_helicase))
        return mechanisms

    def __post_init__(self):
        object.__setattr__(self, "substeps", _substeps(self.substeps))
        names = {item.name for item in self.species}
        if len(names) != len(self.species):
            raise ValueError("Duplicate intracellular species")
        measures = {item.name: item.compartment or "cell" for item in self.species}
        aliases = [item.substrate for item in self.species if item.substrate is not None]
        if len(set(aliases)) != len(aliases):
            raise ValueError("Duplicate membrane alias")
        internal = {item.name for item in self.species if item.substrate is None}
        inventories = {s.name: s.inventory for s in self.species}
        for reaction in self.reactions:
            if reaction.law == "permeation":
                source, target = reaction.driver, next(iter(reaction.products))
                if ({measures.get(source), measures.get(target)} != {"nucleus", "cytoplasm"}
                        or not inventories[source] or inventories[source] != inventories[target]):
                    raise ValueError(f"Permeation needs distinct local compartments with matching inventory in {reaction.name}")
            if reaction.law == "mass_action" and len({measures.get(k) for k in reaction.reactants}) > 1:
                raise ValueError(f"Mass-action reactants must share one compartment in {reaction.name}")
        damage = self.dna_damage
        gate = self.molecular_checkpoint
        forks = self.replication.forks if self.replication else None
        if self.division_partition:
            allowed = {s.name for s in self.species if s.substrate is None}
            if forks and (loading := forks.origin_licensing):
                allowed.difference_update((loading.free_helicase, loading.loaded_helicase))
            assigned = [pool for rule in self.division_partition for pool in rule.pools]
            if (len(assigned) != len(set(assigned)) or set(assigned) - allowed
                    or len({r.name for r in self.division_partition}) != len(self.division_partition)):
                raise ValueError("Invalid, reserved or duplicate division_partition pool or rule")
            species_by_name = {item.name: item for item in self.species}
            for rule in self.division_partition:
                if rule.mode != "binomial":
                    continue
                pool = rule.pools[0]
                item = species_by_name[pool]
                if isinstance(item.initial_fmol, bool):
                    raise ValueError(f"Binomial partition requires a numeric initial amount for {pool}")
                count = (item.initial_fmol or 0) * 602_214_076
                if (not isfinite(count) or count < 0 or count > 9_007_199_254_740_991
                        or abs(count - round(count)) > 1e-8):
                    raise ValueError(f"Binomial partition requires an integral initial molecule count for {pool}")
                if any(isinstance(value, bool) or not isfinite(value) or value < 0 or value != round(value)
                       for value in item.inventory.values()):
                    raise ValueError(f"Binomial partition requires integral molecular inventory for {pool}")
                if pool in self.continuous_pools():
                    raise ValueError(f"Binomial partition requires a pool outside other intracellular mechanisms: {pool}")
                used = any(pool in reaction.reactants or pool in reaction.products or
                           pool in (reaction.driver, reaction.inhibitor, reaction.catalyst)
                           for reaction in self.reactions)
                if used:
                    raise ValueError(f"Binomial partition requires an independent pool with no continuous reactions: {pool}")
        if forks:
            internal = {s.name for s in self.species if s.substrate is None}
            extra = set(forks.additional_nucleotides_per_bp or ())
            if extra - internal or extra.intersection((self.replication.nucleotide, self.replication.analog)):
                raise ValueError("Additional nucleotides require distinct internal pools separate from the primary and analog")
            if (gate and gate.phase == forks.entry_phase) or any(getattr(forks, key) not in internal | {None} for key in _KINASES):
                raise ValueError("Origin firing needs internal kinases and exclusive entry control")
            if forks.origin_licensing:
                forks.origin_licensing.validate_pools(self.species, self.reactions, forks)
        if self.intrinsic_apoptosis:
            self.intrinsic_apoptosis.validate_pools(self.species)
            self.intrinsic_apoptosis.validate_assembly(self)
            if (self.intrinsic_apoptosis.mode == "last_site_cleavage"
                    and self.replication and self.replication.death_rate_per_stress):
                raise ValueError("Execution conflicts with a competing stress hazard")
        if gate:
            if gate.activity not in {item.name for item in self.species if item.substrate is None}:
                raise ValueError(f"Checkpoint activity requires an internal species: {gate.activity}")
            if self.replication:
                post = gate.phase == self.replication.exit_phase and gate.next_phase != self.replication.phase
                if not post and (forks or gate.next_phase != self.replication.phase):
                    raise ValueError("Molecular checkpoint conflicts with replication entry or exit")
        if self.gene_expression:
            genes = self.gene_expression
            if (len({g.transcript for g in genes}) != len(genes)
                    or len({name for g in genes for name in (g.synthesis, g.decay)}) != 2 * len(genes)):
                raise ValueError("A transcript or counted reaction can only belong to one gene")
            for gene in genes:
                gene.validate(self)
        regulators = [item for reaction in self.reactions for item in reaction.regulators]
        if self.mitosis:
            self.mitosis.validate(self)
            regulators.extend(self.mitosis.regulators())
        assigned = set()
        if len({c.name for c in self.chromatin}) != len(self.chromatin):
            raise ValueError("Duplicate chromatin locus")
        for locus in self.chromatin:
            signals = (*locus.writer, *locus.eraser)
            regulators.extend(signals)
            for target in locus.transcription:
                rx = next((r for r in self.reactions if r.name == target), None)
                if (target in assigned or not rx or not rx.products or
                        set(rx.products) - {s.name for s in self.species if s.substrate is None} or
                        any(r.source == "species" and r.name in rx.products for r in signals)):
                    raise ValueError(f"Invalid, duplicate or circular transcription target {target}")
                assigned.add(target)
        if forks:
            for name in _FORK_REGULATORS:
                regulators.extend(getattr(forks, name))
            regulators.extend(validate_routes(self))
            if dormant := forks.dormant_origins:
                if dormant.kinase not in internal:
                    raise ValueError("Dormant origins require an internal kinase")
                regulators.extend(dormant.regulators)
            if recovery := forks.recovery:
                regulators.extend(recovery.repair_regulators)
                if product := recovery.excised_analog:
                    internal = {s.name: s.inventory for s in self.species if s.substrate is None}
                    analog = self.replication.analog
                    if (product in {analog, self.replication.nucleotide, *(forks.additional_nucleotides_per_bp or ())}
                            or not internal.get(analog) or internal.get(product) != internal.get(analog)):
                        raise ValueError("Excised analog requires a distinct internal pool with the analog inventory")
        for reaction in self.reactions:
            if reaction.catalyst and reaction.catalyst not in internal:
                raise ValueError("An enzyme requires an internal catalyst pool")
            if reaction.cycle_state and (
                not gate or (reaction.cycle_state == "quiescent" and reaction.phase not in (None, gate.phase))
            ):
                raise ValueError("Reaction cycle_state requires a compatible molecular checkpoint")
        classes = {row.lesion_class for row in self.lesion_classes}
        if (classes and damage) or len(classes) != len(self.lesion_classes):
            raise ValueError("Use distinct lesion classes without legacy dna_damage")
        for key in ("lesions_per_collapse", "lesions_per_cleavage", "analog_lesions_per_fmol",
                    "synthesis_lesions_per_fmol", "shortage_lesions_per_fmol"):
            if sum(bool(getattr(c, key)) for c in self.lesion_classes) > 1:
                raise ValueError(f"Duplicate lesion source {key}")
        inventories = {s.name: s.inventory for s in self.species if s.substrate is None}
        turnover, products = {}, {}
        for cls in self.lesion_classes:
            if cls.lesions_per_cleavage and not (forks and forks.cleavage):
                raise ValueError("Cleavage yield requires a fork cleavage route")
            for route in cls.repair_routes:
                regulators.extend(route.regulators)
                if (route.enzyme not in inventories or
                        turnover.setdefault(route.enzyme, route.turnover_per_min) != route.turnover_per_min):
                    raise ValueError("Shared repair enzyme requires one turnover rate and internal pool")
                if pool := route.energy_pool:
                    spent = route.spent_energy_pool
                    if (not inventories.get(pool) or inventories[pool] != inventories.get(spent)
                            or products.setdefault(pool, spent) != spent):
                        raise ValueError("Repair carriers require matching inventories and one product")
        if set(products) & set(products.values()) or set(turnover) & (set(products) | set(products.values())):
            raise ValueError("Conflicting repair carrier roles")
        for source in ((damage,) if damage else self.lesion_classes):
            if not self.species:
                raise ValueError("Intracellular chemistry requires species")
            if not self.replication and (source.synthesis_lesions_per_fmol or source.shortage_lesions_per_fmol):
                raise ValueError("Replication-linked DNA damage requires replication")
            if source.analog_lesions_per_fmol and not (self.replication and self.replication.analog):
                raise ValueError("Analog damage requires a replication analog")
            if source.lesions_per_collapse and not (forks and forks.can_collapse):
                raise ValueError("Lesions per collapse require a fork collapse mechanism")
            regulators.extend(source.induction_regulators)
            regulators.extend(source.repair_regulators)
        for item in regulators:
            if item.source in {"unattached_units", "chromosome_imbalance", "missegregated_units"} and not self.mitosis:
                raise ValueError(f"{item.source} requires mitosis")
            if ((item.source == "stalled_forks" and not forks)
                    or (item.source == "inherited_loci" and not (forks and forks.can_collapse))):
                raise ValueError("Missing replication forks or tract carryover")
            if item.source == "species" and item.name not in names:
                raise ValueError(f"Unknown regulatory species {item.name}")
            if item.source == "replication_stress" and self.replication is None:
                raise ValueError("Replication stress regulator requires replication")
            if item.source == "lesion" and item.name not in classes:
                raise ValueError(f"Unknown lesion class {item.name}")
            if item.source == "dna_damage" and damage is None:
                raise ValueError("DNA damage regulator requires dna_damage")

    def with_reaction_rates(self, rates: Mapping[str, float]) -> IntracellularChemistry:
        """Copy the network and change named rate coefficients in their existing rate-law units."""
        missing = set(rates).difference(reaction.name for reaction in self.reactions)
        if missing:
            raise ValueError(f"Unknown reactions: {sorted(missing)}")
        if any(isinstance(rate, bool) or not isfinite(rate) or rate < 0 for rate in rates.values()):
            raise ValueError("Reaction rates must be finite and nonnegative")
        return replace(self, reactions=tuple(
            replace(reaction, rate=rates[reaction.name]) if reaction.name in rates else reaction
            for reaction in self.reactions
        ))

    def _settings(self) -> dict[str, Any]:
        def specified(value):
            settings = {key: item for key, item in asdict(value).items() if item is not None}
            for key in ("regulators", "induction_regulators", "repair_regulators", "extension_regulators", "writer", "eraser", *_FORK_REGULATORS, *_SPINDLE_REGULATORS):
                if entries := settings.pop(key, ()):
                    settings[key] = [{k: v for k, v in entry.items() if v is not None} for entry in entries]
            return settings

        settings = {
            "species": [specified(row) for row in self.species],
            "reactions": [specified(row) for row in self.reactions],
            "substeps": self.substeps,
            "record_fluxes": self.record_fluxes,
        }
        if self.mitosis:
            settings["mitosis"] = specified(self.mitosis)
        if self.gene_expression:
            settings["gene_expression"] = [asdict(g) for g in self.gene_expression]
        if self.chromatin:
            settings["chromatin"] = [specified(locus) for locus in self.chromatin]
        if self.division_partition:
            settings["division_partition"] = [
                {**{"name": rule.name, "pools": list(rule.pools), "mode": rule.mode,
                    "orientation": rule.orientation},
                 **({"fraction": rule.fraction} if rule.fraction is not None else {}),
                 **({"shares": [dict(row) for row in rule.shares]} if rule.shares else {})}
                for rule in self.division_partition
            ]
        if self.replication is not None:
            settings["replication"] = specified(self.replication)
            if self.replication.forks:
                settings["replication"]["forks"] = specified(self.replication.forks)
                for key in _ROUTES:
                    if option := getattr(self.replication.forks, key):
                        settings["replication"]["forks"][key] = specified(option)
                if self.replication.forks.dormant_origins:
                    settings["replication"]["forks"]["dormant_origins"] = specified(self.replication.forks.dormant_origins)
                if self.replication.forks.recovery:
                    settings["replication"]["forks"]["recovery"] = specified(self.replication.forks.recovery)
        if self.intrinsic_apoptosis:
            settings["intrinsic_apoptosis"] = specified(self.intrinsic_apoptosis)
        if self.lesion_classes:
            settings["lesion_classes"] = [
                {**specified(c), "repair_routes": [specified(route) for route in c.repair_routes]}
                for c in self.lesion_classes]
        if self.dna_damage is not None:
            settings["dna_damage"] = specified(self.dna_damage)
        if self.molecular_checkpoint is not None:
            settings["molecular_checkpoint"] = specified(self.molecular_checkpoint)
        return settings

    @classmethod
    def _read(cls, settings: Mapping[str, Any]) -> IntracellularChemistry:
        values = dict(settings)
        if "mitosis" in settings:
            values["mitosis"] = Mitosis._read(settings["mitosis"])
        if "gene_expression" in settings:
            values["gene_expression"] = tuple(GeneExpression._read(row) for row in settings["gene_expression"])
        if "chromatin" in settings:
            values["chromatin"] = tuple(ChromatinLocus._read(row) for row in settings["chromatin"])
        if "division_partition" in settings:
            values["division_partition"] = tuple(DivisionPartition._read(r) for r in settings["division_partition"])
        values["species"] = [IntracellularSpecies._read(row) for row in settings.get("species", ())]
        values["reactions"] = [IntracellularReaction._read(row) for row in settings.get("reactions", ())]
        if "substeps" in settings:
            values["substeps"] = _substeps(settings["substeps"])
        if "record_fluxes" in settings:
            values["record_fluxes"] = _read_bool("record_fluxes", settings["record_fluxes"])
        if "replication" in settings:
            values["replication"] = Replication._read(settings["replication"])
        if "intrinsic_apoptosis" in settings:
            values["intrinsic_apoptosis"] = IntrinsicApoptosis._read(settings["intrinsic_apoptosis"])
        if "lesion_classes" in settings:
            values["lesion_classes"] = tuple(LesionClass._read(row) for row in settings["lesion_classes"])
        if "dna_damage" in settings:
            values["dna_damage"] = DNADamage._read(settings["dna_damage"])
        if "molecular_checkpoint" in settings:
            values["molecular_checkpoint"] = MolecularCheckpoint._read(settings["molecular_checkpoint"])
        return cls(**values)
