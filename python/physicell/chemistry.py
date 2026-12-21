"""Configure intracellular reactions and replication in minutes and femtomoles."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from math import isfinite
from typing import Any, Literal

from .biology import _read_bool


def _phase(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 255:
        raise ValueError("Expected a nonnegative integer live phase index up to 255")
    return value


def _read_phase(value: str | int) -> int:
    return _phase(int(value) if isinstance(value, str) else value)


@dataclass(frozen=True, kw_only=True)
class ReactionRegulator:
    """One activating or inhibiting Hill response. Half is in the source's stated units."""

    source: Literal["species", "substrate", "pressure", "replication_stress", "dna_damage", "stalled_forks", "inherited_loci", "membrane_contacts"]
    name: str | None = None
    effect: Literal["activate", "inhibit"]
    half: float
    units: str
    hill: float

    def __post_init__(self):
        units = {"species": "mM", "substrate": self.units, "pressure": "none",
                 "replication_stress": "none", "dna_damage": "lesions", "stalled_forks": "forks",
                 "inherited_loci": "loci", "membrane_contacts": "cells"}
        if not self.units or units.get(self.source) != self.units:
            raise ValueError(f"Invalid regulator source or units for {self.source}")
        if (self.source in {"species", "substrate"}) != (self.name is not None) or self.name == "":
            raise ValueError("Only species and substrate regulators require a name")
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
    """An internal amount or an alias of a configured membrane substrate."""

    name: str
    substrate: str | None = None
    initial_fmol: float | None = None
    inventory: Mapping[str, float] = field(default_factory=dict)

    @classmethod
    def _read(cls, row: Mapping[str, Any]) -> IntracellularSpecies:
        values = dict(row)
        if "initial_fmol" in values:
            values["initial_fmol"] = float(values["initial_fmol"])
        if "inventory" in values:
            values["inventory"] = {key: float(value) for key, value in values["inventory"].items()}
        return cls(**values)


@dataclass(frozen=True, kw_only=True)
class IntracellularReaction:
    """A rate and its stoichiometry, with optional concentration-based inhibition.

    Constant and saturation rates are in fmol/min. First-order rates are in 1/min.
    Mass action rates are in 1/(mM min) for two unit reactants.
    An enzyme rate is its turnover per minute per active catalyst molecule.
    An external reaction can add to or remove from a declared inventory.
    """

    name: str
    reactants: Mapping[str, float] = field(default_factory=dict)
    products: Mapping[str, float] = field(default_factory=dict)
    law: Literal["constant", "first_order", "saturation", "mass_action", "enzyme"] = "constant"
    rate: float
    driver: str | None = None
    half_mM: float | None = None
    inhibitor: str | None = None
    catalyst: str | None = None
    inhibition_half_mM: float | None = None
    external: bool = False
    phase: int | None = None
    cycle_state: Literal["quiescent", "cycling"] | None = None
    regulators: Sequence[ReactionRegulator] = ()

    def __post_init__(self):
        if self.phase is not None:
            _phase(self.phase)
        if self.cycle_state not in (None, "quiescent", "cycling"):
            raise ValueError("Expected cycling or quiescent for cycle_state")
        if self.law not in ("constant", "first_order", "saturation", "mass_action", "enzyme"):
            raise ValueError("Invalid reaction law")
        if self.law == "enzyme":
            if (not self.catalyst or self.catalyst in self.reactants or self.catalyst in self.products
                    or self.driver not in self.reactants or self.half_mM is None or not isfinite(self.half_mM)
                    or self.half_mM <= 0 or not isfinite(self.rate) or self.rate < 0):
                raise ValueError("Enzyme kinetics require turnover, catalyst, a consumed driver and positive Km")
        elif self.catalyst is not None:
            raise ValueError("Only enzyme kinetics accept a catalyst")
        if self.law == "mass_action" and (
            self.driver is not None or self.half_mM is not None or len(self.reactants) != 2
            or any(n != 1 for n in self.reactants.values()) or not isfinite(self.rate) or self.rate < 0
        ):
            raise ValueError("Mass action needs two unit reactants and a nonnegative rate without a separate driver")

    @classmethod
    def _read(cls, row: Mapping[str, Any]) -> IntracellularReaction:
        values = dict(row)
        for key in ("rate", "half_mM", "inhibition_half_mM"):
            if key in values:
                values[key] = float(values[key])
        for key in ("reactants", "products"):
            if key in values:
                values[key] = {name: float(value) for name, value in values[key].items()}
        if "external" in values:
            values["external"] = _read_bool("external", values["external"])
        if "phase" in values:
            values["phase"] = _read_phase(values["phase"])
        if "regulators" in values:
            values["regulators"] = tuple(ReactionRegulator._read(item) for item in values["regulators"])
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

    def __post_init__(self):
        _phase(self.entry_phase)
        _count(self.licensed_origins)
        _count(self.initial_fired_origins, minimum=0)
        _rates(self, _KINASES)
        if (self.initial_fired_origins > self.licensed_origins or self.template_bp <= 0
                or not 0 < self.nucleotides_per_bp <= 2 or self.speed_bp_per_min <= 0
                or self.stall_per_analog > 1 or (self.initial_phosphorylated or 0) > 1):
            raise ValueError("Invalid replication fork count, speed, template or fraction")
        early = bool(self.early_firing_per_mM_min)
        late = bool(self.late_firing_per_mM_min)
        kinetics = (self.phosphorylation_per_mM_min, self.dephosphorylation_per_min, self.initial_phosphorylated)
        if (not (early or late) or early != bool(self.licensing_kinase) or early != bool(self.early_kinase)
                or late != bool(self.late_kinase) or (early and None in kinetics) or (not early and any(kinetics))):
            raise ValueError("Specify the kinase pools and kinetics of each origin firing route")
        if self.collapse_per_min:
            if not (self.bp_per_collapse and self.gap_fill_bp_per_min is not None
                    and self.daughter_fraction is not None and self.daughter_fraction <= 1):
                raise ValueError("Collapse requires tract length, gap filling and partition")
        elif self.bp_per_collapse or self.gap_fill_bp_per_min or self.daughter_fraction not in (None, 0.5):
            raise ValueError("Tract carryover requires fork collapse")

    @property
    def target_fmol(self):
        return self.template_bp * self.nucleotides_per_bp / 602214076

    @classmethod
    def _read(cls, row):
        return cls(**_kinetic_values(row, _KINASES, {"entry_phase", "licensed_origins", "initial_fired_origins"}))


_KINASES = ("licensing_kinase", "early_kinase", "late_kinase")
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

    def __post_init__(self):
        _count(self.apaf_subunits)
        _rates(self, (*_PROTEINS, "cleavage_target", "mode"))
        if (not self.cleavage_target or not self.mitochondrial_fraction or not self.cytosolic_fraction
                or self.mitochondrial_fraction + self.cytosolic_fraction > 1):
            raise ValueError("Invalid apoptosis compartments or cleavage target")
        if self.mode == "last_site_cleavage":
            _count(self.target_sites)
        elif self.mode != "observe" or self.target_sites is not None:
            raise ValueError("Declare target_sites only for last_site_cleavage")

    def validate_pools(self, species):
        pools = {s.name: s.inventory for s in species if s.substrate is None and s.inventory}
        names = [getattr(self, key) for key in _PROTEINS]
        if len(set(names)) != len(names) or not set(names) <= pools.keys():
            raise ValueError("Intrinsic apoptosis requires distinct, inventoried protein pools")
        combined = dict(pools[self.cytosolic_c])
        for key, amount in pools[self.apaf].items():
            combined[key] = combined.get(key, 0) + amount
        if (pools[self.mitochondrial_c] != pools[self.cytosolic_c] or combined != pools[self.loaded_apaf]
                or pools[self.pro9] != pools[self.active9] or pools[self.pro3] != pools[self.active3]):
            raise ValueError("Intrinsic apoptosis transfer would violate protein inventory")

    @classmethod
    def _read(cls, row):
        return cls(**_kinetic_values(row, (*_PROTEINS, "cleavage_target", "mode"), {"apaf_subunits", "target_sites"}))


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


@dataclass(frozen=True, kw_only=True)
class IntracellularChemistry:
    """Species and reactions scoped to a cell type."""

    species: Sequence[IntracellularSpecies]
    reactions: Sequence[IntracellularReaction] = ()
    substeps: int = 1
    replication: Replication | None = None
    dna_damage: DNADamage | None = None
    molecular_checkpoint: MolecularCheckpoint | None = None
    intrinsic_apoptosis: IntrinsicApoptosis | None = None
    record_fluxes: bool = False

    def __post_init__(self):
        names = {item.name for item in self.species}
        damage = self.dna_damage
        gate = self.molecular_checkpoint
        forks = self.replication.forks if self.replication else None
        if forks:
            internal = {s.name for s in self.species if s.substrate is None}
            if gate or any(getattr(forks, key) not in internal | {None} for key in _KINASES):
                raise ValueError("Origin firing needs internal kinases and exclusive entry control")
        if self.intrinsic_apoptosis:
            self.intrinsic_apoptosis.validate_pools(self.species)
            if (self.intrinsic_apoptosis.mode == "last_site_cleavage"
                    and self.replication and self.replication.death_rate_per_stress):
                raise ValueError("Execution conflicts with a competing stress hazard")
        if gate:
            if gate.activity not in {item.name for item in self.species if item.substrate is None}:
                raise ValueError(f"Checkpoint activity requires an internal species: {gate.activity}")
            if self.replication and gate.next_phase != self.replication.phase:
                raise ValueError("Molecular checkpoint must lead into the replication phase")
        regulators = [item for reaction in self.reactions for item in reaction.regulators]
        for reaction in self.reactions:
            if reaction.catalyst and reaction.catalyst not in {s.name for s in self.species if s.substrate is None}:
                raise ValueError("An enzyme requires an internal catalyst pool")
            if reaction.cycle_state and (
                not gate or (reaction.cycle_state == "quiescent" and reaction.phase not in (None, gate.phase))
            ):
                raise ValueError("Reaction cycle_state requires a compatible molecular checkpoint")
        if damage:
            if not self.species:
                raise ValueError("Intracellular chemistry requires species")
            if not self.replication and (damage.synthesis_lesions_per_fmol or damage.shortage_lesions_per_fmol):
                raise ValueError("Replication-linked DNA damage requires replication")
            if damage.analog_lesions_per_fmol and not (self.replication and self.replication.analog):
                raise ValueError("Analog damage requires a replication analog")
            if damage.lesions_per_collapse and not (forks and forks.collapse_per_min):
                raise ValueError("Lesions per collapse require a fork collapse mechanism")
            regulators.extend(damage.induction_regulators)
            regulators.extend(damage.repair_regulators)
        for item in regulators:
            if ((item.source == "stalled_forks" and not forks)
                    or (item.source == "inherited_loci" and not (forks and forks.collapse_per_min))):
                raise ValueError("Missing replication forks or tract carryover")
            if item.source == "species" and item.name not in names:
                raise ValueError(f"Unknown regulatory species {item.name}")
            if item.source == "replication_stress" and self.replication is None:
                raise ValueError("Replication stress regulator requires replication")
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
            for key in ("regulators", "induction_regulators", "repair_regulators"):
                if entries := settings.pop(key, ()):
                    settings[key] = [{k: v for k, v in entry.items() if v is not None} for entry in entries]
            return settings

        settings = {
            "species": [specified(row) for row in self.species],
            "reactions": [specified(row) for row in self.reactions],
            "substeps": self.substeps,
            "record_fluxes": self.record_fluxes,
        }
        if self.replication is not None:
            settings["replication"] = specified(self.replication)
            if self.replication.forks:
                settings["replication"]["forks"] = specified(self.replication.forks)
        if self.intrinsic_apoptosis:
            settings["intrinsic_apoptosis"] = specified(self.intrinsic_apoptosis)
        if self.dna_damage is not None:
            settings["dna_damage"] = specified(self.dna_damage)
        if self.molecular_checkpoint is not None:
            settings["molecular_checkpoint"] = specified(self.molecular_checkpoint)
        return settings

    @classmethod
    def _read(cls, settings: Mapping[str, Any]) -> IntracellularChemistry:
        values = dict(settings)
        values["species"] = [IntracellularSpecies._read(row) for row in settings.get("species", ())]
        values["reactions"] = [IntracellularReaction._read(row) for row in settings.get("reactions", ())]
        if "substeps" in settings:
            values["substeps"] = int(settings["substeps"])
        if "record_fluxes" in settings:
            values["record_fluxes"] = _read_bool("record_fluxes", settings["record_fluxes"])
        if "replication" in settings:
            values["replication"] = Replication._read(settings["replication"])
        if "intrinsic_apoptosis" in settings:
            values["intrinsic_apoptosis"] = IntrinsicApoptosis._read(settings["intrinsic_apoptosis"])
        if "dna_damage" in settings:
            values["dna_damage"] = DNADamage._read(settings["dna_damage"])
        if "molecular_checkpoint" in settings:
            values["molecular_checkpoint"] = MolecularCheckpoint._read(settings["molecular_checkpoint"])
        return cls(**values)
