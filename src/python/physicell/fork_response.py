"""Optional aggregate fork transitions. All rates are supplied by the model."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from math import isfinite
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .chemistry import ReactionRegulator


class _Route:
    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if field.type == "float":
                if isinstance(value, bool) or not isfinite(value) or value < 0:
                    raise ValueError(f"Invalid {field.name}")
            elif field.type == "str" and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"Missing {field.name}")
        if isinstance(self, ForkTolerance) and not self.tract_bp:
            raise ValueError("Bypass requires a positive tract")
        if isinstance(self, ForkRepriming) and (not self.gap_bp or self.exit_policy not in ("block", "carry")):
            raise ValueError("Specify a positive gap and block or carry")
        if isinstance(self, ForkRemodeling) and (not self.accessible_bp or self.obstruction not in ("shortage", "analog", "basal")):
            raise ValueError("Specify accessible length and a supported stall class")

    @classmethod
    def _read(cls, row):
        from .chemistry import ReactionRegulator
        values = dict(row)
        for field in fields(cls):
            key = field.name
            if key.endswith("regulators"):
                values[key] = tuple(ReactionRegulator._read(r) for r in row.get(key, ()))
            elif field.type in ("float", "float | None") and isinstance(row.get(key), str):
                values[key] = float(row[key])
        return cls(**values)


@dataclass(frozen=True, kw_only=True)
class ForkCleavage(_Route):
    """Nuclease processing of exposed reversed fronts."""

    nuclease: str
    rate_per_mM_min: float
    turnover_per_min: float
    regulators: Sequence[ReactionRegulator] = ()


@dataclass(frozen=True, kw_only=True)
class ForkTermination:
    """Immediate blockage or masking by one template-composition nucleotide."""

    extension_nt: int
    extension_per_min: float

    def __post_init__(self):
        if (type(self.extension_nt) is not int or self.extension_nt not in (0, 1)
                or isinstance(self.extension_per_min, bool) or not isfinite(self.extension_per_min)
                or self.extension_per_min < 0 or (not self.extension_nt and self.extension_per_min)):
            raise ValueError("Use 0 or 1 extra nucleotide and a compatible extension rate")

    @classmethod
    def _read(cls, row):
        fields = dict(row)
        for key, convert in (("extension_nt", int), ("extension_per_min", float)):
            if isinstance(fields.get(key), str):
                fields[key] = convert(fields[key])
        return cls(**fields)


@dataclass(frozen=True, kw_only=True)
class ForkPolymerase(_Route):
    """Accessible replicase and competitive incorporation at primary template sites."""

    enzyme: str
    nucleotide_km_mM: float
    analog_km_mM: float
    nucleotide_kcat_per_min: float
    analog_kcat_per_min: float

    def __post_init__(self):
        super().__post_init__()
        if not (self.nucleotide_km_mM and self.analog_km_mM and self.nucleotide_kcat_per_min):
            raise ValueError("Fork polymerase requires positive Km values and nucleotide turnover")


@dataclass(frozen=True, kw_only=True)
class ForkTolerance(_Route):
    polymerase: str
    bound_polymerase: str
    recruitment_per_mM_min: float
    release_per_min: float
    tract_bp: float
    speed_bp_per_min: float
    regulators: Sequence[ReactionRegulator] = ()
    extension_regulators: Sequence[ReactionRegulator] = ()
    handoff_per_mM_min: float | None = None

    def __post_init__(self):
        super().__post_init__()
        rate = self.handoff_per_mM_min
        if rate is not None and (isinstance(rate, bool) or not isfinite(rate) or rate < 0):
            raise ValueError("Invalid handoff_per_mM_min")


@dataclass(frozen=True, kw_only=True)
class ForkRepriming(_Route):
    primase: str
    fill_enzyme: str
    recruitment_per_mM_min: float
    gap_bp: float
    fill_bp_per_min: float
    exit_policy: str
    regulators: Sequence[ReactionRegulator] = ()


@dataclass(frozen=True, kw_only=True)
class ForkRemodeling(_Route):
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
    products: Mapping[str, str]
    regulators: Sequence[ReactionRegulator] = ()


def validate_routes(chemistry):
    replication = chemistry.replication
    f = replication.forks
    routes = [r for r in (f.tolerance, f.repriming, f.remodeling, f.cleavage) if r]
    if not routes and not f.termination and not f.polymerase:
        return []
    if f.cleavage and not f.remodeling:
        raise ValueError("Cleavage requires remodeled forks")
    if (routes or f.termination) and (not f.recovery or (not f.stall_per_analog and (
            f.termination or f.tolerance or f.repriming or f.remodeling.obstruction == "analog"))):
        raise ValueError("Fork response requires recovery and the selected obstruction")
    species = {s.name: s for s in chemistry.species if s.substrate is None}
    bases = {replication.nucleotide, *(f.additional_nucleotides_per_bp or ())}
    if replication.analog:
        bases.add(replication.analog)
    if (routes or f.termination) and (len(f.additional_nucleotides_per_bp or ()) > 3
                                      or (replication.analog and replication.analog not in species)):
        raise ValueError("Fork response supports four natural bases and an internal analog")
    used = bases | ({f.recovery.excised_analog} if f.recovery else set())
    if f.polymerase:
        routes.append(f.polymerase)
    regulators = []
    for route in routes:
        for item in fields(route):
            value = getattr(route, item.name)
            if item.name.endswith("regulators"):
                regulators.extend(value)
            elif item.type == "str" and item.name not in ("obstruction", "exit_policy"):
                if value not in species or value in used:
                    raise ValueError(f"Expected distinct internal fork pool {value}")
                used.add(value)

    def pair(source, target, bound=False):
        if (target not in species or source not in species or
                species[source].inventory != species[target].inventory):
            raise ValueError(f"Fork transfer must preserve inventory for {source}")
        if bound and (species[target].initial_fmol or any(
                target in r.reactants or target in r.products for r in chemistry.reactions)):
            raise ValueError(f"Bound pool {target} belongs exclusively to fork transitions")

    if t := f.tolerance:
        pair(t.polymerase, t.bound_polymerase, True)
    if m := f.remodeling:
        pair(m.protector, m.bound_protector, True)
        pair(m.energy_pool, m.spent_energy_pool)
        if set(m.products) != bases:
            raise ValueError("Specify degradation products for all bases including analog")
        for source, product in m.products.items():
            if product in used:
                raise ValueError(f"Duplicate fork product {product}")
            used.add(product)
            pair(source, product)
    return regulators
