"""Typed inputs for ATP coupling and cell-level protein synthesis."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from math import isfinite
from numbers import Real
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from .chemistry import ReactionRegulator


def _positive(name: str, value: float, *, zero_ok: bool = False) -> None:
    if (not isinstance(value, Real) or isinstance(value, bool) or not isfinite(value)
            or value < 0 or (not zero_ok and value == 0)):
        bound = "nonnegative" if zero_ok else "positive"
        raise ValueError(f"{name} must be finite and {bound}")


def _name(name: str, label: str) -> None:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{label} is required")


def _whole(name: str, value: int, *, minimum: int = 0, maximum: int | None = None) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum or (
        maximum is not None and value > maximum
    ):
        bound = f" between {minimum} and {maximum}" if maximum is not None else f" at least {minimum}"
        raise ValueError(f"{name} must be a whole number{bound}")


def _read_whole(name: str, value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a whole number")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a whole number") from error
    if not isfinite(numeric) or not numeric.is_integer():
        raise ValueError(f"{name} must be a whole number")
    return int(numeric)


def _regulators(value: Sequence[ReactionRegulator], label: str) -> tuple[ReactionRegulator, ...]:
    from .chemistry import ReactionRegulator

    result = tuple(value)
    if any(not isinstance(item, ReactionRegulator) for item in result):
        raise TypeError(f"{label} must contain ReactionRegulator values")
    return result


@dataclass(frozen=True, kw_only=True)
class CountedProtein:
    """A low-copy free pool initialized as whole molecules.

    The native fmol column represents the count. One million molecules is the
    supported ceiling so an FP32 pool round-trips to an integer count.
    """

    initial_molecules: int

    def __post_init__(self) -> None:
        _whole("initial_molecules", self.initial_molecules, maximum=1_000_000)

    @classmethod
    def _read(cls, settings: Mapping[str, Any]) -> CountedProtein:
        if set(settings) != {"initial_molecules"}:
            raise ValueError("counting requires only initial_molecules")
        return cls(initial_molecules=_read_whole("initial_molecules", settings["initial_molecules"]))


@dataclass(frozen=True, kw_only=True)
class ATPCoupling:
    """Recharge an internal ATP/ADP pair from realized metabolic ATP flux.

    Amounts use fmol per cell, rates use fmol/min, volume uses µm³, and the
    carrier turnover ceiling uses 1/min. A maintenance memory is only useful
    when capacity regulation reads the resulting maintenance shortfall.
    """

    energy_pool: str
    spent_energy_pool: str
    maintenance_fmol_per_min: float
    reference_volume_um3: float
    max_recharges_per_carrier_per_min: float
    size_basis: Literal["total", "solid"] = "total"
    maintenance_memory_min: float | None = None

    def __post_init__(self) -> None:
        _name(self.energy_pool, "energy_pool")
        _name(self.spent_energy_pool, "spent_energy_pool")
        if self.energy_pool == self.spent_energy_pool:
            raise ValueError("ATP coupling energy_pool and spent_energy_pool must be distinct")
        _positive("maintenance_fmol_per_min", self.maintenance_fmol_per_min, zero_ok=True)
        _positive("reference_volume_um3", self.reference_volume_um3)
        _positive("max_recharges_per_carrier_per_min", self.max_recharges_per_carrier_per_min)
        if self.size_basis not in ("total", "solid"):
            raise ValueError("size_basis must be 'total' or 'solid'")
        if self.maintenance_memory_min is not None:
            _positive("maintenance_memory_min", self.maintenance_memory_min)

    @classmethod
    def _read(cls, settings: Mapping[str, Any]) -> ATPCoupling:
        values = dict(settings)
        for key in ("maintenance_fmol_per_min", "reference_volume_um3", "max_recharges_per_carrier_per_min"):
            values[key] = float(values[key])
        if "maintenance_memory_min" in values:
            values["maintenance_memory_min"] = float(values["maintenance_memory_min"])
        return cls(**values)


@dataclass(frozen=True, kw_only=True)
class ProteinProduction:
    """One protein identity, its translation request, and its optional turnover."""

    name: str
    synthesis_fmol_per_min: float
    residues_per_protein: int
    energy_per_protein: float
    half_life_min: float | None = None
    recycling_fraction: float | None = None
    priority: int = 0
    regulators: Sequence[ReactionRegulator] = ()
    phase: int | None = None
    generation: int | None = None
    turnover_regulators: Sequence[ReactionRegulator] = ()
    immature_pool: str | None = None
    maturation_per_min: float | None = None
    degradation_reactions: Sequence[str] = ()
    translation_activity: TranslationActivity | None = None
    counting: CountedProtein | None = None

    def __post_init__(self) -> None:
        _name(self.name, "protein name")
        _positive("synthesis_fmol_per_min", self.synthesis_fmol_per_min, zero_ok=True)
        _whole("residues_per_protein", self.residues_per_protein, minimum=1)
        _positive("energy_per_protein", self.energy_per_protein)
        _whole("priority", self.priority)
        if self.generation is not None:
            _whole("generation", self.generation, maximum=2**24)
        if self.phase is not None:
            _whole("phase", self.phase, maximum=255)
        object.__setattr__(self, "regulators", _regulators(self.regulators, "regulators"))
        object.__setattr__(self, "turnover_regulators", _regulators(self.turnover_regulators, "turnover_regulators"))
        if self.half_life_min is not None:
            _positive("half_life_min", self.half_life_min)
        if self.recycling_fraction is not None:
            _positive("recycling_fraction", self.recycling_fraction, zero_ok=True)
            if self.recycling_fraction > 1:
                raise ValueError("recycling_fraction must be between zero and one")
        if (self.half_life_min is not None or self.degradation_reactions) and self.recycling_fraction is None:
            raise ValueError("recycling_fraction is required for protein turnover")
        if self.recycling_fraction is not None and self.half_life_min is None and not self.degradation_reactions:
            raise ValueError("recycling_fraction requires half_life_min or degradation_reactions")
        if self.turnover_regulators and self.half_life_min is None:
            raise ValueError("turnover_regulators requires half_life_min")
        maturation = (self.immature_pool is not None, self.maturation_per_min is not None)
        if maturation[0] != maturation[1]:
            raise ValueError("immature_pool and maturation_per_min must be supplied together")
        if self.immature_pool is not None:
            _name(self.immature_pool, "immature_pool")
            if self.immature_pool == self.name:
                raise ValueError("immature_pool must be distinct from the mature protein pool")
            _positive("maturation_per_min", self.maturation_per_min, zero_ok=True)
        reactions = tuple(self.degradation_reactions)
        if any(not isinstance(name, str) or not name.strip() for name in reactions):
            raise ValueError("degradation_reactions must contain nonempty reaction names")
        if len(set(reactions)) != len(reactions):
            raise ValueError("degradation_reactions must be unique")
        object.__setattr__(self, "degradation_reactions", reactions)
        if self.translation_activity is not None and not isinstance(self.translation_activity, TranslationActivity):
            raise TypeError("translation_activity must be a TranslationActivity value")
        if self.counting is not None and not isinstance(self.counting, CountedProtein):
            raise TypeError("counting must be a CountedProtein value")
        if self.counting is not None and (self.immature_pool is not None or self.degradation_reactions):
            raise ValueError("counted protein pools do not support maturation or bound degradation")

    def _settings(self) -> dict[str, Any]:
        settings = asdict(self)
        for key in ("half_life_min", "recycling_fraction", "phase", "generation", "immature_pool", "maturation_per_min"):
            if settings[key] is None:
                settings.pop(key)
        if self.translation_activity is None:
            settings.pop("translation_activity")
        for key in ("regulators", "turnover_regulators", "degradation_reactions"):
            if not settings[key]:
                settings.pop(key)
            elif key in ("regulators", "turnover_regulators"):
                settings[key] = [
                    {field: value for field, value in row.items() if value is not None}
                    for row in settings[key]
                ]
        if self.translation_activity is not None:
            settings["translation_activity"] = self.translation_activity._settings()
        if self.counting is None:
            settings.pop("counting")
        else:
            settings["counting"] = {"initial_molecules": self.counting.initial_molecules}
        return settings

    @classmethod
    def _read(cls, settings: Mapping[str, Any]) -> ProteinProduction:
        from .chemistry import ReactionRegulator

        values = dict(settings)
        for key in ("synthesis_fmol_per_min", "energy_per_protein"):
            values[key] = float(values[key])
        values["residues_per_protein"] = _read_whole("residues_per_protein", values["residues_per_protein"])
        values["priority"] = _read_whole("priority", values.get("priority", 0))
        if "generation" in values:
            values["generation"] = _read_whole("generation", values["generation"])
        if "phase" in values:
            values["phase"] = _read_whole("phase", values["phase"])
        if "half_life_min" in values:
            values["half_life_min"] = float(values["half_life_min"])
        if "recycling_fraction" in values:
            values["recycling_fraction"] = float(values["recycling_fraction"])
        if "maturation_per_min" in values:
            values["maturation_per_min"] = float(values["maturation_per_min"])
        if "counting" in values:
            values["counting"] = CountedProtein._read(values["counting"])
        for key in ("regulators", "turnover_regulators"):
            values[key] = [ReactionRegulator._read(row) for row in settings.get(key, ())]
        values["degradation_reactions"] = tuple(settings.get("degradation_reactions", ()))
        if "translation_activity" in values:
            values["translation_activity"] = TranslationActivity._read(values["translation_activity"])
        return cls(**values)


@dataclass(frozen=True, kw_only=True)
class TranslationActivity:
    """Two-state translation activity and explicit birth-state policy."""

    on_rate_per_min: float
    off_rate_per_min: float
    initial: Literal["on", "off", "stationary"]
    daughter: Literal["inherit", "stationary"]

    def __post_init__(self) -> None:
        _positive("on_rate_per_min", self.on_rate_per_min)
        _positive("off_rate_per_min", self.off_rate_per_min)
        if self.initial not in ("on", "off", "stationary"):
            raise ValueError("initial must be 'on', 'off', or 'stationary'")
        if self.daughter not in ("inherit", "stationary"):
            raise ValueError("daughter must be 'inherit' or 'stationary'")

    def _settings(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def _read(cls, settings: Mapping[str, Any]) -> TranslationActivity:
        values = dict(settings)
        for key in ("on_rate_per_min", "off_rate_per_min"):
            values[key] = float(values[key])
        return cls(**values)


@dataclass(frozen=True, kw_only=True)
class ExpressionCapacity:
    """A lognormal production-capacity state shared by named targets."""

    name: str
    targets: Sequence[str]
    log_sigma: float
    rho: float

    def __post_init__(self) -> None:
        _name(self.name, "expression capacity name")
        if isinstance(self.targets, str):
            raise ValueError("Expression capacity targets require a sequence of names")
        targets = tuple(self.targets)
        if not targets or any(not isinstance(name, str) or not name.strip() for name in targets):
            raise ValueError("expression capacity targets must contain nonempty protein names")
        if len(set(targets)) != len(targets):
            raise ValueError("expression capacity targets must be unique")
        _positive("log_sigma", self.log_sigma, zero_ok=True)
        if (not isinstance(self.rho, Real) or isinstance(self.rho, bool) or not isfinite(self.rho)
                or self.rho < -1 or self.rho > 1):
            raise ValueError("rho must be between -1 and 1")
        object.__setattr__(self, "targets", targets)

    def _settings(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def _read(cls, settings: Mapping[str, Any]) -> ExpressionCapacity:
        values = dict(settings)
        values["log_sigma"] = float(values["log_sigma"])
        values["rho"] = float(values["rho"])
        return cls(**values)


@dataclass(frozen=True, kw_only=True)
class SolidGrowth:
    """Translate net incorporation of selected structural proteins to solid volume."""

    proteins: Sequence[str]
    solid_um3_per_fmol_residue: float
    nuclear_fraction: float

    def __post_init__(self) -> None:
        proteins = tuple(self.proteins)
        if not proteins or any(not isinstance(name, str) or not name.strip() for name in proteins):
            raise ValueError("solid_growth requires nonempty protein identities")
        if len(set(proteins)) != len(proteins):
            raise ValueError("solid_growth proteins must be unique")
        _positive("solid_um3_per_fmol_residue", self.solid_um3_per_fmol_residue)
        _positive("nuclear_fraction", self.nuclear_fraction, zero_ok=True)
        if self.nuclear_fraction > 1:
            raise ValueError("nuclear_fraction must be between zero and one")
        object.__setattr__(self, "proteins", proteins)

    @classmethod
    def _read(cls, settings: Mapping[str, Any]) -> SolidGrowth:
        return cls(
            proteins=tuple(settings["proteins"]),
            solid_um3_per_fmol_residue=float(settings["solid_um3_per_fmol_residue"]),
            nuclear_fraction=float(settings["nuclear_fraction"]),
        )


@dataclass(frozen=True, kw_only=True)
class ProteinSynthesis:
    """A cell-wide translation capacity and its explicitly named resource pools."""

    reference_volume_um3: float
    capacity_fmol_residues_per_min: float
    amino_acid_pool: str
    energy_pool: str
    spent_energy_pool: str
    proteins: Sequence[ProteinProduction]
    size_basis: Literal["total", "solid"] = "total"
    capacity_regulators: Sequence[ReactionRegulator] = ()
    solid_growth: SolidGrowth | None = None
    expression_capacities: Sequence[ExpressionCapacity] = ()

    def __post_init__(self) -> None:
        _positive("reference_volume_um3", self.reference_volume_um3)
        _positive("capacity_fmol_residues_per_min", self.capacity_fmol_residues_per_min, zero_ok=True)
        for key in ("amino_acid_pool", "energy_pool", "spent_energy_pool"):
            _name(getattr(self, key), key)
        if len({self.amino_acid_pool, self.energy_pool, self.spent_energy_pool}) != 3:
            raise ValueError("Protein synthesis resource pools must be distinct")
        proteins = tuple(self.proteins)
        if any(not isinstance(item, ProteinProduction) for item in proteins):
            raise TypeError("Protein synthesis proteins must contain ProteinProduction values")
        if len({item.name for item in proteins}) != len(proteins):
            raise ValueError("Protein synthesis requires unique production targets")
        object.__setattr__(self, "proteins", proteins)
        object.__setattr__(self, "capacity_regulators", _regulators(self.capacity_regulators, "capacity_regulators"))
        if self.size_basis not in ("total", "solid"):
            raise ValueError("size_basis must be 'total' or 'solid'")
        if self.solid_growth is not None and not isinstance(self.solid_growth, SolidGrowth):
            raise TypeError("solid_growth must be a SolidGrowth value")
        capacities = tuple(self.expression_capacities)
        if any(not isinstance(item, ExpressionCapacity) for item in capacities):
            raise TypeError("expression_capacities must contain ExpressionCapacity values")
        if len({item.name for item in capacities}) != len(capacities):
            raise ValueError("expression capacity names must be unique")
        capacity_targets = [target for item in capacities for target in item.targets]
        if len(set(capacity_targets)) != len(capacity_targets):
            raise ValueError("expression capacity target groups must not overlap")
        missing = set(capacity_targets).difference(item.name for item in proteins)
        if missing:
            raise ValueError(f"expression capacities refer to unknown protein targets {sorted(missing)}")
        object.__setattr__(self, "expression_capacities", capacities)

    def _settings(self) -> dict[str, Any]:
        settings = {
            "size_basis": self.size_basis,
            "reference_volume_um3": self.reference_volume_um3,
            "capacity_fmol_residues_per_min": self.capacity_fmol_residues_per_min,
            "amino_acid_pool": self.amino_acid_pool,
            "energy_pool": self.energy_pool,
            "spent_energy_pool": self.spent_energy_pool,
            "proteins": [item._settings() for item in self.proteins],
        }
        if self.capacity_regulators:
            settings["capacity_regulators"] = [
                {key: value for key, value in asdict(item).items() if value is not None}
                for item in self.capacity_regulators
            ]
        if self.solid_growth is not None:
            settings["solid_growth"] = asdict(self.solid_growth)
        if self.expression_capacities:
            settings["expression_capacities"] = [item._settings() for item in self.expression_capacities]
        return settings

    @classmethod
    def _read(cls, settings: Mapping[str, Any]) -> ProteinSynthesis | None:
        from .chemistry import ReactionRegulator

        if settings == {"proteins": []}:
            return None
        if "proteins" not in settings:
            raise ValueError("protein_synthesis requires proteins; use proteins: [] to clear targets")
        return cls(
            size_basis=settings.get("size_basis", "total"),
            reference_volume_um3=float(settings["reference_volume_um3"]),
            capacity_fmol_residues_per_min=float(settings["capacity_fmol_residues_per_min"]),
            amino_acid_pool=settings["amino_acid_pool"],
            energy_pool=settings["energy_pool"],
            spent_energy_pool=settings["spent_energy_pool"],
            proteins=[ProteinProduction._read(row) for row in settings["proteins"]],
            capacity_regulators=[ReactionRegulator._read(row) for row in settings.get("capacity_regulators", ())],
            solid_growth=SolidGrowth._read(settings["solid_growth"]) if "solid_growth" in settings else None,
            expression_capacities=[ExpressionCapacity._read(row) for row in settings.get("expression_capacities", ())],
        )


def _merged(parent: Mapping[str, Any], child: Mapping[str, Any]) -> dict[str, Any]:
    """Apply the native partial child override shape without mutating either input."""
    result = dict(parent)
    for key, value in child.items():
        if key in ("intracellular_chemistry", "protein_synthesis", "metabolism", "plate_attachment", "spreading"):
            result[key] = value
        elif isinstance(result.get(key), Mapping) and isinstance(value, Mapping):
            result[key] = _merged(result[key], value)
        else:
            result[key] = value
    return result


def effective_cell_definitions(settings: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
    """Resolve cell definition parents for validation, keeping the source YAML intact."""
    definitions = settings.get("cell_definitions", ())
    if not definitions:
        return ()
    by_name = {row.get("name"): (index, row) for index, row in enumerate(definitions)}
    if len(by_name) != len(definitions) or None in by_name:
        raise ValueError("Cell definitions require unique names")
    cache: dict[str, dict[str, Any]] = {}
    visiting: set[str] = set()

    def resolve(name: str) -> dict[str, Any]:
        if name in cache:
            return cache[name]
        if name in visiting:
            raise ValueError(f"Cell type inheritance cycle at {name}")
        if name not in by_name:
            raise ValueError(f"Unknown parent cell type {name!r}")
        index, row = by_name[name]
        visiting.add(name)
        parent_name = row.get("parent_type")
        if not parent_name and index:
            parent_name = definitions[0].get("name")
        if parent_name == name:
            base = {}
        elif parent_name:
            base = resolve(parent_name)
        else:
            base = {}
        merged = _merged(base, row)
        visiting.remove(name)
        cache[name] = merged
        return merged

    return tuple(resolve(row["name"]) for row in definitions)


def _check_regulators(regulators, *, species, substrates, chemistry, cell_name, context):
    for regulator in regulators:
        source = regulator.source
        if source == "maintenance_shortfall" and (context != "capacity_regulators" or regulator.effect != "inhibit"):
            raise ValueError("maintenance_shortfall is an inhibitory capacity regulator")
        if source == "species" and regulator.name not in species:
            raise ValueError(f"{cell_name} {context} refers to unknown species {regulator.name!r}")
        if source == "substrate" and regulator.name not in substrates:
            raise ValueError(f"{cell_name} {context} refers to unknown substrate {regulator.name!r}")
        if source in {"unattached_units", "chromosome_imbalance", "missegregated_units"} and not chemistry.mitosis:
            raise ValueError(f"{cell_name} {context} requires mitosis")
        if source == "replication_stress" and chemistry.replication is None:
            raise ValueError(f"{cell_name} {context} requires replication")
        if source == "lesion" and regulator.name not in {c.lesion_class for c in chemistry.lesion_classes}:
            raise ValueError(f"{cell_name} {context} requires a declared lesion class")
        if source == "dna_damage" and chemistry.dna_damage is None:
            raise ValueError(f"{cell_name} {context} requires dna_damage")
        if source == "stalled_forks" and not (chemistry.replication and chemistry.replication.forks):
            raise ValueError(f"{cell_name} {context} requires replication forks")
        if source == "inherited_loci" and not (
            chemistry.replication and chemistry.replication.forks and chemistry.replication.forks.can_collapse
        ):
            raise ValueError(f"{cell_name} {context} requires fork collapse")


def validate_model_settings(settings: Mapping[str, Any]) -> None:
    """Validate protein and ATP references after resolving cell-type inheritance."""
    from .biology import _read_bool

    for cell in settings.get("cell_definitions", ()):
        phenotype = cell.get("phenotype", {})
        network = phenotype.get("intracellular_chemistry", {})
        if "allocation_policy" in network:
            raise ValueError("allocation_policy is derived from the enabled chemistry")
        if (any("compartment" in row for row in network.get("species", ()))
                or any(r.get("law") == "permeation" or "area_um2" in r for r in network.get("reactions", ()))):
            from .chemistry import IntracellularChemistry

            chemistry = IntracellularChemistry._read(network)
            if any(s.compartment in ("nucleus", "cytoplasm") for s in chemistry.species):
                volume = phenotype.get("volume", {})
                if not {"total", "nuclear"} <= volume.keys():
                    raise ValueError("Local compartments require explicit total and nuclear volumes")
                total, nuclear = float(volume["total"]), float(volume["nuclear"])
                if not isfinite(total) or not 0 < nuclear < total:
                    raise ValueError("Local compartments require positive nuclear and cytoplasmic volumes")

    if not _read_bool("track_lineage", settings.get("track_lineage", False)):
        for cell in settings.get("cell_definitions", ()):
            phenotype = cell.get("phenotype", {})
            for section, items in (("intracellular_chemistry", "reactions"), ("protein_synthesis", "proteins")):
                if any("generation" in row for row in phenotype.get(section, {}).get(items, ())):
                    raise ValueError("Generation selectors require track_lineage")
    if not any("protein_synthesis" in p or "coupling" in p.get("metabolism", {}).get("atp", {})
               or {"gene_expression", "mitosis"}.intersection(p.get("intracellular_chemistry", {}))
               for cell in settings.get("cell_definitions", ()) if (p := cell.get("phenotype"))):
        return
    substrates = {
        str(row["name"])
        for row in settings.get("microenvironment_setup", {}).get("substrates", ())
        if "name" in row
    }
    for definition in effective_cell_definitions(settings):
        phenotype = definition.get("phenotype", {})
        raw_synthesis = phenotype.get("protein_synthesis")
        if raw_synthesis is not None and raw_synthesis.get("proteins") == []:
            raw_synthesis = None
        raw_metabolism = phenotype.get("metabolism")
        raw_chemistry = phenotype.get("intracellular_chemistry")
        if raw_synthesis is None and not (raw_chemistry and {"gene_expression", "mitosis"}.intersection(raw_chemistry)) and not (
            isinstance(raw_metabolism, Mapping)
            and isinstance(raw_metabolism.get("atp"), Mapping)
            and "coupling" in raw_metabolism["atp"]
        ):
            continue

        from .biology import Metabolism
        from .chemistry import IntracellularChemistry

        name = str(definition.get("name", "unnamed cell type"))
        synthesis = ProteinSynthesis._read(raw_synthesis) if raw_synthesis is not None else None
        metabolism = Metabolism._read(raw_metabolism) if raw_metabolism is not None else None
        chemistry = IntracellularChemistry._read(raw_chemistry) if raw_chemistry is not None else None
        if chemistry is None:
            raise ValueError(f"{name} protein synthesis or ATP coupling requires intracellular_chemistry")
        species = {item.name: item for item in chemistry.species}
        if len(species) != len(chemistry.species):
            raise ValueError(f"{name} intracellular chemistry requires unique species names")
        reactions = {item.name: item for item in chemistry.reactions}
        if len(reactions) != len(chemistry.reactions):
            raise ValueError(f"{name} intracellular chemistry requires unique reaction names")
        internal = {pool_name for pool_name, item in species.items() if item.substrate is None}
        for item in chemistry.species:
            if item.substrate is not None and item.substrate not in substrates:
                raise ValueError(f"{name} intracellular alias {item.name!r} refers to undeclared substrate {item.substrate!r}")
        for reaction in chemistry.reactions:
            referenced = set(reaction.reactants) | set(reaction.products)
            if reaction.driver is not None:
                referenced.add(reaction.driver)
            if reaction.catalyst is not None:
                referenced.add(reaction.catalyst)
            missing = referenced.difference(species)
            if missing:
                raise ValueError(f"{name} reaction {reaction.name!r} refers to unknown pools {sorted(missing)}")
        if mitosis := chemistry.mitosis:
            cycle = phenotype.get("cycle", {})
            if "code" in cycle and mitosis.phase != {2: 2, 6: 3}.get(int(cycle["code"])):
                raise ValueError("Mitosis must use the final cycle phase")
            _check_regulators(mitosis.regulators(), species=species, substrates=substrates, chemistry=chemistry,
                              cell_name=name, context="mitosis")
        coupling = metabolism.atp.coupling if metabolism and metabolism.atp else None

        assigned = {pool for row in chemistry.division_partition for pool in row.pools}
        reserved = {coupling.energy_pool, coupling.spent_energy_pool} if coupling else set()
        if synthesis:
            reserved.update((synthesis.amino_acid_pool, synthesis.energy_pool, synthesis.spent_energy_pool))
            if synthesis.solid_growth:
                reserved.update(synthesis.solid_growth.proteins)
        if chemistry.gene_expression:
            proteins = {pool for p in synthesis.proteins for pool in (p.name, p.immature_pool)} if synthesis else set()
            if any(g.transcript in reserved | proteins for g in chemistry.gene_expression):
                raise ValueError(f"{name} needs distinct transcript, protein and resource pools")
        if assigned & reserved:
            raise ValueError("Cannot override division_partition of shared resources or structural proteins")
        if coupling is not None:
            if metabolism is None or metabolism.atp is None:
                raise ValueError(f"{name} ATP coupling requires metabolic ATP accounting")
            if metabolism.atp.oxygen not in substrates or metabolism.atp.lactate not in substrates:
                raise ValueError(f"{name} ATP coupling refers to an undeclared ATP-accounting substrate")
            for pool in (coupling.energy_pool, coupling.spent_energy_pool):
                if pool not in internal:
                    raise ValueError(f"{name} ATP coupling requires internal pool {pool!r}")
            energy = species[coupling.energy_pool]
            spent = species[coupling.spent_energy_pool]
            if energy.inventory != spent.inventory:
                raise ValueError(f"{name} ATP and spent-energy pools need matching inventory tags")
            forbidden_recharge = [
                reaction.name for reaction in chemistry.reactions
                if coupling.spent_energy_pool in reaction.reactants or coupling.energy_pool in reaction.products
            ]
            if forbidden_recharge:
                raise ValueError(f"{name} ATP coupling reserves carrier recharge; conflicting reactions: {forbidden_recharge}")
            for reaction in chemistry.reactions:
                spent_amount = reaction.reactants.get(coupling.energy_pool, 0)
                returned = reaction.products.get(coupling.spent_energy_pool, 0)
                if returned < spent_amount or (returned > spent_amount and (reaction.external or not energy.inventory)):
                    raise ValueError(f"{name} ATP consumer {reaction.name!r} must return one spent-energy carrier per ATP")

        if synthesis is None:
            if coupling and coupling.maintenance_memory_min is not None:
                raise ValueError(f"{name} maintenance_memory_min requires a capacity regulator")
            continue
        for key, pool in (("amino_acid_pool", synthesis.amino_acid_pool),
                          ("energy_pool", synthesis.energy_pool),
                          ("spent_energy_pool", synthesis.spent_energy_pool)):
            if pool not in species:
                raise ValueError(f"{name} protein_synthesis {key} refers to unknown pool {pool!r}")
        if synthesis.energy_pool not in internal or synthesis.spent_energy_pool not in internal:
            raise ValueError(f"{name} protein synthesis energy pools must be internal")
        if species[synthesis.energy_pool].inventory != species[synthesis.spent_energy_pool].inventory:
            raise ValueError(f"{name} ATP and spent-energy pools need matching inventory tags")
        amino = species[synthesis.amino_acid_pool]
        if amino.substrate is not None:
            substrate = amino.substrate
            membrane = {item.substrate: item for item in metabolism.membrane} if metabolism else {}
            if substrate not in substrates or substrate not in membrane or not membrane[substrate].transport_only:
                raise ValueError(f"{name} amino_acid_pool alias must use a transport-only membrane substrate")
            if metabolism and metabolism.biosynthesis:
                demands = {item.substrate for item in (*metabolism.biosynthesis.stoichiometry,
                                                       *metabolism.biosynthesis.maintenance)}
                if substrate in demands:
                    raise ValueError(f"{name} transport-only amino acid conflicts with biosynthesis demand")
        if coupling is not None and (
            synthesis.energy_pool != coupling.energy_pool
            or synthesis.spent_energy_pool != coupling.spent_energy_pool
            or synthesis.size_basis != coupling.size_basis
            or synthesis.reference_volume_um3 != coupling.reference_volume_um3
        ):
            raise ValueError(f"{name} protein synthesis and ATP coupling must match pools, size_basis and reference volume")
        if coupling is None:
            for reaction in chemistry.reactions:
                spent_amount = reaction.reactants.get(synthesis.energy_pool, 0)
                if spent_amount and reaction.products.get(synthesis.spent_energy_pool, 0) != spent_amount:
                    raise ValueError(f"{name} ATP consumer {reaction.name!r} must return one spent-energy carrier per ATP")

        _check_regulators(synthesis.capacity_regulators, species=species, substrates=substrates,
                          chemistry=chemistry, cell_name=name, context="capacity_regulators")
        shortfall = any(regulator.source == "maintenance_shortfall" for regulator in synthesis.capacity_regulators)
        if shortfall and (coupling is None or coupling.maintenance_fmol_per_min <= 0
                          or coupling.maintenance_memory_min is None):
            raise ValueError(f"{name} maintenance_shortfall regulation requires coupled maintenance and memory")
        if coupling and coupling.maintenance_memory_min is not None and not shortfall:
            raise ValueError(f"{name} maintenance_memory_min is unused without a maintenance_shortfall regulator")

        targets = {item.name: item for item in synthesis.proteins}
        resource_pools = {synthesis.amino_acid_pool, synthesis.energy_pool, synthesis.spent_energy_pool}
        if set(targets).intersection(resource_pools):
            raise ValueError(f"{name} protein targets cannot alias resource pools")
        immature_pools = [item.immature_pool for item in synthesis.proteins if item.immature_pool]
        if len(set(immature_pools)) != len(immature_pools) or set(immature_pools).intersection(
            set(targets) | resource_pools
        ):
            raise ValueError(f"{name} immature protein pools must be distinct from targets and resources")
        if synthesis.solid_growth:
            if synthesis.size_basis != "solid":
                raise ValueError(f"{name} solid_growth requires size_basis: solid")
            missing = set(synthesis.solid_growth.proteins).difference(targets)
            if missing:
                raise ValueError(f"{name} solid_growth refers to unproduced proteins {sorted(missing)}")
            if metabolism and metabolism.biosynthesis and (metabolism.biosynthesis.volume_per_biomass_fmol or 0) > 0:
                raise ValueError(f"{name} solid_growth conflicts with biomass volume yield")

        for protein in synthesis.proteins:
            if protein.name not in species or protein.name not in internal:
                raise ValueError(f"{name} protein target {protein.name!r} must be an internal mature protein pool")
            mature = species[protein.name]
            if protein.counting is not None:
                if protein.name in chemistry.continuous_pools():
                    raise ValueError(f"{name} counted protein {protein.name!r} has a continuous consumer")
                if mature.initial_fmol not in (None, 0):
                    raise ValueError(
                        f"{name} counted protein {protein.name!r} takes its initial pool from counting.initial_molecules; "
                        "set the chemical species initial_fmol to zero"
                    )
                if synthesis.solid_growth and protein.name in synthesis.solid_growth.proteins:
                    raise ValueError(f"{name} counted protein {protein.name!r} cannot drive solid_growth")
                if chemistry.substeps != 1:
                    raise ValueError(f"{name} counted protein {protein.name!r} requires intracellular_chemistry.substeps: 1")
                if any(protein.name in partition.pools for partition in chemistry.division_partition):
                    raise ValueError(f"{name} counted protein {protein.name!r} uses binomial division and cannot have division_partition")
            identity_tag = protein.name
            if mature.inventory:
                if mature.inventory != {protein.name: 1}:
                    raise ValueError(f"{name} protein {protein.name!r} needs one unit identity inventory tag")
                identity_tag = next(iter(mature.inventory))
            elif any(protein.name in other.inventory and len(other.inventory) > 1
                     for other in chemistry.species):
                raise ValueError(f"{name} protein {protein.name!r} needs an explicit unit tag in complexes")
            if protein.immature_pool:
                if protein.immature_pool not in internal:
                    raise ValueError(f"{name} immature_pool {protein.immature_pool!r} must be internal")
                if protein.immature_pool in {synthesis.amino_acid_pool, synthesis.energy_pool,
                                             synthesis.spent_energy_pool}:
                    raise ValueError(f"{name} immature protein cannot alias a resource pool")
                immature = species[protein.immature_pool]
                if immature.inventory and immature.inventory != {protein.name: 1}:
                    raise ValueError(f"{name} immature and mature pools must preserve protein identity")
                for reaction in reactions.values():
                    if (protein.immature_pool in reaction.reactants or protein.immature_pool in reaction.products
                            or protein.immature_pool in (reaction.driver, reaction.catalyst, reaction.inhibitor)):
                        raise ValueError(f"{name} immature pool {protein.immature_pool} is reserved for maturation")
            for regulator in (*protein.regulators, *protein.turnover_regulators):
                _check_regulators((regulator,), species=species, substrates=substrates,
                                  chemistry=chemistry, cell_name=name, context=f"protein {protein.name!r}")
            if protein.turnover_regulators and protein.half_life_min is None:
                raise ValueError(f"{name} turnover_regulators for {protein.name!r} require half_life_min")
            generated = [f"synthesize_{protein.name}"]
            if protein.maturation_per_min is not None:
                generated.append(f"mature_{protein.name}")
            if protein.half_life_min is not None:
                generated.append(f"degrade_{protein.name}")
            collisions = set(generated).intersection(reactions)
            if collisions:
                raise ValueError(f"{name} protein {protein.name!r} conflicts with generated reactions {sorted(collisions)}")
            def copies(terms):
                return sum(coefficient * species[pool].inventory.get(identity_tag, int(pool == identity_tag))
                           for pool, coefficient in terms.items())

            for reaction in chemistry.reactions:
                if protein.counting is not None and (
                    protein.name in reaction.reactants or protein.name in reaction.products or
                    protein.name in (reaction.driver, reaction.catalyst, reaction.inhibitor)
                ):
                    raise ValueError(f"{name} counted protein {protein.name!r} must remain a free pool outside generated turnover")
                delta = copies(reaction.products) - copies(reaction.reactants)
                if delta > 1e-10:
                    raise ValueError(f"{name} explicit source for {identity_tag} in {reaction.name}")
                if delta < -1e-10 and reaction.name not in protein.degradation_reactions:
                    raise ValueError(f"{name} unspecified net protein loss for {identity_tag} in {reaction.name}")
            for reaction_name in protein.degradation_reactions:
                if reaction_name not in reactions:
                    raise ValueError(f"{name} protein {protein.name!r} refers to unknown degradation reaction {reaction_name!r}")
                reaction = reactions[reaction_name]
                if reaction.law != "first_order":
                    raise ValueError(f"{name} degradation reaction {reaction_name!r} must be first_order")
                unknown_pools = set(reaction.reactants) | set(reaction.products)
                unknown_pools.difference_update(species)
                if reaction.driver not in species:
                    unknown_pools.add(str(reaction.driver))
                if unknown_pools:
                    raise ValueError(f"{name} degradation reaction {reaction_name!r} refers to unknown pools {sorted(unknown_pools)}")
                if synthesis.amino_acid_pool in reaction.products:
                    raise ValueError(f"{name} turnover credits recycled residues automatically")
                if reaction.driver == protein.name or reaction.driver not in reaction.reactants:
                    raise ValueError(f"{name} degradation reaction {reaction_name!r} must consume its first-order driver")
                if abs(copies(reaction.reactants) - copies(reaction.products) - 1) > 1e-12:
                    raise ValueError(f"{name} degradation reaction {reaction_name!r} must lose one {identity_tag} copy")
                tags = {tag for pool in (*reaction.reactants, *reaction.products) for tag in species[pool].inventory}
                unbalanced = [tag for tag in tags if tag != identity_tag and abs(
                    sum(coefficient * species[pool].inventory.get(tag, 0) for pool, coefficient in reaction.reactants.items())
                    - sum(coefficient * species[pool].inventory.get(tag, 0) for pool, coefficient in reaction.products.items())
                ) > 1e-12]
                if unbalanced:
                    raise ValueError(f"{name} degradation reaction {reaction_name!r} has unbalanced partner tags {unbalanced}")

        selected_degradations = [reaction_name for protein in synthesis.proteins
                                 for reaction_name in protein.degradation_reactions]
        if len(selected_degradations) != len(set(selected_degradations)):
            raise ValueError(f"{name} degradation reactions cannot be assigned to multiple protein identities")

