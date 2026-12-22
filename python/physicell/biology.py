"""Typed cell responses and tissue inputs shared by authored and imported models."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from math import isfinite
from numbers import Real
from os import PathLike
from typing import Any, Literal

from .protein import ATPCoupling


def _name(name: str) -> None:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("A substrate name is required")


def _positive(name: str, value: float, *, zero_ok: bool = False) -> None:
    if (not isinstance(value, Real) or isinstance(value, bool) or not isfinite(value)
            or value < 0 or (not zero_ok and value == 0)):
        bound = "nonnegative" if zero_ok else "positive"
        raise ValueError(f"{name} must be finite and {bound}")


def _fraction(name: str, value: float) -> None:
    _positive(name, value, zero_ok=True)
    if value > 1:
        raise ValueError(f"{name} must be between zero and one")


@dataclass(frozen=True, kw_only=True)
class MichaelisMenten:
    """Saturable uptake in fmol/cell/min. Half-saturation uses the substrate's units."""

    substrate: str
    max_rate: float
    half_saturation: float
    hypoxic_uptake_factor: float = 1

    def __post_init__(self) -> None:
        _name(self.substrate)
        _positive("max_rate", self.max_rate)
        _positive("half_saturation", self.half_saturation)
        _positive("hypoxic_uptake_factor", self.hypoxic_uptake_factor)


@dataclass(frozen=True, kw_only=True)
class ReversibleCarrier:
    """One saturable, reversible carrier per substrate with optional external competition."""

    capacity_fmol_per_min: float
    half_mM: float
    competitor: str | None = None
    competitor_half_mM: float | None = None

    def __post_init__(self):
        _positive("capacity_fmol_per_min", self.capacity_fmol_per_min, zero_ok=True)
        _positive("half_mM", self.half_mM)
        if (self.competitor is None) != (self.competitor_half_mM is None):
            raise ValueError("Specify a competitor and its affinity together")
        if self.competitor is not None:
            _name(self.competitor)
            _positive("competitor_half_mM", self.competitor_half_mM)

    @classmethod
    def _read(cls, row):
        return cls(**{k: float(v) if k != "competitor" and isinstance(v, str) else v for k, v in row.items()})


@dataclass(frozen=True, kw_only=True)
class MembraneExchange:
    """Reversible membrane exchange with an intracellular substrate pool.

    Permeabilities use the Mao et al. Eq. S8 membrane mass-transfer coefficients
    in micron/min. The intracellular concentration starts in mM and the cell's
    current volume sets its capacity. Optional transfer fractions default to
    zero, so an unconfigured pool is not released or transferred.
    """

    substrate: str
    kin: float
    kout: float
    initial_concentration: float = 0.0
    lysis_release_fraction: float = 0.0
    ingestion_transfer_fraction: float = 0.0
    transport_only: bool = False
    carrier: ReversibleCarrier | None = None

    def __post_init__(self) -> None:
        _name(self.substrate)
        if self.carrier is not None and (not isinstance(self.carrier, ReversibleCarrier)
                                         or not self.transport_only or self.carrier.competitor == self.substrate):
            raise ValueError("A carrier requires transport_only and a distinct competitor")
        if not isinstance(self.transport_only, bool):
            raise TypeError("Membrane transport_only must be a bool")
        _positive("kin", self.kin, zero_ok=self.transport_only)
        _positive("kout", self.kout, zero_ok=self.transport_only)
        _positive("initial_concentration", self.initial_concentration, zero_ok=True)
        _fraction("lysis_release_fraction", self.lysis_release_fraction)
        _fraction("ingestion_transfer_fraction", self.ingestion_transfer_fraction)


@dataclass(frozen=True, kw_only=True)
class ATPAccounting:
    """Opt-in oxidative/glycolytic ATP production-rate accounting.

    Formula follows Desousa et al. 2023 (PMC10561364): ATP_OxPhos =
    p_to_o2 * (OCR_ATP + leak_weight * OCR_Leak), and ATP_Glyco =
    glycolytic_atp_per_lactate * lactate release. Total oxygen uptake is
    partitioned explicitly into ATP-linked and leak fractions; no ATP pool is
    represented.
    """

    oxygen: str
    lactate: str
    p_to_o2: float
    leak_weight: float
    atp_linked_fraction: float
    leak_fraction: float
    glycolytic_atp_per_lactate: float
    coupling: ATPCoupling | None = None

    def __post_init__(self) -> None:
        _name(self.oxygen)
        _name(self.lactate)
        if self.oxygen == self.lactate:
            raise ValueError("ATP accounting oxygen and lactate must be different substrates")
        _positive("p_to_o2", self.p_to_o2)
        _fraction("leak_weight", self.leak_weight)
        _fraction("atp_linked_fraction", self.atp_linked_fraction)
        _fraction("leak_fraction", self.leak_fraction)
        if self.atp_linked_fraction + self.leak_fraction > 1.0 + 1e-12:
            raise ValueError("atp_linked_fraction and leak_fraction cannot sum above one")
        _positive("glycolytic_atp_per_lactate", self.glycolytic_atp_per_lactate, zero_ok=True)
        if self.coupling is not None and not isinstance(self.coupling, ATPCoupling):
            raise TypeError("ATP accounting coupling requires an ATPCoupling value")


@dataclass(frozen=True, kw_only=True)
class BiomassStoichiometry:
    """One biomass precursor requirement in fmol substrate per fmol biomass."""

    substrate: str
    coefficient: float

    def __post_init__(self) -> None:
        _name(self.substrate)
        _positive("coefficient", self.coefficient)


@dataclass(frozen=True, kw_only=True)
class MaintenanceDemand:
    """One non-growth substrate demand in fmol substrate per cell per minute."""

    substrate: str
    rate: float

    def __post_init__(self) -> None:
        _name(self.substrate)
        _positive("rate", self.rate, zero_ok=True)


@dataclass(frozen=True, kw_only=True)
class Biosynthesis:
    """Explicit stoichiometric biomass demand with separate maintenance.

    Precursor coefficients are fmol substrate per fmol biomass; maintenance
    rates are fmol substrate per cell per minute; requested_biomass_rate is
    fmol biomass per cell per minute. Allocation pays maintenance first, limits
    actual biomass by the least-supplied precursor, and conserves the substrate
    supply budget. No cell-line composition or absolute rate is implied.
    """

    stoichiometry: Sequence[BiomassStoichiometry]
    maintenance: Sequence[MaintenanceDemand]
    requested_biomass_rate: float
    volume_per_biomass_fmol: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "stoichiometry", tuple(self.stoichiometry))
        object.__setattr__(self, "maintenance", tuple(self.maintenance))
        if not self.stoichiometry:
            raise ValueError("Biosynthesis requires at least one stoichiometry component")
        if any(not isinstance(item, BiomassStoichiometry) for item in self.stoichiometry):
            raise TypeError("Biosynthesis stoichiometry must contain BiomassStoichiometry values")
        if any(not isinstance(item, MaintenanceDemand) for item in self.maintenance):
            raise TypeError("Biosynthesis maintenance must contain MaintenanceDemand values")
        if len({item.substrate for item in self.stoichiometry}) != len(self.stoichiometry):
            raise ValueError("Biosynthesis stoichiometry requires unique substrates")
        if len({item.substrate for item in self.maintenance}) != len(self.maintenance):
            raise ValueError("Biosynthesis maintenance requires unique substrates")
        _positive("requested_biomass_rate", self.requested_biomass_rate, zero_ok=True)
        if self.volume_per_biomass_fmol is not None:
            _positive("volume_per_biomass_fmol", self.volume_per_biomass_fmol)

    @classmethod
    def _read(cls, settings: Mapping[str, Any]) -> Biosynthesis:
        return cls(
            stoichiometry=[
                BiomassStoichiometry(substrate=row["substrate"], coefficient=float(row["coefficient"]))
                for row in settings["stoichiometry"]
            ],
            maintenance=[
                MaintenanceDemand(substrate=row["substrate"], rate=float(row["rate"]))
                for row in settings["maintenance"]
            ],
            requested_biomass_rate=float(settings["requested_biomass_rate"]),
            volume_per_biomass_fmol=(float(settings["volume_per_biomass_fmol"])
                                      if "volume_per_biomass_fmol" in settings else None),
        )


@dataclass(frozen=True, kw_only=True)
class Oxidation:
    """Explicit oxygen-coupled intracellular substrate oxidation through a membrane pool.

    The substrate must have uptake and membrane exchange configured. Oxygen and
    product name other concentration fields; oxygen_per_substrate and
    product_per_substrate are required stoichiometric inputs.
    """

    substrate: str
    oxygen: str
    product: str
    oxygen_per_substrate: float
    product_per_substrate: float

    def __post_init__(self) -> None:
        _name(self.substrate)
        _name(self.oxygen)
        _name(self.product)
        if len({self.substrate, self.oxygen, self.product}) != 3:
            raise ValueError("Oxidation substrate, oxygen and product must be different")
        _positive("oxygen_per_substrate", self.oxygen_per_substrate)
        _positive("product_per_substrate", self.product_per_substrate, zero_ok=True)

    @classmethod
    def _read(cls, settings: Mapping[str, Any]) -> Oxidation:
        return cls(
            substrate=settings["substrate"],
            oxygen=settings["oxygen"],
            product=settings["product"],
            oxygen_per_substrate=float(settings["oxygen_per_substrate"]),
            product_per_substrate=float(settings["product_per_substrate"]),
        )


@dataclass(frozen=True, kw_only=True)
class CarbonSpecies:
    """One carbon-entry network species and its conserved carbon atom count."""

    substrate: str
    carbon_atoms: int

    def __post_init__(self) -> None:
        _name(self.substrate)
        if (isinstance(self.carbon_atoms, bool) or not isinstance(self.carbon_atoms, int)
                or self.carbon_atoms <= 0):
            raise ValueError("carbon_atoms must be a positive integer")


@dataclass(frozen=True, kw_only=True)
class CarbonTerm:
    """One stoichiometric coefficient in a carbon-entry reaction."""

    substrate: str
    coefficient: float

    def __post_init__(self) -> None:
        _name(self.substrate)
        _positive("coefficient", self.coefficient)


@dataclass(frozen=True, kw_only=True)
class CarbonReaction:
    """One ordered reaction in a conserved carbon-entry network."""

    name: str
    inputs: Sequence[CarbonTerm]
    outputs: Sequence[CarbonTerm]
    requested_rate: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Carbon reaction name is required")
        object.__setattr__(self, "inputs", tuple(self.inputs))
        object.__setattr__(self, "outputs", tuple(self.outputs))
        if not self.inputs or not self.outputs:
            raise ValueError("Carbon reaction requires nonempty inputs and outputs")
        if any(not isinstance(item, CarbonTerm) for item in (*self.inputs, *self.outputs)):
            raise TypeError("Carbon reaction inputs and outputs must contain CarbonTerm values")
        for label, terms in (("inputs", self.inputs), ("outputs", self.outputs)):
            if len({item.substrate for item in terms}) != len(terms):
                raise ValueError(f"Carbon reaction {self.name} {label} requires unique substrates")
        if {item.substrate for item in self.inputs} & {item.substrate for item in self.outputs}:
            raise ValueError(f"Carbon reaction {self.name} cannot have the same species as input and output")
        _positive("requested_rate", self.requested_rate, zero_ok=True)


@dataclass(frozen=True, kw_only=True)
class CarbonEntry:
    """Ordered carbon-balanced conversion network over intracellular membrane pools.

    Every species must have uptake and membrane exchange configured. Each
    reaction conserves carbon atoms exactly and is limited by its requested
    rate (fmol/cell/min) and available input pool over the timestep. No
    cell-line rate or composition is implied.
    """

    species: Sequence[CarbonSpecies]
    reactions: Sequence[CarbonReaction]

    def __post_init__(self) -> None:
        object.__setattr__(self, "species", tuple(self.species))
        object.__setattr__(self, "reactions", tuple(self.reactions))
        if not self.species:
            raise ValueError("Carbon entry requires at least one species")
        if not self.reactions:
            raise ValueError("Carbon entry requires at least one reaction")
        if any(not isinstance(item, CarbonSpecies) for item in self.species):
            raise TypeError("Carbon entry species must contain CarbonSpecies values")
        if any(not isinstance(item, CarbonReaction) for item in self.reactions):
            raise TypeError("Carbon entry reactions must contain CarbonReaction values")
        names = {item.substrate: item for item in self.species}
        if len(names) != len(self.species):
            raise ValueError("Carbon entry requires unique species")
        reaction_names: set[str] = set()
        for reaction in self.reactions:
            if reaction.name in reaction_names:
                raise ValueError(f"Duplicate carbon reaction {reaction.name}")
            reaction_names.add(reaction.name)
            for label, terms in (("inputs", reaction.inputs), ("outputs", reaction.outputs)):
                for term in terms:
                    if term.substrate not in names:
                        raise ValueError(f"{reaction.name} {label} references unknown species {term.substrate}")
            carbon_in = sum(names[item.substrate].carbon_atoms * item.coefficient for item in reaction.inputs)
            carbon_out = sum(names[item.substrate].carbon_atoms * item.coefficient for item in reaction.outputs)
            if abs(carbon_in - carbon_out) > 1e-9 * max(1.0, carbon_in, carbon_out):
                raise ValueError(
                    f"{reaction.name} does not conserve carbon: {carbon_in} in vs {carbon_out} out")

    @classmethod
    def _read(cls, settings: Mapping[str, Any]) -> CarbonEntry:
        def carbon_atoms(value: Any) -> int:
            if isinstance(value, str):
                try:
                    value = int(value)
                except ValueError as error:
                    raise ValueError("carbon_atoms must be a positive integer") from error
            return value

        return cls(
            species=[
                CarbonSpecies(substrate=row["substrate"], carbon_atoms=carbon_atoms(row["carbon_atoms"]))
                for row in settings["species"]
            ],
            reactions=[
                CarbonReaction(
                    name=row["name"],
                    inputs=[CarbonTerm(substrate=item["substrate"], coefficient=float(item["coefficient"]))
                            for item in row["inputs"]],
                    outputs=[CarbonTerm(substrate=item["substrate"], coefficient=float(item["coefficient"]))
                             for item in row["outputs"]],
                    requested_rate=float(row["requested_rate"]),
                )
                for row in settings["reactions"]
            ],
        )


@dataclass(frozen=True, kw_only=True)
class Glycolysis:
    """Net product release and optional explicit acid-equivalent release.

    ``glucose`` and ``lactate`` name two explicit concentration fields; no field
    names are implied. ``acid`` and ``acid_per_lactate`` enable a separate
    release product at an explicit ratio to the product flux.
    """

    glucose: str
    lactate: str
    lactate_per_glucose: float
    hypoxic_lactate_per_glucose: float | None = None
    acid: str | None = None
    acid_per_lactate: float | None = None

    def __post_init__(self) -> None:
        _name(self.glucose)
        _name(self.lactate)
        if self.glucose == self.lactate:
            raise ValueError("Glucose and lactate must be different substrates")
        for key in ("lactate_per_glucose", "hypoxic_lactate_per_glucose"):
            value = getattr(self, key)
            if key == "hypoxic_lactate_per_glucose" and value is None:
                continue
            _positive(key, value, zero_ok=True)
            if value > 2:
                raise ValueError(f"{key} must be between zero and two lactates per glucose")
        if (self.acid is None) != (self.acid_per_lactate is None):
            raise ValueError("Glycolysis acid and acid_per_lactate must be specified together")
        if self.acid is not None:
            _name(self.acid)
            if self.acid in (self.glucose, self.lactate):
                raise ValueError("Glycolysis acid must differ from glucose and lactate")
            _positive("acid_per_lactate", self.acid_per_lactate)

    @classmethod
    def _read(cls, settings: Mapping[str, Any]) -> Glycolysis:
        if "hypoxic_uptake_factor" in settings:
            raise ValueError(
                "Glycolysis hypoxic_uptake_factor moved to uptake[].hypoxic_uptake_factor; "
                "remove it from glycolysis")
        if "glucose" not in settings or "lactate" not in settings:
            raise ValueError("Glycolysis requires explicit glucose and lactate substrate names")
        return cls(
            glucose=settings["glucose"],
            lactate=settings["lactate"],
            lactate_per_glucose=float(settings["lactate_per_glucose"]),
            hypoxic_lactate_per_glucose=(
                float(settings["hypoxic_lactate_per_glucose"])
                if "hypoxic_lactate_per_glucose" in settings else None),
            acid=settings.get("acid"),
            acid_per_lactate=(float(settings["acid_per_lactate"])
                              if "acid_per_lactate" in settings else None),
        )


@dataclass(frozen=True, kw_only=True)
class Conversion:
    """Net product released per substrate taken up, optionally modulated by HypoxiaResponse."""

    substrate: str
    product: str
    yield_per_uptake: float
    hypoxic_yield_per_uptake: float | None = None

    def __post_init__(self) -> None:
        _name(self.substrate)
        _name(self.product)
        if self.substrate == self.product:
            raise ValueError("Conversion substrate and product must be different")
        for key in ("yield_per_uptake", "hypoxic_yield_per_uptake"):
            value = getattr(self, key)
            if key == "hypoxic_yield_per_uptake" and value is None:
                continue
            _positive(key, value, zero_ok=True)

    @classmethod
    def _read(cls, settings: Mapping[str, Any]) -> Conversion:
        return cls(
            substrate=settings["substrate"],
            product=settings["product"],
            yield_per_uptake=float(settings["yield_per_uptake"]),
            hypoxic_yield_per_uptake=(float(settings["hypoxic_yield_per_uptake"])
                                      if "hypoxic_yield_per_uptake" in settings else None),
        )

def _read_bool(name: str, value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
    raise ValueError(f"{name} must be true or false")


@dataclass(frozen=True, kw_only=True)
class Metabolism:
    """Nutrient uptake and optional substrate-to-product release in living cells."""

    uptake: Sequence[MichaelisMenten] = ()
    membrane: Sequence[MembraneExchange] = ()
    glycolysis: Glycolysis | None = None
    conversions: Sequence[Conversion] = ()
    atp: ATPAccounting | None = None
    biosynthesis: Biosynthesis | None = None
    oxidation: Oxidation | None = None
    carbon_entry: CarbonEntry | None = None
    share_voxel_response: bool = False
    support_footprint: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.share_voxel_response, bool):
            raise TypeError("Metabolism share_voxel_response must be a bool")
        if not isinstance(self.support_footprint, bool):
            raise TypeError("Metabolism support_footprint must be a bool")
        if self.support_footprint and any(item.carrier for item in self.membrane):
            raise ValueError("A carrier requires single-voxel membrane exchange")
        if self.support_footprint and self.share_voxel_response:
            raise ValueError("Metabolism support_footprint and share_voxel_response are mutually exclusive")
        object.__setattr__(self, "uptake", tuple(self.uptake))
        object.__setattr__(self, "membrane", tuple(self.membrane))
        object.__setattr__(self, "conversions", tuple(self.conversions))
        if any(not isinstance(rate, MichaelisMenten) for rate in self.uptake):
            raise TypeError("Metabolism uptake must contain MichaelisMenten values")
        if any(not isinstance(item, MembraneExchange) for item in self.membrane):
            raise TypeError("Metabolism membrane must contain MembraneExchange values")
        if any(not isinstance(item, Conversion) for item in self.conversions):
            raise TypeError("Metabolism conversions must contain Conversion values")
        nutrients = {rate.substrate for rate in self.uptake}
        if len(nutrients) != len(self.uptake):
            raise ValueError("Specify metabolic uptake only once per substrate")
        transported = {item.substrate for item in self.membrane}
        if len(transported) != len(self.membrane):
            raise ValueError("Specify membrane exchange only once per substrate")
        for item in self.membrane:
            if item.transport_only and item.substrate in nutrients:
                raise ValueError(f"Transport-only membrane cannot declare metabolic uptake of {item.substrate!r}")
            if not item.transport_only and item.substrate not in nutrients:
                raise ValueError(f"Membrane exchange requires uptake of {item.substrate!r}")
        products: set[str] = set()
        if self.glycolysis is not None:
            if not isinstance(self.glycolysis, Glycolysis):
                raise TypeError("Metabolism glycolysis requires a Glycolysis value")
            if self.glycolysis.glucose not in nutrients:
                raise ValueError(f"Glycolysis requires uptake of {self.glycolysis.glucose!r}")
            products.add(self.glycolysis.lactate)
            if self.glycolysis.acid is not None:
                if self.glycolysis.acid in products:
                    raise ValueError("Specify metabolic release only once per product")
                products.add(self.glycolysis.acid)
        for conversion in self.conversions:
            if conversion.substrate not in nutrients:
                raise ValueError(f"Conversion requires uptake of {conversion.substrate!r}")
            if conversion.product in products:
                raise ValueError("Specify metabolic release only once per product")
            products.add(conversion.product)
        if self.atp is not None:
            if not isinstance(self.atp, ATPAccounting):
                raise TypeError("Metabolism atp requires an ATPAccounting value")
            if self.atp.oxygen not in nutrients:
                raise ValueError(f"ATP accounting requires uptake of {self.atp.oxygen!r}")
            if self.atp.lactate not in products:
                raise ValueError(f"ATP accounting requires release of {self.atp.lactate!r}")
        if self.biosynthesis is not None:
            if not isinstance(self.biosynthesis, Biosynthesis):
                raise TypeError("Metabolism biosynthesis requires a Biosynthesis value")
            for item in (*self.biosynthesis.stoichiometry, *self.biosynthesis.maintenance):
                if item.substrate not in nutrients:
                    raise ValueError(f"Biosynthesis requires uptake of {item.substrate!r}")
        if self.oxidation is not None:
            if not isinstance(self.oxidation, Oxidation):
                raise TypeError("Metabolism oxidation requires an Oxidation value")
            if self.oxidation.substrate not in nutrients:
                raise ValueError(f"Oxidation requires uptake of {self.oxidation.substrate!r}")
            if self.oxidation.substrate not in transported:
                raise ValueError(f"Oxidation requires membrane exchange for {self.oxidation.substrate!r}")
            if self.oxidation.product in products:
                raise ValueError(f"Oxidation product conflicts with another release product: {self.oxidation.product!r}")
        if self.carbon_entry is not None:
            if not isinstance(self.carbon_entry, CarbonEntry):
                raise TypeError("Metabolism carbon_entry requires a CarbonEntry value")
            for item in self.carbon_entry.species:
                if item.substrate not in nutrients:
                    raise ValueError(f"Carbon entry requires uptake of {item.substrate!r}")
                if item.substrate not in transported:
                    raise ValueError(f"Carbon entry requires membrane exchange for {item.substrate!r}")

    def _settings(self) -> dict[str, Any]:
        uptake = []
        for rate in self.uptake:
            row = {"substrate": rate.substrate, "max_rate": rate.max_rate, "half_saturation": rate.half_saturation}
            if rate.hypoxic_uptake_factor != 1:
                row["hypoxic_uptake_factor"] = rate.hypoxic_uptake_factor
            uptake.append(row)
        settings: dict[str, Any] = {"uptake": uptake}
        if self.share_voxel_response:
            settings["share_voxel_response"] = True
        if self.support_footprint:
            settings["support_footprint"] = True
        if self.membrane:
            settings["membrane"] = [
                {key: ({k: v for k, v in value.items() if v is not None} if key == "carrier" else value)
                 for key, value in asdict(item).items() if value is not None and (key != "transport_only" or value)}
                for item in self.membrane
            ]
        if self.glycolysis is not None:
            settings["glycolysis"] = {k: v for k, v in asdict(self.glycolysis).items() if v is not None}
        if self.conversions:
            settings["conversions"] = [
                {k: v for k, v in asdict(item).items() if v is not None}
                for item in self.conversions
            ]
        if self.atp is not None:
            settings["atp"] = {
                "oxygen": self.atp.oxygen,
                "lactate": self.atp.lactate,
                "p_to_o2": self.atp.p_to_o2,
                "leak_weight": self.atp.leak_weight,
                "atp_linked_fraction": self.atp.atp_linked_fraction,
                "leak_fraction": self.atp.leak_fraction,
                "glycolytic_atp_per_lactate": self.atp.glycolytic_atp_per_lactate,
            }
            if self.atp.coupling is not None:
                settings["atp"]["coupling"] = {
                    key: value for key, value in asdict(self.atp.coupling).items() if value is not None
                }
        if self.biosynthesis is not None:
            settings["biosynthesis"] = {
                "stoichiometry": [asdict(item) for item in self.biosynthesis.stoichiometry],
                "maintenance": [asdict(item) for item in self.biosynthesis.maintenance],
                "requested_biomass_rate": self.biosynthesis.requested_biomass_rate,
            }
            if self.biosynthesis.volume_per_biomass_fmol is not None:
                settings["biosynthesis"]["volume_per_biomass_fmol"] = self.biosynthesis.volume_per_biomass_fmol
        if self.oxidation is not None:
            settings["oxidation"] = asdict(self.oxidation)
        if self.carbon_entry is not None:
            settings["carbon_entry"] = {
                "species": [asdict(item) for item in self.carbon_entry.species],
                "reactions": [
                    {
                        "name": reaction.name,
                        "inputs": [asdict(item) for item in reaction.inputs],
                        "outputs": [asdict(item) for item in reaction.outputs],
                        "requested_rate": reaction.requested_rate,
                    }
                    for reaction in self.carbon_entry.reactions
                ],
            }
        return settings

    @classmethod
    def _read(cls, settings: Mapping[str, Any]) -> Metabolism:
        return cls(
            uptake=[
                MichaelisMenten(substrate=row["substrate"], max_rate=float(row["max_rate"]),
                                half_saturation=float(row["half_saturation"]),
                                hypoxic_uptake_factor=float(row.get("hypoxic_uptake_factor", 1)))
                for row in settings["uptake"]
            ],
            membrane=[
                MembraneExchange(
                    substrate=row["substrate"],
                    carrier=ReversibleCarrier._read(row["carrier"]) if "carrier" in row else None,
                    kin=float(row["kin"]),
                    kout=float(row["kout"]),
                    initial_concentration=float(row.get("initial_concentration", 0)),
                    lysis_release_fraction=float(row.get("lysis_release_fraction", 0)),
                    ingestion_transfer_fraction=float(row.get("ingestion_transfer_fraction", 0)),
                    transport_only=_read_bool("transport_only", row.get("transport_only", False)),
                )
                for row in settings.get("membrane", [])
            ],
            glycolysis=Glycolysis._read(settings["glycolysis"]) if "glycolysis" in settings else None,
            conversions=[
                Conversion._read(row) for row in settings.get("conversions", [])
            ],
            atp=(ATPAccounting(
                oxygen=settings["atp"]["oxygen"],
                lactate=settings["atp"]["lactate"],
                p_to_o2=float(settings["atp"]["p_to_o2"]),
                leak_weight=float(settings["atp"]["leak_weight"]),
                atp_linked_fraction=float(settings["atp"]["atp_linked_fraction"]),
                leak_fraction=float(settings["atp"]["leak_fraction"]),
                glycolytic_atp_per_lactate=float(settings["atp"]["glycolytic_atp_per_lactate"]),
                coupling=(ATPCoupling._read(settings["atp"]["coupling"])
                          if "coupling" in settings["atp"] else None),
            ) if "atp" in settings else None),
            biosynthesis=Biosynthesis._read(settings["biosynthesis"]) if "biosynthesis" in settings else None,
            oxidation=Oxidation._read(settings["oxidation"]) if "oxidation" in settings else None,
            carbon_entry=CarbonEntry._read(settings["carbon_entry"]) if "carbon_entry" in settings else None,
            share_voxel_response=_read_bool("share_voxel_response", settings.get("share_voxel_response", False)),
            support_footprint=_read_bool("support_footprint", settings.get("support_footprint", False)),
        )


@dataclass(frozen=True, kw_only=True)
class MinimumSupply:
    """Enable cycle entry with increasing concentration or realized uptake in fmol/min."""

    substrate: str
    half_response: float
    source: Literal["concentration", "uptake"] = "concentration"
    power: float = 1

    def __post_init__(self) -> None:
        _name(self.substrate)
        if self.source not in ("concentration", "uptake"):
            raise ValueError("Nutrient source must be concentration or uptake")
        _positive("half_response", self.half_response)
        _positive("power", self.power)


@dataclass(frozen=True, kw_only=True)
class PressureInhibition:
    """Reduce cycle entry as the existing mechanics pressure signal increases."""

    half_response: float
    power: float = 1

    def __post_init__(self) -> None:
        _positive("half_response", self.half_response)
        _positive("power", self.power)


@dataclass(frozen=True, kw_only=True)
class GrowthControl:
    """Control the rate of leaving the first live phase. Empty controls clear inherited gates."""

    nutrient: MinimumSupply | None = None
    crowding: PressureInhibition | None = None
    biomass: MinimumBiomass | None = None

    def _settings(self) -> dict[str, Any]:
        return {key: value for key, value in asdict(self).items() if value is not None}

    @classmethod
    def _read(cls, settings: Mapping[str, Any]) -> GrowthControl:
        nutrient, crowding = settings.get("nutrient"), settings.get("crowding")
        biomass = settings.get("biomass")
        return cls(
            nutrient=MinimumSupply(substrate=nutrient["substrate"], source=nutrient.get("source", "concentration"),
                                   half_response=float(nutrient["half_response"]), power=float(nutrient.get("power", 1)))
            if nutrient is not None else None,
            crowding=PressureInhibition(half_response=float(crowding["half_response"]),
                                        power=float(crowding.get("power", 1))) if crowding is not None else None,
            biomass=MinimumBiomass(half_response=float(biomass["half_response"]),
                                   power=float(biomass.get("power", 1))) if biomass is not None else None,
        )


@dataclass(frozen=True, kw_only=True)
class MinimumBiomass:
    """Enable cycle entry with increasing realized biomass production in fmol/cell/min."""

    half_response: float
    power: float = 1

    def __post_init__(self) -> None:
        _positive("half_response", self.half_response)
        _positive("power", self.power)


@dataclass(frozen=True, kw_only=True)
class HypoxiaResponse:
    """Accumulate a bounded low-oxygen exposure signal with separate recovery kinetics."""

    oxygen: str
    threshold: float
    induction_time: float
    recovery_time: float
    initial: float = 0

    def __post_init__(self) -> None:
        _name(self.oxygen)
        for key in ("threshold", "induction_time", "recovery_time"):
            _positive(key, getattr(self, key))
        _fraction("initial", self.initial)


@dataclass(frozen=True, kw_only=True)
class ContactGuidance:
    """Align motility with local fibers. Zero strength preserves the original path."""

    strength: float

    def __post_init__(self) -> None:
        _fraction("strength", self.strength)


@dataclass(frozen=True, kw_only=True)
class BufferComponent:
    """One explicit weak-acid/base or open CO2/HCO3- buffer component."""

    name: str
    pka: float
    kind: Literal["closed", "open_co2"] = "closed"
    total_mM: float = 0.0
    co2_mM: float = 0.0

    def __post_init__(self) -> None:
        _name(self.name)
        _positive("pka", self.pka)
        if self.pka > 14:
            raise ValueError("pka must be at most fourteen")
        _positive("total_mM", self.total_mM, zero_ok=True)
        _positive("co2_mM", self.co2_mM, zero_ok=True)
        if self.kind == "closed":
            if self.total_mM <= 0 or self.co2_mM != 0:
                raise ValueError("Closed buffer requires positive total_mM and zero co2_mM")
        elif self.kind == "open_co2":
            if self.co2_mM <= 0 or self.total_mM != 0:
                raise ValueError("Open CO2 buffer requires positive co2_mM and zero total_mM")
        else:
            raise ValueError("Unknown buffer component kind")


@dataclass(frozen=True, kw_only=True)
class BufferModel:
    """Model-level equilibrium extracellular buffer/ph readout inputs."""

    acid_field: str
    initial_ph: float
    water_p_kw: float
    components: Sequence[BufferComponent]
    share_voxel_response: bool = False

    def __post_init__(self) -> None:
        _name(self.acid_field)
        if not isinstance(self.share_voxel_response, bool):
            raise TypeError("BufferModel share_voxel_response must be a bool")
        _positive("initial_ph", self.initial_ph, zero_ok=True)
        if self.initial_ph > 14:
            raise ValueError("initial_ph must be at most fourteen")
        _positive("water_p_kw", self.water_p_kw)
        object.__setattr__(self, "components", tuple(self.components))
        if not self.components or len(self.components) > 8:
            raise ValueError("Buffer model requires one to eight components")
        if any(not isinstance(item, BufferComponent) for item in self.components):
            raise TypeError("Buffer model components must contain BufferComponent values")
        if len({item.name for item in self.components}) != len(self.components):
            raise ValueError("Buffer components require unique names")

    def _settings(self) -> dict[str, Any]:
        settings = {
            "acid_field": self.acid_field,
            "initial_ph": self.initial_ph,
            "water_p_kw": self.water_p_kw,
            "components": [asdict(item) for item in self.components],
        }
        if self.share_voxel_response:
            settings["share_voxel_response"] = True
        return settings

    @classmethod
    def _read(cls, settings: Mapping[str, Any]) -> BufferModel:
        return cls(
            acid_field=settings["acid_field"],
            initial_ph=float(settings["initial_ph"]),
            water_p_kw=float(settings["water_p_kw"]),
            components=[
                BufferComponent(
                    name=row["name"], pka=float(row["pka"]), kind=row.get("kind", "closed"),
                    total_mM=float(row.get("total_mM", 0)), co2_mM=float(row.get("co2_mM", 0)))
                for row in settings["components"]
            ],
            share_voxel_response=_read_bool("share_voxel_response",
                                            settings.get("share_voxel_response", False)),
        )


@dataclass(frozen=True, kw_only=True)
class MediumChange:
    """Replace, concentrate or withdraw and return a sample at a diffusion boundary."""

    time: float
    substrate: str
    action: Literal["replace", "evaporate", "return"] = "replace"
    fraction: float = 0
    concentration: float = 0

    def __post_init__(self) -> None:
        _name(self.substrate)
        _positive("time", self.time, zero_ok=True)
        _fraction("fraction", self.fraction)
        _positive("concentration", self.concentration, zero_ok=True)
        if self.action not in ("replace", "evaporate", "return"):
            raise ValueError("Unknown medium action")
        if self.action == "return" and (not self.fraction or self.concentration):
            raise ValueError("Returning conditioned medium requires a positive fraction and no concentration")
        if self.action == "evaporate" and (self.fraction >= 1 or self.concentration != 0):
            raise ValueError("Evaporation requires fraction below one and no concentration")


@dataclass(frozen=True, kw_only=True)
class BoundaryChange:
    """Set a new concentration on one or all already fixed faces at a diffusion step."""

    time: float
    substrate: str
    concentration: float
    face: Literal["all", "xmin", "xmax", "ymin", "ymax", "zmin", "zmax"] = "all"

    def __post_init__(self) -> None:
        _name(self.substrate)
        _positive("time", self.time, zero_ok=True)
        _positive("concentration", self.concentration, zero_ok=True)
        if self.face not in ("all", "xmin", "xmax", "ymin", "ymax", "zmin", "zmax"):
            raise ValueError("Unknown boundary face")


@dataclass(frozen=True, kw_only=True)
class FiberMatrix:
    """A CSV of fiber orientations at diffusion voxel centers in model coordinates."""

    geometry: str | PathLike[str]


@dataclass(frozen=True, kw_only=True)
class VesselExchange:
    """Exchange with prescribed blood concentration. Permeability uses microns per minute."""

    substrate: str
    blood_concentration: float
    permeability: float

    def __post_init__(self) -> None:
        _name(self.substrate)
        _positive("blood_concentration", self.blood_concentration, zero_ok=True)
        _positive("permeability", self.permeability)


@dataclass(frozen=True, kw_only=True)
class PerfusedVessels:
    """A CSV of perfused segments and their exchange with tissue substrates."""

    geometry: str | PathLike[str]
    exchange: Sequence[VesselExchange]

    def __post_init__(self) -> None:
        object.__setattr__(self, "exchange", tuple(self.exchange))
        if not self.exchange or any(not isinstance(item, VesselExchange) for item in self.exchange):
            raise ValueError("Supply at least one VesselExchange")
        if len({item.substrate for item in self.exchange}) != len(self.exchange):
            raise ValueError("Specify vessel exchange only once per substrate")
