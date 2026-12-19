"""Typed cell responses and tissue inputs shared by authored and imported models."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from math import isfinite
from numbers import Real
from os import PathLike
from typing import Any, Literal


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
class MembraneExchange:
    """Reversible membrane exchange with an intracellular substrate pool.

    Permeabilities use the Mao et al. Eq. S8 membrane mass-transfer coefficients
    in micron/min. The intracellular concentration starts in mM and the cell's
    current volume sets its capacity.
    """

    substrate: str
    kin: float
    kout: float
    initial_concentration: float = 0.0
    lysis_release_fraction: float = 0.0
    ingestion_transfer_fraction: float = 1.0

    def __post_init__(self) -> None:
        _name(self.substrate)
        _positive("kin", self.kin)
        _positive("kout", self.kout)
        _positive("initial_concentration", self.initial_concentration, zero_ok=True)
        _fraction("lysis_release_fraction", self.lysis_release_fraction)
        _fraction("ingestion_transfer_fraction", self.ingestion_transfer_fraction)


@dataclass(frozen=True, kw_only=True)
class Glycolysis:
    """Net lactate released per glucose taken up, optionally modulated by HypoxiaResponse."""

    lactate_per_glucose: float
    glucose: str = "glucose"
    lactate: str = "lactate"
    hypoxic_uptake_factor: float = 1
    hypoxic_lactate_per_glucose: float | None = None

    def __post_init__(self) -> None:
        _name(self.glucose)
        _name(self.lactate)
        if self.glucose == self.lactate:
            raise ValueError("Glucose and lactate must be different substrates")
        _positive("hypoxic_uptake_factor", self.hypoxic_uptake_factor)
        for key in ("lactate_per_glucose", "hypoxic_lactate_per_glucose"):
            value = getattr(self, key)
            if key == "hypoxic_lactate_per_glucose" and value is None:
                continue
            _positive(key, value, zero_ok=True)
            if value > 2:
                raise ValueError(f"{key} cannot exceed two lactates per glucose")

    @classmethod
    def _read(cls, settings: Mapping[str, Any]) -> Glycolysis:
        return cls(**{key: value if key in ("glucose", "lactate") else float(value)
                      for key, value in settings.items()})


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

@dataclass(frozen=True, kw_only=True)
class Metabolism:
    """Nutrient uptake and optional substrate-to-product release in living cells."""

    uptake: Sequence[MichaelisMenten] = ()
    membrane: Sequence[MembraneExchange] = ()
    glycolysis: Glycolysis | None = None
    conversions: Sequence[Conversion] = ()

    def __post_init__(self) -> None:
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
            if item.substrate not in nutrients:
                raise ValueError(f"Membrane exchange requires uptake of {item.substrate!r}")
        products: set[str] = set()
        if self.glycolysis is not None:
            if not isinstance(self.glycolysis, Glycolysis):
                raise TypeError("Metabolism glycolysis requires a Glycolysis value")
            if self.glycolysis.glucose not in nutrients:
                raise ValueError(f"Glycolysis requires uptake of {self.glycolysis.glucose!r}")
            if self.glycolysis.hypoxic_uptake_factor != 1:
                glucose = next(rate for rate in self.uptake if rate.substrate == self.glycolysis.glucose)
                if glucose.hypoxic_uptake_factor != 1:
                    raise ValueError("Specify the hypoxic uptake factor once per substrate")
            products.add(self.glycolysis.lactate)
        for conversion in self.conversions:
            if conversion.substrate not in nutrients:
                raise ValueError(f"Conversion requires uptake of {conversion.substrate!r}")
            if conversion.product in products:
                raise ValueError("Specify metabolic release only once per product")
            products.add(conversion.product)

    def _settings(self) -> dict[str, Any]:
        uptake = []
        for rate in self.uptake:
            row = {"substrate": rate.substrate, "max_rate": rate.max_rate, "half_saturation": rate.half_saturation}
            if rate.hypoxic_uptake_factor != 1:
                row["hypoxic_uptake_factor"] = rate.hypoxic_uptake_factor
            uptake.append(row)
        settings: dict[str, Any] = {"uptake": uptake}
        if self.membrane:
            settings["membrane"] = [asdict(item) for item in self.membrane]
        if self.glycolysis is not None:
            settings["glycolysis"] = {k: v for k, v in asdict(self.glycolysis).items() if v is not None}
        if self.conversions:
            settings["conversions"] = [
                {k: v for k, v in asdict(item).items() if v is not None}
                for item in self.conversions
            ]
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
                    kin=float(row["kin"]),
                    kout=float(row["kout"]),
                    initial_concentration=float(row.get("initial_concentration", 0)),
                    lysis_release_fraction=float(row.get("lysis_release_fraction", 0)),
                    ingestion_transfer_fraction=float(row.get("ingestion_transfer_fraction", 1)),
                )
                for row in settings.get("membrane", [])
            ],
            glycolysis=Glycolysis._read(settings["glycolysis"]) if "glycolysis" in settings else None,
            conversions=[
                Conversion._read(row) for row in settings.get("conversions", [])
            ],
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

    def _settings(self) -> dict[str, Any]:
        return {key: value for key, value in asdict(self).items() if value is not None}

    @classmethod
    def _read(cls, settings: Mapping[str, Any]) -> GrowthControl:
        nutrient, crowding = settings.get("nutrient"), settings.get("crowding")
        return cls(
            nutrient=MinimumSupply(substrate=nutrient["substrate"], source=nutrient.get("source", "concentration"),
                                   half_response=float(nutrient["half_response"]), power=float(nutrient.get("power", 1)))
            if nutrient is not None else None,
            crowding=PressureInhibition(half_response=float(crowding["half_response"]),
                                        power=float(crowding.get("power", 1))) if crowding is not None else None,
        )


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
class MediumChange:
    """Well-mixed medium replacement or evaporative concentration at a diffusion step."""

    time: float
    substrate: str
    action: Literal["replace", "evaporate"] = "replace"
    fraction: float = 0
    concentration: float = 0

    def __post_init__(self) -> None:
        _name(self.substrate)
        _positive("time", self.time, zero_ok=True)
        _fraction("fraction", self.fraction)
        _positive("concentration", self.concentration, zero_ok=True)
        if self.action not in ("replace", "evaporate"):
            raise ValueError("Unknown medium action")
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
