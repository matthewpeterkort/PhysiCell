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

    def __post_init__(self) -> None:
        _name(self.substrate)
        _positive("max_rate", self.max_rate)
        _positive("half_saturation", self.half_saturation)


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
class Metabolism:
    """Nutrient uptake and optional glucose-dependent lactate release in living cells."""

    uptake: Sequence[MichaelisMenten] = ()
    glycolysis: Glycolysis | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "uptake", tuple(self.uptake))
        if any(not isinstance(rate, MichaelisMenten) for rate in self.uptake):
            raise TypeError("Metabolism uptake must contain MichaelisMenten values")
        nutrients = {rate.substrate for rate in self.uptake}
        if len(nutrients) != len(self.uptake):
            raise ValueError("Specify metabolic uptake only once per substrate")
        if self.glycolysis is not None:
            if not isinstance(self.glycolysis, Glycolysis):
                raise TypeError("Metabolism glycolysis requires a Glycolysis value")
            if self.glycolysis.glucose not in nutrients:
                raise ValueError(f"Glycolysis requires uptake of {self.glycolysis.glucose!r}")

    def _settings(self) -> dict[str, Any]:
        settings: dict[str, Any] = {"uptake": [asdict(rate) for rate in self.uptake]}
        if self.glycolysis is not None:
            settings["glycolysis"] = {k: v for k, v in asdict(self.glycolysis).items() if v is not None}
        return settings

    @classmethod
    def _read(cls, settings: Mapping[str, Any]) -> Metabolism:
        return cls(
            uptake=[
                MichaelisMenten(substrate=row["substrate"], max_rate=float(row["max_rate"]),
                                half_saturation=float(row["half_saturation"]))
                for row in settings["uptake"]
            ],
            glycolysis=Glycolysis._read(settings["glycolysis"]) if "glycolysis" in settings else None,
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
