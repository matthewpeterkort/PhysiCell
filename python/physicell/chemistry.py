"""Configure intracellular reactions and replication in minutes and femtomoles."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from .biology import _read_bool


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
    An external reaction can add to or remove from a declared inventory.
    """

    name: str
    reactants: Mapping[str, float] = field(default_factory=dict)
    products: Mapping[str, float] = field(default_factory=dict)
    law: Literal["constant", "first_order", "saturation"] = "constant"
    rate: float
    driver: str | None = None
    half_mM: float | None = None
    inhibitor: str | None = None
    inhibition_half_mM: float | None = None
    external: bool = False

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
        return cls(**values)


@dataclass(frozen=True, kw_only=True)
class Replication:
    """Gate a cycle exit on completed replication and a stress checkpoint."""

    phase: int
    exit_phase: int
    nucleotide: str
    target_fmol: float
    rate_fmol_per_min: float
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

    @classmethod
    def _read(cls, row: Mapping[str, Any]) -> Replication:
        values = dict(row)
        for key, value in row.items():
            if key in {"phase", "exit_phase"}:
                values[key] = int(value)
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
    record_fluxes: bool = False

    def _settings(self) -> dict[str, Any]:
        def specified(value):
            return {key: item for key, item in asdict(value).items() if item is not None}

        settings = {
            "species": [specified(row) for row in self.species],
            "reactions": [specified(row) for row in self.reactions],
            "substeps": self.substeps,
            "record_fluxes": self.record_fluxes,
        }
        if self.replication is not None:
            settings["replication"] = specified(self.replication)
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
        return cls(**values)
