"""Physical sampling, evaporation and delivery at well boundaries."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass

from .biology import _positive, _read_bool

FIELD_UNITS_PER_MM = {"mM": 1, "uM": 1e3, "μM": 1e3, "µM": 1e3, "nM": 1e6}


def _number(value):
    return float(value) if isinstance(value, str) else value


@dataclass(frozen=True, kw_only=True)
class LiquidEvent:
    """Take a sample, evaporate solvent, then add the declared mixture. Time in minutes."""

    time: float
    withdraw_ml: float
    evaporate_ml: float
    add_ml: float
    fresh_mM: Mapping[str, float]
    return_sample: bool = False

    def __post_init__(self):
        for key in ("time", "withdraw_ml", "evaporate_ml", "add_ml"):
            _positive(key, getattr(self, key), zero_ok=True)
        if type(self.return_sample) is not bool or self.return_sample and (
                not self.withdraw_ml or self.evaporate_ml or self.add_ml):
            raise ValueError("Return a positive sample to its source without other operations")
        if not (self.withdraw_ml or self.evaporate_ml or self.add_ml):
            raise ValueError("Specify at least one physical volume change")
        if not isinstance(self.fresh_mM, Mapping) or bool(self.fresh_mM) != bool(self.add_ml):
            raise ValueError("Supply fresh_mM exactly when adding liquid")
        for key, value in self.fresh_mM.items():
            if not isinstance(key, str) or not key:
                raise ValueError("Expected a named substrate in fresh_mM")
            _positive(key, value, zero_ok=True)

    def remaining(self, before_ml: float) -> float:
        retained = before_ml - self.withdraw_ml
        after = before_ml if self.return_sample else retained - self.evaporate_ml + self.add_ml
        if (retained < 0 or self.evaporate_ml > retained or 0 < retained == self.evaporate_ml
                or after <= 0 or not math.isfinite(after)):
            raise ValueError("Invalid well_fluid withdrawal, evaporation, addition or dry interval")
        return after

    @classmethod
    def read(cls, row):
        settings = dict(row)
        if "return_sample" in settings:
            settings["return_sample"] = _read_bool("return_sample", settings["return_sample"])
        for k in ("time", "withdraw_ml", "evaporate_ml", "add_ml"):
            settings[k] = _number(settings[k])
        settings["fresh_mM"] = {k: _number(v) for k, v in settings["fresh_mM"].items()}
        return cls(**settings)


@dataclass(frozen=True, kw_only=True)
class SurfaceGas:
    """Exchange with an imposed equilibrium at the free liquid surface."""

    substrate: str
    equilibrium_mM: float
    velocity_um_per_min: float

    def __post_init__(self):
        if not isinstance(self.substrate, str) or not self.substrate.strip():
            raise ValueError("Expected a surface gas substrate")
        _positive("equilibrium_mM", self.equilibrium_mM, zero_ok=True)
        _positive("velocity_um_per_min", self.velocity_um_per_min, zero_ok=True)

    @classmethod
    def read(cls, row):
        return cls(**{k: v if k == "substrate" else _number(v) for k, v in row.items()})


@dataclass(frozen=True, kw_only=True)
class WellFluid:
    """Finite fill over the area of the well. All nonvolatile fields share these volumes."""

    initial_ml: float
    events: tuple[LiquidEvent, ...]
    layers: int = 1
    surface_gases: tuple[SurfaceGas, ...] = ()

    def __post_init__(self):
        _positive("initial_ml", self.initial_ml)
        if type(self.layers) is not int or self.layers < 1:
            raise ValueError("well_fluid layers must be a positive integer")
        if (not all(isinstance(gas, SurfaceGas) for gas in self.surface_gases)
                or len(set(g.substrate for g in self.surface_gases)) != len(self.surface_gases)):
            raise ValueError("Specify one SurfaceGas per gas field")
        previous = -1
        amount = self.initial_ml
        for event in self.events:
            if not isinstance(event, LiquidEvent) or event.time <= previous:
                raise ValueError("Well fluid events must have distinct, increasing times")
            amount = event.remaining(amount)
            previous = event.time

    def _settings(self):
        return {"initial_ml": self.initial_ml, "events": [asdict(event) for event in self.events],
                "layers": self.layers, "surface_gases": [asdict(gas) for gas in self.surface_gases]}

    @classmethod
    def read(cls, row):
        layers = row.get("layers", 1)
        return cls(**{**row, "initial_ml": _number(row["initial_ml"]),
                      "layers": int(layers) if isinstance(layers, str) else layers,
                      "surface_gases": tuple(SurfaceGas.read(g) for g in row.get("surface_gases", ())),
                      "events": tuple(LiquidEvent.read(x) for x in row["events"])})

    @classmethod
    def compose(cls, initial_ml, events, exchanges, doses_nM, *, layers=1, surface_gases=()):
        """Resolve fractional study exchanges against the fill immediately before each event."""
        ordered = [(e.time, e) for e in events] + [(e.time_min, e) for e in exchanges]
        amount = initial_ml
        result = []
        for time, item in sorted(ordered, key=lambda pair: pair[0]):
            if isinstance(item, LiquidEvent):
                change = item
            else:
                withdrawn = amount * item.fraction
                returned = item.action == "return"
                fresh = {key: (doses_nM[key] if value == "dose" else value) / 1e6
                         for key, value in item.fresh_nM.items()}
                change = LiquidEvent(time=time, withdraw_ml=withdrawn, evaporate_ml=0,
                                     add_ml=0 if returned else withdrawn, fresh_mM=fresh, return_sample=returned)
            amount = change.remaining(amount)
            result.append(change)
        return cls(initial_ml=initial_ml, events=tuple(result), layers=layers, surface_gases=surface_gases)


def validate_fluid(settings):
    if "well_fluid" not in settings:
        return
    program = WellFluid.read(settings["well_fluid"])
    d = settings["domain"]
    overall = settings["overall"]
    if (settings.get("medium_schedule") or settings.get("vascular_supply") or settings.get("boundary_schedule")
            or not _read_bool("use_2D", d.get("use_2D", False)) or overall.get("time_units", "min") != "min"
            or overall.get("space_units", "micron") not in ("micron", "um", "µm")):
        raise ValueError("well_fluid requires a closed planar well in minutes and microns")
    area = math.prod(float(d[a + "_max"]) - float(d[a + "_min"]) for a in "xy")
    if not math.isclose(program.initial_ml, area * float(d["dz"]) / 1e12, rel_tol=1e-8):
        raise ValueError("well_fluid initial_ml disagrees with grid capacity")
    fields = settings["microenvironment_setup"]["substrates"]
    names = {r["name"] for r in fields}
    if any(gas.substrate not in names for gas in program.surface_gases):
        raise ValueError("Unknown well_fluid gas field")
    if any(f["units"] not in FIELD_UNITS_PER_MM for f in fields):
        raise ValueError("well_fluid requires mM, uM or nM substrates")
    dt = float(overall["dt_diffusion"])
    for event in program.events:
        if abs(event.time / dt - round(event.time / dt)) > 1e-7 or event.time > float(overall["max_time"]):
            raise ValueError("Well fluid operations must be on diffusion boundaries inside the run")
        if event.add_ml and event.fresh_mM.keys() != names:
            raise ValueError("well_fluid fresh_mM must specify every field by name")


def liquid_receipts(path, model, frame):
    """Verify native transfer amounts against an independent calculation in fmol."""
    import csv

    program = WellFluid.read(model.settings["well_fluid"])
    dt = float(model.settings["overall"]["dt_diffusion"])
    voxels = math.prod(map(len, frame.mesh.coordinates))
    checked = {}
    volume = program.initial_ml
    fields = frame.substrates

    def matches(x, y):
        return math.isclose(float(x), y, rel_tol=5e-7, abs_tol=1e-20)

    with path.open(newline="", encoding="utf-8") as stream:
        rows = csv.DictReader(stream)
        for event in program.events:
            result = event.remaining(volume)
            step = round(event.time / dt)
            added = event.withdraw_ml if event.return_sample else event.add_ml
            action = "return" if event.return_sample else "transfer"
            for index, field in enumerate(fields):
                number = len(checked) + 1
                row = next(rows, None)
                if not row:
                    raise ValueError(f"Missing liquid receipt at event {number}")
                expected = dict(time=event.time, before_ml=volume, withdrawn_ml=event.withdraw_ml,
                                evaporated_ml=event.evaporate_ml, added_ml=added, after_ml=result,
                                fraction=event.withdraw_ml / volume)
                if (int(row["sequence"]) != number or int(row["substrate_index"]) != index
                        or int(row["voxels"]) != voxels or row["action"] != action
                        or any(not matches(row[k], value) for k, value in expected.items())):
                    raise ValueError(f"Invalid liquid receipt at event {number}")
                unit = FIELD_UNITS_PER_MM[field.units]
                before = float(row["before_sum"]) * volume * 1e9 / (unit * voxels)
                after = float(row["after_sum"]) * result * 1e9 / (unit * voxels)
                fresh = event.fresh_mM.get(field.name, 0)
                if (event.return_sample and row["fresh_concentration"] or
                        not event.return_sample and not matches(row["fresh_concentration"], fresh * unit)):
                    raise ValueError(f"Wrong incoming concentration at liquid event {number}")
                outgoing = before * event.withdraw_ml / volume
                incoming = outgoing if event.return_sample else added * fresh * 1e9
                if (not all(math.isfinite(x) and x >= 0 for x in (before, after))
                        or not matches(after, before * ((volume - event.withdraw_ml) / volume) + incoming)):
                    raise ValueError(f"Liquid balance failed for {field.name} at event {number}")
                checked[step, field.name] = number, before, after
            volume = result
        if next(rows, None):
            raise ValueError("Unexpected liquid receipt")
    return checked
