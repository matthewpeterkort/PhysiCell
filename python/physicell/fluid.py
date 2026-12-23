"""Physical sampling, evaporation and delivery at well boundaries."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace

from .biology import _positive, _read_bool
from .extracellular import ExtracellularChemistry
from .well_geometry import WellGeometry, grid_shape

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
    duration_min: float = 0
    withdrawal_mask: tuple[float, ...] | None = None
    addition_mask: tuple[float, ...] | None = None
    evaporation_mask: tuple[float, ...] | None = None

    def __post_init__(self):
        for key in ("time", "withdraw_ml", "evaporate_ml", "add_ml", "duration_min"):
            _positive(key, getattr(self, key), zero_ok=True)
        for weights, quantity in ((self.withdrawal_mask, self.withdraw_ml), (self.addition_mask, self.add_ml),
                                  (self.evaporation_mask, self.evaporate_ml)):
            if weights is not None:
                if not isinstance(weights, (tuple, list)) or not quantity or not any(weights):
                    raise ValueError("Each liquid mask needs positive weights and a positive volume")
                for weight in weights:
                    _positive("mask weight", weight, zero_ok=True)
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

    def slices(self, dt):
        if not self.duration_min:
            yield self
            return
        count = round(self.duration_min / dt)
        if count < 1 or abs(self.duration_min / dt - count) > 1e-7:
            raise ValueError("Liquid event duration must cover whole diffusion steps")
        for i in range(count):
            yield replace(self, time=self.time + i * dt, duration_min=0, withdraw_ml=self.withdraw_ml / count,
                          evaporate_ml=self.evaporate_ml / count, add_ml=self.add_ml / count)

    def check_capacity(self, fractions, volume):
        if self.withdrawal_mask is self.addition_mask is self.evaporation_mask is None:
            return

        def shares(mask):
            if mask is None:
                return fractions
            if len(mask) != len(fractions):
                raise ValueError("Liquid mask needs one entry per voxel")
            weighted = [w * v for w, v in zip(mask, fractions)]
            total = math.fsum(weighted)
            if total <= 0 or not math.isfinite(total):
                raise ValueError("Liquid mask must cover wet voxels")
            return [x / total for x in weighted]

        for part, w, a, e in zip(fractions, shares(self.withdrawal_mask), shares(self.addition_mask),
                                 shares(self.evaporation_mask)):
            opening = volume * part
            liquid = opening - self.withdraw_ml * w
            left = liquid - self.evaporate_ml * e
            if left < -32 * math.ulp(1.) * opening or (liquid > 0 and left <= 0 and not a * self.add_ml):
                raise ValueError("Liquid operation exceeds local capacity or creates a dry voxel")

    def remaining(self, before_ml: float) -> float:
        if self.duration_min:
            after = before_ml if self.return_sample else before_ml - self.withdraw_ml - self.evaporate_ml + self.add_ml
            if not math.isfinite(after) or after <= 0:
                raise ValueError("Invalid final volume for timed liquid event")
            return after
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
        for k in ("withdrawal_mask", "addition_mask", "evaporation_mask"):
            if k in settings:
                settings[k] = tuple(_number(v) for v in settings[k])
        if "duration_min" in settings:
            settings["duration_min"] = _number(settings["duration_min"])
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
class LiquidFlow:
    """Directed volume flux on x-fastest, zero-based voxel indices."""

    from_voxel: int
    to_voxel: int
    flux_um3_per_min: float

    def __post_init__(self):
        for index in (self.from_voxel, self.to_voxel):
            if type(index) is not int or index < 0:
                raise ValueError("Expected nonnegative voxel index for well circulation")
        if self.from_voxel == self.to_voxel:
            raise ValueError("Well circulation requires distinct voxels")
        _positive("flux_um3_per_min", self.flux_um3_per_min)

    @classmethod
    def read(cls, row):
        settings = dict(row)
        for k in ("from_voxel", "to_voxel"):
            if isinstance(settings[k], str):
                settings[k] = int(settings[k])
        settings["flux_um3_per_min"] = _number(settings["flux_um3_per_min"])
        return cls(**settings)


@dataclass(frozen=True, kw_only=True)
class WellFluid:
    """Finite fill over the area of the well. All nonvolatile fields share these volumes."""

    initial_ml: float
    events: tuple[LiquidEvent, ...]
    layers: int = 1
    surface_gases: tuple[SurfaceGas, ...] = ()
    circulation: tuple[LiquidFlow, ...] = ()
    geometry: WellGeometry | None = None
    chemistry: ExtracellularChemistry | None = None

    def __post_init__(self):
        _positive("initial_ml", self.initial_ml)
        if self.chemistry is not None and not isinstance(self.chemistry, ExtracellularChemistry):
            raise ValueError("Expected ExtracellularChemistry")
        if self.geometry is not None and not isinstance(self.geometry, WellGeometry):
            raise ValueError("Expected WellGeometry")
        if type(self.layers) is not int or self.layers < 1:
            raise ValueError("well_fluid layers must be a positive integer")
        if (not all(isinstance(gas, SurfaceGas) for gas in self.surface_gases)
                or len(set(g.substrate for g in self.surface_gases)) != len(self.surface_gases)):
            raise ValueError("Specify one SurfaceGas per gas field")
        totals = {}
        for link in self.circulation:
            if not isinstance(link, LiquidFlow):
                raise ValueError("Expected LiquidFlow for circulation")
            totals.setdefault(link.from_voxel, [0., 0.])[0] += link.flux_um3_per_min
            totals.setdefault(link.to_voxel, [0., 0.])[1] += link.flux_um3_per_min
        if any(not math.isfinite(a) or not math.isclose(a, b, rel_tol=1e-12) for a, b in totals.values()):
            raise ValueError("Well circulation must balance at each voxel")
        previous = -1
        amount = self.initial_ml
        for event in self.events:
            if not isinstance(event, LiquidEvent) or event.time <= previous:
                raise ValueError("Well fluid events must have distinct, increasing times")
            amount = event.remaining(amount)
            previous = event.time

    def operations(self, dt):
        previous = -1
        for event in self.events:
            for part in event.slices(dt):
                step = round(part.time / dt)
                if step <= previous:
                    raise ValueError("Overlapping liquid events")
                previous = step
                yield part

    def _settings(self):
        events = [{k: v for k, v in asdict(event).items() if v is not None and (k != "duration_min" or v)}
                  for event in self.events]
        return {"initial_ml": self.initial_ml, "events": events,
                **({"geometry": self.geometry._settings()} if self.geometry else {}),
                **({"chemistry": self.chemistry._settings()} if self.chemistry else {}),
                **({"circulation": [asdict(link) for link in self.circulation]} if self.circulation else {}),
                "layers": self.layers, "surface_gases": [asdict(gas) for gas in self.surface_gases]}

    @classmethod
    def read(cls, row):
        layers = row.get("layers", 1)
        return cls(**{**row, "initial_ml": _number(row["initial_ml"]),
                      "geometry": WellGeometry.read(row["geometry"]) if "geometry" in row else None,
                      "chemistry": ExtracellularChemistry.read(row["chemistry"]) if "chemistry" in row else None,
                      "layers": int(layers) if isinstance(layers, str) else layers,
                      "surface_gases": tuple(SurfaceGas.read(g) for g in row.get("surface_gases", ())),
                      "circulation": tuple(LiquidFlow.read(g) for g in row.get("circulation", ())),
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
    capacity = area * float(d["dz"])
    fractions = None
    if program.geometry:
        area, volumes = program.geometry.capacity(d)
        capacity = math.fsum(volumes)
        if capacity <= 0 or not math.isfinite(capacity):
            raise ValueError("Invalid measured capacity")
        fractions = [v / capacity / program.layers for v in volumes] * program.layers
    if not math.isclose(program.initial_ml, capacity / 1e12, rel_tol=1e-8):
        raise ValueError("well_fluid initial_ml disagrees with grid capacity")
    fields = settings["microenvironment_setup"]["substrates"]
    names = {r["name"] for r in fields}
    if any(gas.substrate not in names for gas in program.surface_gases):
        raise ValueError("Unknown well_fluid gas field")
    if any(f["units"] not in FIELD_UNITS_PER_MM for f in fields):
        raise ValueError("well_fluid requires mM, uM or nM substrates")
    dt = float(overall["dt_diffusion"])
    if not (dt > 0 and math.isfinite(dt)):
        raise ValueError("Invalid well diffusion interval")
    count = program.layers * math.prod(grid_shape(d, whole=bool(program.geometry)))
    if program.chemistry:
        program.chemistry.validate_grid(fields, count // program.layers, fractions)
    if any(max(link.from_voxel, link.to_voxel) >= count for link in program.circulation):
        raise ValueError("Well circulation contains an unknown voxel")
    if fractions and any(not fractions[i] for link in program.circulation for i in (link.from_voxel, link.to_voxel)):
        raise ValueError("Circulation must connect wet voxels")
    volume = program.initial_ml
    for event in program.operations(dt):
        if any(m is not None for m in (event.withdrawal_mask, event.addition_mask, event.evaporation_mask)):
            event.check_capacity(fractions or [1 / count] * count, volume)
        volume = event.remaining(volume)
        if abs(event.time / dt - round(event.time / dt)) > 1e-7 or event.time > float(overall["max_time"]):
            raise ValueError("Well fluid operations must be on diffusion boundaries inside the run")
        if event.add_ml and event.fresh_mM.keys() != names:
            raise ValueError("well_fluid fresh_mM must specify every field by name")


class LiquidReceipts(dict):
    """Per step and substrate, with actual outgoing material for localized sampling."""

    def __init__(self):
        super().__init__()
        self.withdrawn_fmol = {}


def liquid_receipts(path, model, frame):
    """Verify native transfer amounts against an independent calculation in fmol."""
    import csv

    program = WellFluid.read(model.settings["well_fluid"])
    dt = float(model.settings["overall"]["dt_diffusion"])
    voxels = math.prod(map(len, frame.mesh.coordinates))
    checked = LiquidReceipts()
    volume = program.initial_ml
    fields = frame.substrates

    def matches(x, y):
        return math.isclose(float(x), y, rel_tol=5e-7, abs_tol=1e-20)

    with path.open(newline="", encoding="utf-8") as stream:
        rows = csv.DictReader(stream)
        for event in program.operations(dt):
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
                if event.withdrawal_mask is not None:
                    if "withdrawn_fmol" not in row:
                        raise ValueError("Missing local withdrawal measurement")
                    outgoing = float(row["withdrawn_fmol"])
                    if not math.isfinite(outgoing) or not 0 <= outgoing <= before * (1 + 5e-7):
                        raise ValueError("Invalid local withdrawal amount")
                elif "withdrawn_fmol" in row and not matches(row["withdrawn_fmol"], outgoing):
                    raise ValueError("Uniform withdrawal differs from measured volume fraction")
                checked.withdrawn_fmol[step, field.name] = outgoing
                incoming = outgoing if event.return_sample else added * fresh * 1e9
                if (not all(math.isfinite(x) and x >= 0 for x in (before, after))
                        or not math.isclose(after, before - outgoing + incoming, rel_tol=5e-7, abs_tol=1e-14 * before)):
                    raise ValueError(f"Liquid balance failed for {field.name} at event {number}")
                checked[step, field.name] = number, before, after
            volume = result
        if next(rows, None):
            raise ValueError("Unexpected liquid receipt")
    return checked
