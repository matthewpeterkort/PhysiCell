"""Plate contact, reversible attachment and losses at a physical withdrawal."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .biology import _fraction, _positive, _read_bool


@dataclass(frozen=True, kw_only=True)
class PlateAttachment:
    """A clearance in µm, settling speed in µm/min and two rates in 1/min."""

    initial_gap_um: float
    initially_attached: bool
    settling_um_per_min: float
    attachment_per_min: float
    detachment_per_min: float
    division: Literal["inherit", "release"]
    death: Literal["retain", "release"]

    def __post_init__(self):
        for name in ("initial_gap_um", "settling_um_per_min", "attachment_per_min", "detachment_per_min"):
            _positive(name, getattr(self, name), zero_ok=True)
        if type(self.initially_attached) is not bool or (self.initially_attached and self.initial_gap_um):
            raise ValueError("initially_attached must be boolean and requires zero plate gap when true")
        if self.division not in ("inherit", "release") or self.death not in ("retain", "release"):
            raise ValueError("Invalid division or death policy for plate attachment")

    @classmethod
    def read(cls, settings):
        values = dict(settings)
        for key in ("initial_gap_um", "settling_um_per_min", "attachment_per_min", "detachment_per_min"):
            if key in values and isinstance(values[key], str):
                values[key] = float(values[key])
        if "initially_attached" in values:
            values["initially_attached"] = _read_bool("initially_attached", values["initially_attached"])
        return cls(**values)


@dataclass(frozen=True, kw_only=True)
class PlateWash:
    """Probabilities of removing whole cells in one withdrawal. Time is in minutes."""

    time: float
    remove_suspended: float
    remove_unbound: float
    remove_attached: float

    def __post_init__(self):
        _positive("time", self.time, zero_ok=True)
        for key in ("remove_suspended", "remove_unbound", "remove_attached"):
            _fraction(key, getattr(self, key))

    @classmethod
    def read(cls, row):
        return cls(**{k: float(v) if isinstance(v, str) else v for k, v in row.items()})


def validate_plate(settings):
    washes = tuple(PlateWash.read(row) for row in settings.get("plate_washes", ()))
    if not washes and not any(row.get("phenotype", {}).get("plate_attachment")
                              for row in settings.get("cell_definitions", ())):
        return
    from .protein import effective_cell_definitions

    domain = settings.get("domain", {})
    if not _read_bool("use_2D", domain.get("use_2D", False)):
        raise ValueError("Plate clearance requires a planar mixed well")
    for definition in effective_cell_definitions(settings):
        block = definition["phenotype"].get("plate_attachment")
        if not block:
            raise ValueError("Plate experiments require plate_attachment on all cell types")
        parameters = PlateAttachment.read(block)
        if parameters.initial_gap_um > float(domain["dz"]):
            raise ValueError("Initial plate gap exceeds the medium depth")
    if not washes:
        return
    if not _read_bool("track_lineage", settings.get("track_lineage", False)):
        raise ValueError("Plate washes require track_lineage")
    names = {r["name"] for r in settings["microenvironment_setup"]["substrates"]}
    dt = float(settings["overall"]["dt_diffusion"])
    previous = -1
    for wash in washes:
        step = round(wash.time / dt)
        if (step <= previous or abs(wash.time / dt - step) > 1e-7
                or wash.time > float(settings["overall"]["max_time"])):
            raise ValueError("Plate washes require distinct, ordered diffusion boundaries")
        previous = step
        rows = [r for r in settings.get("medium_schedule", ()) if round(float(r["time"]) / dt) == step]
        withdrawals = {(r.get("action", "replace"), float(r["fraction"])) for r in rows}
        if (len(rows) != len(names) or {r["substrate"] for r in rows} != names or len(withdrawals) != 1
                or any(a not in {"replace", "return"} or not 0 < f <= 1 for a, f in withdrawals)):
            raise ValueError("Plate wash requires a single positive withdrawal across all substrates")
