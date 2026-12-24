"""Plate contact, reversible attachment and losses at a physical withdrawal."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from math import isfinite
from numbers import Real
from typing import Literal

from ._settings import _fraction, _positive, _read_bool, _record, native_settings


@dataclass(frozen=True, kw_only=True)
class BasalFibers:
    """Recruitment by occupied area and allocation of basal contractile force."""

    half_area_um2: float
    area_hill: float
    basal_fraction: float
    polar_fraction: float
    aligned_fraction: float

    def __post_init__(self):
        _positive("half_area_um2", self.half_area_um2)
        _positive("area_hill", self.area_hill)
        _fraction("basal_fraction", self.basal_fraction)
        _fraction("polar_fraction", self.polar_fraction)
        _fraction("aligned_fraction", self.aligned_fraction)

    @classmethod
    def read(cls, row):
        return _record(cls, row, numbers=tuple(field.name for field in fields(cls)))


@dataclass(frozen=True, kw_only=True)
class SheetAnchorage:
    """Fractional increases in drag as a function of local area and exposed perimeter."""

    half_area_um2: float
    area_hill: float
    crowded_drag_ratio: float
    edge_drag_ratio: float

    def __post_init__(self):
        _positive("half_area_um2", self.half_area_um2)
        _positive("area_hill", self.area_hill)
        _positive("crowded_drag_ratio", self.crowded_drag_ratio, zero_ok=True)
        _positive("edge_drag_ratio", self.edge_drag_ratio, zero_ok=True)

    @classmethod
    def read(cls, row):
        return _record(cls, row, numbers=tuple(field.name for field in fields(cls)))


@dataclass(frozen=True, kw_only=True)
class FiniteVoronoi:
    """Planar cell sheet with elastic area, perimeter and an exposed rim."""

    radius_um: float
    preferred_height_um: float
    area_modulus_pN_per_um3: float
    perimeter_modulus_pN_per_um: float
    preferred_shape_index: float
    drag_pN_min_per_um: float
    alignment_per_min: float
    edge_propulsion_fraction: float = 0
    normal_drag_pN_min_per_um: float = 0
    basal_fibers: BasalFibers | None = None
    area_tension_pN_per_um: float = 0
    anchorage: SheetAnchorage | None = None

    def __post_init__(self):
        nonnegative = {"area_modulus_pN_per_um3", "perimeter_modulus_pN_per_um", "alignment_per_min",
                       "edge_propulsion_fraction", "normal_drag_pN_min_per_um", "area_tension_pN_per_um"}
        _fraction("edge_propulsion_fraction", self.edge_propulsion_fraction)
        if self.basal_fibers is not None and not isinstance(self.basal_fibers, BasalFibers):
            raise TypeError("basal_fibers requires BasalFibers")
        if self.anchorage is not None and not isinstance(self.anchorage, SheetAnchorage):
            raise TypeError("anchorage requires SheetAnchorage")
        for key, value in asdict(self).items():
            if key not in ("basal_fibers", "anchorage"):
                _positive(key, value, zero_ok=key in nonnegative)

    @classmethod
    def read(cls, row):
        settings = dict(row)
        if "basal_fibers" in settings:
            settings["basal_fibers"] = BasalFibers.read(settings["basal_fibers"])
        if "anchorage" in settings:
            settings["anchorage"] = SheetAnchorage.read(settings["anchorage"])
        numbers = tuple(f.name for f in fields(cls) if f.name not in ("basal_fibers", "anchorage"))
        return _record(cls, settings, numbers=numbers)


@dataclass(frozen=True, kw_only=True)
class LiveExtrusion:
    """Crowding-dependent release (1/min) and directed motion (µm, µm/min)."""

    initiation_per_min: float
    pressure_half: float
    hill: float
    stroke_um: float
    speed_um_per_min: float

    def __post_init__(self):
        for key, value in asdict(self).items():
            _positive(key, value, zero_ok=key == "initiation_per_min")

    @classmethod
    def read(cls, row):
        return _record(cls, row, numbers=("initiation_per_min", "pressure_half", "hill", "stroke_um",
                                          "speed_um_per_min"))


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
    vertical_mobility: float | None = None
    extrusion: LiveExtrusion | None = None

    def __post_init__(self):
        for name in ("initial_gap_um", "settling_um_per_min", "attachment_per_min", "detachment_per_min"):
            _positive(name, getattr(self, name), zero_ok=True)
        if self.vertical_mobility is not None:
            _positive("vertical_mobility", self.vertical_mobility, zero_ok=True)
        if self.extrusion is not None and (
                not isinstance(self.extrusion, LiveExtrusion) or self.vertical_mobility is None):
            raise ValueError("LiveExtrusion requires vertical_mobility")
        if type(self.initially_attached) is not bool or (self.initially_attached and self.initial_gap_um):
            raise ValueError("initially_attached must be boolean and requires zero plate gap when true")
        if self.division not in ("inherit", "release") or self.death not in ("retain", "release"):
            raise ValueError("Invalid division or death policy for plate attachment")

    @classmethod
    def read(cls, settings):
        values = dict(settings)
        if "initially_attached" in values:
            values["initially_attached"] = _read_bool("initially_attached", values["initially_attached"])
        if "extrusion" in values:
            values["extrusion"] = LiveExtrusion.read(values["extrusion"])
        return _record(cls, values, numbers=("initial_gap_um", "settling_um_per_min", "attachment_per_min",
                                             "detachment_per_min", "vertical_mobility"))

    def _settings(self):
        return native_settings(self)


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
        return _record(cls, row, numbers=("time", "remove_suspended", "remove_unbound", "remove_attached"))


@dataclass(frozen=True, kw_only=True)
class CoatingDisk:
    """Circular adhesive coating in world coordinates with partial exterior coverage."""

    center_x_um: float
    center_y_um: float
    radius_um: float
    exterior_fraction: float

    def __post_init__(self):
        for value in (self.center_x_um, self.center_y_um):
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
                raise ValueError("coating_disk center must be finite")
        _positive("coating_disk.radius_um", self.radius_um)
        _fraction("coating_disk.exterior_fraction", self.exterior_fraction)

    @classmethod
    def read(cls, row):
        return _record(cls, row, numbers=tuple(field.name for field in fields(cls)))


@dataclass(frozen=True, kw_only=True)
class PlateSurface:
    """Effective support modulus and density of accessible adhesion sites."""

    stiffness_kPa: float
    ligand_sites_per_um2: float
    coating_disk: CoatingDisk | None = None

    def __post_init__(self):
        for key in ("stiffness_kPa", "ligand_sites_per_um2"):
            _positive(key, getattr(self, key), zero_ok=True)
        if self.coating_disk is not None and not isinstance(self.coating_disk, CoatingDisk):
            raise TypeError("Expected CoatingDisk")

    @classmethod
    def read(cls, row):
        values = dict(row)
        if "coating_disk" in values:
            values["coating_disk"] = CoatingDisk.read(values["coating_disk"])
        return _record(cls, values, numbers=("stiffness_kPa", "ligand_sites_per_um2"))

    def _settings(self):
        return native_settings(self)


@dataclass(frozen=True, kw_only=True)
class BasalTraction:
    """Coarse contractile force on the substrate, with a finite response time."""

    cell_modulus_kPa: float
    contractile_strain: float
    ligand_half_per_um2: float
    relaxation_min: float
    initial_pN: float | Literal["equilibrium"]

    def __post_init__(self):
        for name, value in asdict(self).items():
            if name == "initial_pN" and value == "equilibrium":
                continue
            _positive(name, value, zero_ok=name in ("contractile_strain", "initial_pN"))

    @classmethod
    def read(cls, row):
        settings = dict(row)
        if isinstance(settings.get("initial_pN"), str) and settings["initial_pN"] != "equilibrium":
            settings["initial_pN"] = float(settings["initial_pN"])
        return _record(cls, settings, numbers=("cell_modulus_kPa", "contractile_strain", "ligand_half_per_um2",
                                               "relaxation_min"))


@dataclass(frozen=True, kw_only=True)
class CellSpreading:
    """Projected disk with an independent volume and an optional traction response."""

    initial_area_um2: float
    target_area_um2: float
    relaxation_min: float
    minimum_height_um: float
    maximum_height_um: float
    division: Literal["round", "split"]
    detachment: Literal["round", "relax"]
    traction: BasalTraction | None = None

    def __post_init__(self):
        for key in ("initial_area_um2", "target_area_um2", "relaxation_min", "minimum_height_um", "maximum_height_um"):
            _positive(key, getattr(self, key))
        if (self.minimum_height_um > self.maximum_height_um or self.division not in ("round", "split")
                or self.detachment not in ("round", "relax")):
            raise ValueError("Invalid spreading height or division or detachment policy")
        if self.traction is not None and not isinstance(self.traction, BasalTraction):
            raise ValueError("Expected BasalTraction")

    @classmethod
    def read(cls, row):
        settings = dict(row)
        if "traction" in settings:
            settings["traction"] = BasalTraction.read(settings["traction"])
        return _record(cls, settings, numbers=("initial_area_um2", "target_area_um2", "relaxation_min",
                                               "minimum_height_um", "maximum_height_um"))

    def _settings(self):
        return native_settings(self)


def _uses_traction(node):
    if isinstance(node, dict):
        return node.get("source") == "basal_traction" or any(_uses_traction(v) for v in node.values())
    return isinstance(node, (list, tuple)) and any(_uses_traction(v) for v in node)


def validate_plate(settings):
    if "finite_voronoi" in settings:
        sheet = FiniteVoronoi.read(settings["finite_voronoi"])
        if (sheet.edge_propulsion_fraction > 0 or sheet.basal_fibers) and not settings.get("plate_surface"):
            raise ValueError("finite_voronoi active forces require plate_surface and spreading traction")
        time = settings.get("overall", {})
        if (not _read_bool("use_2D", settings.get("domain", {}).get("use_2D", False))
                or int(settings.get("options", {}).get("gpu_mechanics_bin_width", 10)) not in (10, 15)
                or time.get("time_units") != "min" or time.get("space_units") not in ("micron", "um", "µm")):
            raise ValueError("finite_voronoi requires 2D, minutes, microns and 10 or 15 micron bins")
    washes = tuple(PlateWash.read(row) for row in settings.get("plate_washes", ()))
    surface = PlateSurface.read(settings["plate_surface"]) if "plate_surface" in settings else None
    positions = (settings.get("initial_conditions") or {}).get("cell_positions") or {}
    starting_loads = []
    if isinstance(positions, dict) and _read_bool("enabled", positions.get("enabled", False)):
        starting_loads = [row for row in positions.get("cells", ()) if "plate_traction_pN" in row]
        polarized = [row for row in positions.get("cells", ()) if "motility_angle_rad" in row]
        if polarized:
            from .protein import effective_cell_definitions

            motile = {d["name"] for d in effective_cell_definitions(settings) if _read_bool(
                "enabled", d["phenotype"].get("motility", {}).get("options", {}).get("enabled", False))}
            planar = _read_bool("use_2D", settings.get("domain", {}).get("use_2D", False))
            if not planar or any(row.get("cell_type", positions.get("defaults", {}).get("cell_type")) not in motile
                                 for row in polarized):
                raise ValueError("motility_angle_rad requires a motile 2D cell")
    if starting_loads and not surface:
        raise ValueError("plate_traction_pN requires spreading.traction and plate_surface")
    if not washes and not surface and not any(
        row.get("phenotype", {}).get("plate_attachment") or row.get("phenotype", {}).get("spreading")
        or _uses_traction(row.get("phenotype")) for row in settings.get("cell_definitions", ())
    ):
        return
    from .protein import effective_cell_definitions

    domain = settings.get("domain", {})
    if not _read_bool("use_2D", domain.get("use_2D", False)):
        raise ValueError("Plate clearance requires a planar mixed well")
    has_traction = False
    vertical_modes = set()
    attached_by_type = {}
    for definition in effective_cell_definitions(settings):
        spreading = definition["phenotype"].get("spreading")
        traction = spreading and CellSpreading.read(spreading).traction
        if traction:
            has_traction = True
        elif _uses_traction(definition["phenotype"]):
            raise ValueError("basal_traction requires spreading.traction")
        block = definition["phenotype"].get("plate_attachment")
        if not block:
            raise ValueError("Plate experiments require plate_attachment on all cell types")
        parameters = PlateAttachment.read(block)
        if traction:
            attached_by_type[definition["name"]] = parameters.initially_attached
        vertical_modes.add(parameters.vertical_mobility is not None)
        if len(vertical_modes) > 1:
            raise ValueError("Specify vertical_mobility on all cell types or omit it on all")
        if parameters.initial_gap_um > float(domain["dz"]):
            raise ValueError("Initial plate gap exceeds the medium depth")
    if has_traction != bool(surface):
        raise ValueError("plate_surface and spreading.traction must be supplied together")
    for row in starting_loads:
        cell_type = row.get("cell_type", positions.get("defaults", {}).get("cell_type"))
        if cell_type not in attached_by_type:
            raise ValueError("plate_traction_pN requires spreading.traction on the given cell type")
        attached = float(row.get("plate_attached", attached_by_type[cell_type]))
        if float(row["plate_traction_pN"]) > 0 and attached != 1:
            raise ValueError("Nonzero plate_traction_pN requires an attached cell")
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
        if "well_fluid" in settings:
            if not any(round(float(event["time"]) / dt) == step and float(event["withdraw_ml"]) > 0
                       for event in settings["well_fluid"]["events"]):
                raise ValueError("Plate wash requires a physical well_fluid withdrawal")
            continue
        rows = [r for r in settings.get("medium_schedule", ()) if round(float(r["time"]) / dt) == step]
        withdrawals = {(r.get("action", "replace"), float(r["fraction"])) for r in rows}
        if (len(rows) != len(names) or {r["substrate"] for r in rows} != names or len(withdrawals) != 1
                or any(a not in {"replace", "return"} or not 0 < f <= 1 for a, f in withdrawals)):
            raise ValueError("Plate wash requires a single positive withdrawal across all substrates")
