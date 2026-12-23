"""Conservative reactions between mobile fields and immobile plate sites."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass

from ._settings import _number, _positive, _record


def _name(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a named extracellular component")
    return value


def _counts(mapping):
    if not isinstance(mapping, Mapping):
        raise ValueError("Expected named extracellular components")
    for key, value in mapping.items():
        _positive(_name(key), value)


def _rates(entry):
    _name(entry.name)
    _name(entry.solute)
    for key in ("association_per_mM_min", "dissociation_per_min"):
        _positive(key, getattr(entry, key), zero_ok=True)


@dataclass(frozen=True, kw_only=True)
class MobileBinding:
    """One solute plus one free partner exchanges with one mobile complex."""

    name: str
    solute: str
    partner: str
    complex: str
    association_per_mM_min: float
    dissociation_per_min: float

    def __post_init__(self):
        _rates(self)
        if len({self.solute, _name(self.partner), _name(self.complex)}) != 3:
            raise ValueError("Mobile binding requires three distinct species")


@dataclass(frozen=True, kw_only=True)
class SurfaceBinding:
    """A finite coating distributed over wet basal voxels. Bound loss frees sites."""

    name: str
    solute: str
    initial_occupancy: float
    association_per_mM_min: float
    dissociation_per_min: float
    loss_per_min: float
    capacity_fmol: float | None = None
    capacity_fmol_per_um2: float | None = None
    site_weights: tuple[float, ...] | None = None

    def __post_init__(self):
        _rates(self)
        _positive("loss_per_min", self.loss_per_min, zero_ok=True)
        _positive("initial_occupancy", self.initial_occupancy, zero_ok=True)
        if self.initial_occupancy > 1:
            raise ValueError("Initial occupancy cannot exceed one")
        if (self.capacity_fmol is None) == (self.capacity_fmol_per_um2 is None):
            raise ValueError("Supply exactly one surface capacity")
        _positive("capacity", self.capacity_fmol if self.capacity_fmol is not None else self.capacity_fmol_per_um2,
                  zero_ok=True)
        if self.site_weights is not None:
            if not isinstance(self.site_weights, (tuple, list)) or not any(self.site_weights):
                raise ValueError("Expected positive site weight on the plate")
            for w in self.site_weights:
                _positive("site_weight", w, zero_ok=True)

    @classmethod
    def read(cls, row):
        settings = dict(row)
        if "site_weights" in settings:
            settings["site_weights"] = tuple(_number(x) for x in settings["site_weights"])
        return _record(cls, settings, numbers=("initial_occupancy", "association_per_mM_min", "dissociation_per_min",
                                               "loss_per_min", "capacity_fmol", "capacity_fmol_per_um2"))


@dataclass(frozen=True, kw_only=True)
class ExtracellularConversion:
    """First-order consumption with declared product yields or an explicit empty sink."""

    name: str
    reactant: str
    products: Mapping[str, float]
    rate_per_min: float

    def __post_init__(self):
        _name(self.name)
        _name(self.reactant)
        _counts(self.products)
        if self.reactant in self.products:
            raise ValueError("Reactant cannot also be a conversion product")
        _positive("rate_per_min", self.rate_per_min, zero_ok=True)

    @classmethod
    def read(cls, row):
        values = dict(row)
        values["products"] = {k: _number(v) for k, v in row["products"].items()}
        return _record(cls, values, numbers=("rate_per_min",))


@dataclass(frozen=True, kw_only=True)
class ExtracellularChemistry:
    """Inventories count conserved moieties per molecule of each participating field."""

    substeps: int
    inventories: Mapping[str, Mapping[str, float]]
    binding: tuple[MobileBinding, ...] = ()
    adsorption: tuple[SurfaceBinding, ...] = ()
    conversions: tuple[ExtracellularConversion, ...] = ()

    def __post_init__(self):
        if type(self.substeps) is not int or not 0 < self.substeps <= 2**31 - 1:
            raise ValueError("Expected positive integer extracellular substeps")
        for key, mapping in self.inventories.items():
            _name(key)
            _counts(mapping)
            if not mapping:
                raise ValueError("Empty extracellular inventory")
        if not (all(isinstance(p, MobileBinding) for p in self.binding)
                and all(isinstance(p, SurfaceBinding) for p in self.adsorption)
                and all(isinstance(p, ExtracellularConversion) for p in self.conversions)):
            raise ValueError("Expected typed extracellular reactions")
        labels = [r.name for r in (*self.binding, *self.adsorption, *self.conversions)]
        if not labels or len(set(labels)) != len(labels):
            raise ValueError("Supply distinct extracellular channel names")

        def composition(terms):
            total = Counter()
            for name, coefficient in terms.items():
                if name not in self.inventories:
                    raise ValueError(f"Missing extracellular inventory for {name}")
                for tag, count in self.inventories[name].items():
                    total[tag] += count * coefficient
            return total

        def conserve(left, right):
            a, b = composition(left), composition(right)
            if a.keys() != b.keys() or any(not math.isclose(a[k], b[k], rel_tol=1e-12) for k in a):
                raise ValueError("Extracellular reaction does not conserve inventory")

        for p in self.binding:
            conserve({p.solute: 1, p.partner: 1}, {p.complex: 1})
        for p in self.conversions:
            if p.products:
                conserve({p.reactant: 1}, p.products)
            else:
                composition({p.reactant: 1})
        for p in self.adsorption:
            composition({p.solute: 1})

    def validate_grid(self, fields, plane, weights):
        by_name = {f["name"]: f for f in fields}
        for name in self.inventories:
            if name not in by_name:
                raise ValueError(f"Unknown extracellular field {name}")
            if float(by_name[name].get("physical_parameter_set", {}).get("decay_rate", 0)):
                raise ValueError(f"Use a recorded conversion sink for {name} instead of ordinary decay")
        for p in self.adsorption:
            if p.site_weights is not None and (len(p.site_weights) != plane or
                    weights and any(value and not weights[i] for i, value in enumerate(p.site_weights))):
                raise ValueError("Supply one site weight per column with no sites on dry areas")

    def _settings(self):
        out = asdict(self)
        out["adsorption"] = [{k: v for k, v in row.items() if v is not None} for row in out["adsorption"]]
        return out

    @classmethod
    def read(cls, row):
        data = dict(row)
        data["inventories"] = {k: {tag: _number(n) for tag, n in v.items()} for k, v in data["inventories"].items()}
        data["binding"] = tuple(_record(MobileBinding, p, numbers=("association_per_mM_min", "dissociation_per_min"))
                                 for p in data.get("binding", ()))
        data["adsorption"] = tuple(SurfaceBinding.read(p) for p in data.get("adsorption", ()))
        data["conversions"] = tuple(ExtracellularConversion.read(p) for p in data.get("conversions", ()))
        return _record(cls, data, integers=("substeps",))


@dataclass(frozen=True)
class ExtracellularInventory:
    """Weights for one moiety in soluble fields, plate sites and irreversible sinks."""

    mobile: Mapping[str, float]
    surface: Mapping[str, float]
    sinks: Mapping[str, float]

    @classmethod
    def resolve(cls, program, substrate, moiety):
        if program is None or substrate not in program.inventories:
            return cls({substrate: 1.}, {}, {})
        mobile = {field: components[moiety] for field, components in program.inventories.items() if moiety in components}
        if mobile.get(substrate) != 1:
            raise ValueError(f"Expected one unit of {moiety} in reference substrate {substrate}")
        surface = {r.name: mobile[r.solute] for r in program.adsorption if r.solute in mobile}
        sinks = {r.name: mobile[r.reactant] for r in program.conversions if not r.products and r.reactant in mobile}
        return cls(mobile, surface, sinks)

    def dissolved(self, fields):
        return sum(fields[name] * w for name, w in self.mobile.items())

    def stationary(self, material):
        return sum(material["surface_bound"][name] * w for name, w in self.surface.items())

    def lost(self, material):
        adsorbate = sum(material["surface_lost"][name] * w for name, w in self.surface.items())
        return adsorbate + sum(material["extracellular_extent"][name] * w for name, w in self.sinks.items())
