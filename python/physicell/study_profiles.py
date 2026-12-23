"""Versioned cell and compound inputs. Resolution has no access to comparison data."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from .chemistry import IntracellularChemistry
from .protein import validate_model_settings


class _Loader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep)
        if len(result) != len(node.value):
            raise ValueError(f"Duplicate input key near {node.start_mark}")
        return result


def read_input(path):
    doc = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=_Loader)
    if not isinstance(doc, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return doc


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(path):
    with Path(path).open("rb") as stream:
        sha = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
        return sha.hexdigest()


def canonical(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, ensure_ascii=False, indent=2) + "\n"


@dataclass(frozen=True, kw_only=True)
class Evidence:
    status: str
    source: str
    condition: str
    method: str
    uncertainty: str
    conversion: str

    def __post_init__(self):
        if self.status not in {"measured", "derived", "estimated", "transferred", "synthetic", "unknown"}:
            raise ValueError(f"Unrecognized evidence status {self.status}")
        if not all(isinstance(x, str) and x.strip() for x in asdict(self).values()):
            raise ValueError("Evidence requires source, condition, method, uncertainty and conversion")


@dataclass(frozen=True, kw_only=True)
class Measurement:
    quantity: str
    compartment: str
    units: str
    evidence: Evidence
    values: tuple[float, ...] = ()

    def __post_init__(self):
        if not self.quantity or not self.compartment or not self.units:
            raise ValueError("Specify quantity, compartment and units")
        if bool(self.values) == (self.evidence.status == "unknown"):
            raise ValueError("Unknown measurements must remain empty. All other measurements require values")
        if len(set(self.values)) != len(self.values) or any(
            isinstance(v, bool) or not math.isfinite(v) or v < 0 for v in self.values
        ):
            raise ValueError("Supply distinct nonnegative values in native units")

    @classmethod
    def read(cls, row):
        return cls(**{**row, "evidence": Evidence(**row["evidence"]), "values": tuple(row.get("values", ()))})


@dataclass(frozen=True, kw_only=True)
class Profile:
    """A versioned fragment of ordinary model settings, with source records for its quantities."""

    name: str
    revision: str
    evidence: Evidence
    settings: Mapping[str, Any]
    parameters: Mapping[str, Measurement]
    replaces: tuple[str, ...] = ()

    @classmethod
    def read(cls, data):
        return cls(**{**data, "evidence": Evidence(**data["evidence"]),
                      "parameters": {k: Measurement.read(v) for k, v in data.get("parameters", {}).items()},
                      "replaces": tuple(data.get("replaces", ()))})

    def __post_init__(self):
        if not self.name or not self.revision:
            raise ValueError("A profile needs a name and independent revision")


def _name(row):
    return str(row.get("name", row.get("substrate", row.get("lesion_class", "")))) if isinstance(row, dict) else ""


def _merge(left, right, path, replaces):
    """Overlay explicitly selected parameters or add named records without positional matching."""
    if path in replaces:
        replaces.remove(path)
        return deepcopy(right)
    if isinstance(left, dict) and isinstance(right, dict) and "parameter" not in left | right:
        for key, value in right.items():
            left[key] = _merge(left[key], value, f"{path}/{key}", replaces) if key in left else deepcopy(value)
    elif isinstance(left, list) and isinstance(right, list):
        if path.endswith("/proteins") and not right:
            return []
        records = {_name(row): i for i, row in enumerate(left)}
        if "" in records or len(records) != len(left) or len({_name(row) for row in right}) != len(right):
            raise ValueError(f"Ambiguous profile list at {path}")
        for row in right:
            label = _name(row)
            if not label:
                raise ValueError(f"Need named records to overlay {path}")
            if label in records:
                i = records[label]
                left[i] = _merge(left[i], row, f"{path}/{label}", replaces)
            else:
                left.append(deepcopy(row))
    elif left != right:
        raise ValueError(f"Conflicting settings at {path}. Declare which profile replaces it")
    return left


def _native_unit(key, row):
    if key == "rate":
        return {"constant": "fmol/min", "saturation": "fmol/min", "first_order": "1/min",
                "mass_action": "1/(mM min)", "enzyme": "1/min"}.get(row.get("law", "constant"))
    if key == "half":
        return row.get("units")
    native_units = {
        "reference_volume_um3": "um3",
        "sites_per_stalled_fork": "origins/fork",
        "capacity_fmol_residues_per_min": "fmol_residues/min",
        "synthesis_fmol_per_min": "fmol/min",
        "residues_per_protein": "residues/protein",
        "energy_per_protein": "fmol_ATP/fmol_protein",
        "half_life_min": "min",
        "recycling_fraction": "none",
        "maintenance_fmol_per_min": "fmol/min",
        "max_recharges_per_carrier_per_min": "1/min",
        "maintenance_memory_min": "min",
        "solid_um3_per_fmol_residue": "um3/fmol_residue",
        "nuclear_fraction": "none",
        "log_sigma": "none",
        "rho": "none",
        "priority": "none",
        "reference_units": "groups",
        "merotelic_probability": "probability",
        "nondisjunction_probability": "probability",
        "daughter_gain_probability": "probability",
        "cytokinesis_failure_probability": "probability",
        "phase": "none",
    }
    if key in native_units:
        return native_units[key]
    for suffix, unit in (("_um3_per_pore_min", "um3/(pore min)"), ("_bp_per_min", "bp/min"),
                         ("_per_mM_min", "1/(mM min)"), ("_fmol_per_min", "fmol/min"),
                         ("_per_min", "1/min"), ("_fmol", "fmol"), ("_mM", "mM")):
        if key.endswith(suffix):
            return unit
    return {"kin": "um/min", "kout": "um/min", "template_bp": "bp", "bp_per_collapse": "bp/fork",
            "nucleotides_per_bp": "nt/bp", "death_rate": "1/min", "total": "um3", "nuclear": "um3",
            "initial_condition": row.get("units")}.get(key)


def _resolve(node, records, values, used, path="", parent=None, key=""):
    if isinstance(node, list):
        return [_resolve(v, records, values, used, f"{path}/{_name(v) or i}") for i, v in enumerate(node)]
    if not isinstance(node, dict):
        return node
    if "parameter" not in node:
        return {k: _resolve(v, records, values, used, f"{path}/{k}", node, k) for k, v in node.items()}
    name = node["parameter"]
    if set(node) != {"parameter", "units"} or name not in records:
        raise ValueError(f"Unknown or malformed parameter at {path}")
    native = "nt/bp" if path.rpartition("/")[0].endswith("/additional_nucleotides_per_bp") else _native_unit(key, parent)
    if records[name].units != node["units"] or (native and native != node["units"]):
        raise ValueError(f"Unit conflict for {name} at {path}, expected {native or node['units']}")
    if name not in values:
        raise ValueError(f"Unresolved input {name} at {path}. Supply evidence or a separate numerical profile")
    used.setdefault(name, []).append(path)
    return values[name]


def resolve_profiles(cell: Profile, compound: Profile, condition: Profile, *additional: Profile):
    """Yield every declared combination. Unknown evidence stays visible and cannot supply a value."""
    native, records, history = {}, {}, []
    profiles = (cell, compound, condition, *additional)
    for profile in profiles:
        replaces = set(profile.replaces)
        native = _merge(native, profile.settings, "", replaces)
        for key, measurement in profile.parameters.items():
            if key in records:
                if f"parameters/{key}" not in replaces or measurement.units != records[key].units:
                    raise ValueError(f"Conflicting parameter {key} requires explicit replacement in matching units")
                replaces.remove(f"parameters/{key}")
            records[key] = measurement
        if replaces:
            raise ValueError(f"Unused replacements in {profile.name}: {sorted(replaces)}")
        history.append(asdict(profile))
    active = {name: m.values for name, m in records.items() if m.values}
    for point in itertools.product(*active.values()):
        values = dict(zip(active.keys(), point, strict=True))
        used = {}
        settings = _resolve(native, records, values, used)
        if unused := set(values).difference(used):
            raise ValueError(f"Unused measurements {sorted(unused)}")
        if set(settings).intersection({"medium_schedule", "well_fluid", "plate_washes", "plate_surface", "boundary_schedule", "domain", "save", "initial_conditions"}):
            raise ValueError("The study protocol owns geometry, seeding, sampling and interventions")
        for definition in settings["cell_definitions"]:
            chemistry = definition["phenotype"].get("intracellular_chemistry")
            if chemistry:
                IntracellularChemistry._read(chemistry)
        validate_model_settings({**settings, "track_lineage": True})
        gaps = [name for name, value in records.items() if value.evidence.status == "unknown"]
        provisional = [profile.name for profile in profiles if profile.evidence.status
                       not in {"measured", "derived"}]
        provisional.extend(name for name, m in records.items() if m.evidence.status not in {"measured", "derived", "unknown"})
        yield settings, {"inputs": history, "resolved": values, "locations": used, "missing": gaps,
                         "provisional": provisional, "status": "open" if gaps or provisional else "unvalidated"}
