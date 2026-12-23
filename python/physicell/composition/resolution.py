"""Bind units and named references once and yield each numerical variant."""

import itertools
from dataclasses import asdict

from ..chemistry import IntracellularChemistry
from ..protein import validate_model_settings
from .profiles import Merge, contracts
from .profiles import name as _name


def check_references(settings, merge):
    for cell in settings.get("cell_definitions", ()):
        chemistry = cell.get("phenotype", {}).get("intracellular_chemistry", {})
        species = {s["name"] for s in chemistry.get("species", ())}
        base = f"/cell_definitions/{cell['name']}/phenotype/intracellular_chemistry/reactions"
        seen = set()
        for reaction in chemistry.get("reactions", ()):
            label = reaction["name"]
            path = f"{base}/{label}"
            if label in seen:
                raise ValueError(f"Duplicate reaction {path} in {merge.location(path, merge.origin(path))}")
            seen.add(label)
            for key in ("driver", "catalyst", "inhibitor", "reactants", "products", "regulators"):
                if key not in reaction:
                    continue
                values = reaction[key]
                if key == "regulators":
                    values = [row.get("name") for row in values if row["source"] == "species"]
                elif key not in ("reactants", "products"):
                    values = (values,)
                for value in values:
                    if value not in species:
                        at = f"{path}/{key}"
                        source = merge.location(at, merge.origin(at))
                        raise ValueError(f"Unknown species {value!r} at {at} in {source}")


def _native_unit(key, row):
    if key == "rate":
        return {"constant": "fmol/min", "saturation": "fmol/min", "first_order": "1/min",
                "mass_action": "1/(mM min)", "enzyme": "1/min", "permeation": "um/min"}.get(row.get("law", "constant"))
    if key == "half":
        return row.get("units")
    native_units = {
        "reference_volume_um3": "um3",
        "area_um2": "um2",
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


def _resolve(node, merge, values, used, path="", parent=None, key=""):
    if isinstance(node, list):
        return [_resolve(v, merge, values, used, f"{path}/{_name(v) or i}") for i, v in enumerate(node)]
    if not isinstance(node, dict):
        return node
    if "parameter" not in node:
        return {k: _resolve(v, merge, values, used, f"{path}/{k}", node, k) for k, v in node.items()}
    records = merge.records
    name = node["parameter"]
    location = merge.location(path, merge.origin(path))
    if set(node) != {"parameter", "units"} or name not in records:
        raise ValueError(f"Unknown or malformed parameter {name!r} at {path} in {location}")
    native = "nt/bp" if path.rpartition("/")[0].endswith("/additional_nucleotides_per_bp") else _native_unit(key, parent)
    if records[name].units != node["units"] or (native and native != node["units"]):
        raise ValueError(f"Unit conflict for {name} at {path}, expected {native or node['units']} in {location}")
    if name not in values:
        raise ValueError(f"Unresolved input {name} at {path} in {location}. Supply evidence or a separate numerical profile")
    used.setdefault(name, []).append(path)
    return values[name]


def compose(profiles, *, study=False):
    profiles = tuple(profiles)
    contracts(profiles)
    merge = Merge()
    for index, profile in enumerate(profiles):
        merge.add(profile, index)
    native, records = merge.settings, merge.records
    check_references(native, merge)
    history = [asdict(p) for p in profiles]
    active = {name: m.values for name, m in records.items() if m.values}
    for point in itertools.product(*active.values()):
        values = dict(zip(active.keys(), point, strict=True))
        used = {}
        settings = _resolve(native, merge, values, used)
        if unused := set(values).difference(used):
            raise ValueError(f"Unused measurements {sorted(unused)}")
        if study and set(settings).intersection({"medium_schedule", "well_fluid", "plate_washes", "plate_surface", "boundary_schedule", "domain", "save", "initial_conditions"}):
            raise ValueError("The study protocol owns geometry, seeding, sampling and interventions")
        for definition in settings.get("cell_definitions", ()):
            chemistry = definition.get("phenotype", {}).get("intracellular_chemistry")
            if chemistry:
                IntracellularChemistry._read(chemistry)
        validate_model_settings({**settings, "track_lineage": True} if study else settings)
        gaps = [name for name, value in records.items() if value.evidence.status == "unknown"]
        provisional = [profile.name for profile in profiles if profile.evidence.status
                       not in {"measured", "derived"}]
        provisional.extend(name for name, m in records.items() if m.evidence.status not in {"measured", "derived", "unknown"})
        yield settings, {"inputs": history, "changes": merge.changes, "owners": merge.owners,
                         "resolved": values, "locations": used, "missing": gaps,
                         "provisional": provisional, "status": "open" if gaps or provisional else "unvalidated"}
