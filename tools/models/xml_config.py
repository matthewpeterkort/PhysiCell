"""Adapter from upstream PhysiCell XML to the active model schema."""

import math
import re
import unicodedata
from collections import Counter
from pathlib import Path

from physicell._generated._contract import (
    CHOICES,
    FIELDS,
    IDENTIFIERS,
    INLINE_FIELDS,
    MAP_KEYS,
    MAP_VALUES,
    REFERENCES,
    SELECTOR_TARGETS,
)

SEQUENCES = {
    "cell_definitions": "cell_definition",
    "death": "model",
    "phase_transition_rates": "rate",
    "transition_rates": "rate",
    "phase_durations": "duration",
    "Dirichlet_options": "boundary_value",
    "cell_adhesion_affinities": "cell_adhesion_affinity",
    "chemotactic_sensitivities": "chemotactic_sensitivity",
    "secretion": "substrate",
    "live_phagocytosis_rates": "phagocytosis_rate",
    "attack_rates": "attack_rate",
    "fusion_rates": "fusion_rate",
    "transformation_rates": "transformation_rate",
}

LIST_FIELDS = {
    ("microenvironment_setup", "variable"): "substrates",
    ("initial_parameter_distributions", "distribution"): "distributions",
    ("standard_asymmetric_division", "asymmetric_division_probability"): "probabilities",
}

CANONICAL_IDENTIFIER = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*")
MODEL_CODES = {
    0: "ki67_advanced", 1: "ki67_basic", 2: "flow_cytometry_basic", 3: "live_apoptotic",
    4: "total_cells", 5: "live", 6: "flow_cytometry_separated", 7: "cycling_quiescent",
    100: "apoptosis", 101: "necrosis", 102: "autophagy",
}
MODEL_NAMES = {
    "ki67 (advanced)": "ki67_advanced", "ki67 (basic)": "ki67_basic",
    "flow cytometry model (basic)": "flow_cytometry_basic", "live": "live",
    "flow cytometry model (separated)": "flow_cytometry_separated",
    "cycling-quiescent model": "cycling_quiescent",
    "apoptosis": "apoptosis", "necrosis": "necrosis", "autophagy": "autophagy",
}

_XML_BEHAVIORS = {
    "migration persistence time": "persistence_time", "is_movable": "movable",
    "cell-cell adhesion": "adhesion", "cell-cell repulsion": "repulsion",
    "cell-cell adhesion elastic constant": "spring_elasticity",
    "relative maximum adhesion distance": "adhesion_distance",
    "cell-BM adhesion": "basement_adhesion", "cell-BM repulsion": "basement_repulsion",
    "phagocytose apoptotic cell": "apoptotic_phagocytosis",
    "phagocytose necrotic cell": "necrotic_phagocytosis",
    "phagocytose other dead cell": "other_dead_phagocytosis",
    "cell attachment rate": "attachment_rate", "cell detachment rate": "detachment_rate",
    "maximum number of cell attachments": "max_attachments", "attack damage rate": "attack_damage",
}
_XML_BEHAVIOR_TARGETS = {
    "chemotactic sensitivity to ": "chemotaxis", "transform to ": "transformation",
    "adhesive affinity to ": "adhesion_affinity", "phagocytose ": "live_phagocytosis",
    "fuse to ": "fusion", "asymmetric division to ": "asymmetric_division",
    "immunogenicity to ": "immunogenicity", "attack ": "attack", "custom:": "custom",
    "exit from cycle phase ": "cycle_exit",
}

_GREEK_NAMES = (
    "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron "
    "pi rho sigma tau upsilon phi chi psi omega"
).split()
_SCIENTIFIC_SYMBOLS = str.maketrans({
    **dict(zip("αβγδεζηθικλμνξοπρστυφχψω", _GREEK_NAMES, strict=True)),
    **dict(zip("ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ", _GREEK_NAMES, strict=True)),
    "ς": "sigma",
})


def canonical_identifier(original):
    """Convert an upstream XML name to a candidate identifier."""
    text = unicodedata.normalize("NFKD", original.strip()).translate(_SCIENTIFIC_SYMBOLS)
    text = "".join(char for char in text if not unicodedata.category(char).startswith("M"))
    text = re.sub(r"([A-Z])([A-Z][a-z])", r"\1_\2", text)
    text = re.sub(r"([a-z])([A-Z])", r"\1_\2", text)
    text = text.translate(str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz"))
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    if text and text[0].isdigit():
        return f"id_{text}"
    return text or "unnamed"


def canonical_namespace(declarations):
    """Assign names in declaration order while reserving existing canonical IDs."""
    names = tuple(declarations)
    if len(set(names)) != len(names):
        raise ValueError("Duplicate XML declaration in the same namespace")
    used = {name for name in names if CANONICAL_IDENTIFIER.fullmatch(name)}
    assigned = {}
    for original in names:
        if CANONICAL_IDENTIFIER.fullmatch(original):
            assigned[original] = original
            continue
        candidate = canonical_identifier(original)
        name = candidate
        suffix = 2
        while name in used:
            name = f"{candidate}_{suffix}"
            suffix += 1
        assigned[original] = name
        used.add(name)
    return assigned


def canonicalize_xml_names(model):
    """Convert XML declarations and references to canonical identifiers."""
    custom_data = dict.fromkeys(
        name for cell in model.get("cells", {}).values() for name in cell.get("custom_data", {})
    )
    names = {
        "cells": canonical_namespace(model.get("cells", {})),
        "substrates": canonical_namespace(model.get("substrates", {})),
        "custom_data": canonical_namespace(custom_data),
    }

    def convert(table, field, value):
        key = table, field
        kind = FIELDS[table][field]
        family = IDENTIFIERS.get(key) or REFERENCES.get(key)
        if kind.startswith("[") and isinstance(value, (dict, list)):
            entry = kind[1:-1]
            if member := MAP_KEYS.get(key):
                projected = MAP_VALUES.get(key)
                return {
                    convert(entry, member, name):
                    (convert(entry, projected, item) if projected else record(entry, item))
                    for name, item in value.items()
                }
            return [record(entry, row) for row in value]
        if family in names:
            if value and value not in names[family]:
                raise ValueError(f"Unknown XML {family} name {value!r} in {table}.{field}")
            return names[family].get(value, value)
        if kind in {"Signal", "Behavior"} and isinstance(value, dict):
            (token, target), = value.items()
            for (owner, member), tokens in SELECTOR_TARGETS.items():
                if owner == kind and token in tokens.split(","):
                    return {token: convert(kind, member, target)}
        return record(kind, value)

    def record(table, value):
        if table not in FIELDS or not isinstance(value, dict):
            return value
        result = {}
        for key, item in value.items():
            if key in FIELDS[table]:
                result[key] = convert(table, key, item)
                continue
            for (owner, field) in INLINE_FIELDS:
                if owner == table and key in FIELDS[FIELDS[owner][field]]:
                    result[key] = convert(FIELDS[owner][field], key, item)
                    break
            else:
                result[key] = item
        return result

    return record("Model", model)


def xml_domain(domain):
    """Read the upstream mesh without changing voxel dimensions."""
    planar = str(domain.get("use_2D", False)).lower() == "true"
    spacing = domain["dx"]
    axes = "xy" if planar else "xyz"
    if any(float(domain[f"d{axis}"]) != float(spacing) for axis in axes):
        raise ValueError("XML mesh spacing must match along the simulated axes")
    result = {axis: [domain[f"{axis}_min"], domain[f"{axis}_max"]] for axis in axes}
    result["spacing"] = spacing
    if planar:
        result["thickness"] = domain["dz"]
    return result


def decode_xml(node, *, keep_units=False):
    if node.tag == "cell_rules":
        return [decode_xml(rule) for rule in node.findall("rulesets/ruleset")]
    if node.tag in SEQUENCES:
        return [decode_xml(child) for child in node.findall(SEQUENCES[node.tag])]

    values = {
        key: value
        for key, value in node.attrib.items()
        if key != "description" and (key != "version" or node.tag == "ruleset")
    }
    if not keep_units and node.tag != "variable":
        values.pop("units", None)

    text = (node.text or "").strip()
    if not len(node):
        if not values:
            return text
        if text or keep_units:
            values["value"] = text
        return values

    counts = Counter(child.tag for child in node)
    for child in node:
        value = decode_xml(child, keep_units=node.tag in {"custom_data", "user_parameters"})
        key = LIST_FIELDS.get((node.tag, child.tag))
        if key:
            values.setdefault(key, []).append(value)
        elif counts[child.tag] > 1 or child.tag in values:
            raise ValueError(f"Repeated field {child.tag} in {node.tag}")
        else:
            values["phase_transition_rates" if child.tag == "transition_rates" else child.tag] = value
    return values


_NUMBER = re.compile(r"-?(?:0[xX](?:[0-9a-fA-F]+\.?[0-9a-fA-F]*|\.[0-9a-fA-F]+)(?:[pP][+-]?\d+)?"
                     r"|(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)")


def boolean(value):
    spellings = {"true": True, "false": False}
    key = str(value).lower()
    if key not in spellings:
        raise ValueError(f"Expected true or false, got {value!r}")
    return spellings[key]


def custom_value(text):
    """Read a custom quantity from an upstream XML scalar or numeric list."""
    result = []
    cursor = 0
    text = str(text)
    while cursor < len(text):
        if text[cursor] not in "0123456789.-eE":
            cursor += 1
            continue
        match = _NUMBER.match(text, cursor)
        if match is None:
            raise ValueError(f"Invalid custom quantity {text!r}")
        token = match[0]
        value = float.fromhex(token) if "0x" in token.lower() else float(token)
        if not math.isfinite(value):
            raise ValueError(f"Nonfinite custom quantity {text!r}")
        result.append(value)
        cursor = match.end()
    if not result:
        raise ValueError("Custom quantity requires a number or nonempty vector")
    return result[0] if len(result) == 1 else result


def read_population(model, count):
    if "initial_conditions" not in model and count is None:
        return
    conditions = model.pop("initial_conditions", {})
    positions = conditions.get("cell_positions", {})
    if "enabled" not in positions and positions:
        positions["enabled"] = False
    if positions.pop("type", "csv") not in ("csv", "CSV"):
        raise ValueError("XML cell positions require CSV")
    folder = positions.pop("folder", "")
    if folder and positions.get("filename"):
        positions["filename"] = str(Path(folder) / positions["filename"])
    if count is not None:
        positions["random_per_type"] = count
    model["initial"] = positions


def read_distribution(row):
    behavior = row["behavior"]
    token = _XML_BEHAVIORS.get(behavior, canonical_identifier(behavior))
    if token in CHOICES["Behavior", "kind"] and not any(
        token in tokens.split(",") for (owner, _), tokens in SELECTOR_TARGETS.items() if owner == "Behavior"
    ):
        selector = token
    else:
        selector = None
        for prefix, target in _XML_BEHAVIOR_TARGETS.items():
            if behavior.startswith(prefix):
                value = behavior.removeprefix(prefix)
                selector = {target: int(value) if target == "cycle_exit" else value}
                break
        for suffix, target in ((" secretion target", "secretion_target"), (" secretion", "secretion"),
                               (" uptake", "uptake"), (" export", "export_rate")):
            if selector is None and behavior.endswith(suffix):
                selector = {target: behavior.removesuffix(suffix)}
        if selector is None:
            raise ValueError(f"Unsupported XML distribution behavior {behavior!r}")
    row["behavior"] = selector
    row["type"] = {
        "Uniform": "uniform", "LogUniform": "log_uniform", "Normal": "normal",
        "LogNormal": "log_normal", "Log10Normal": "log10_normal",
    }.get(row["type"], row["type"])
    return row


def read_mechanics(record):
    for old, new in (
        ("cell_BM_adhesion_strength", "cell_bm_adhesion_strength"),
        ("cell_BM_repulsion_strength", "cell_bm_repulsion_strength"),
    ):
        if old in record:
            record[new] = record.pop(old)
    if "cell_adhesion_affinities" in record:
        record["affinities"] = {row["name"]: row.get("value", 0) for row in record.pop("cell_adhesion_affinities")}
    options = record.pop("options", {})
    for old, new in (
        ("set_relative_equilibrium_distance", "relative_equilibrium"),
        ("set_absolute_equilibrium_distance", "absolute_equilibrium"),
    ):
        if old in options:
            record[new] = options[old]
            record[new].setdefault("enabled", False)


def read_motility(record):
    record.update(record.pop("options", {}))
    if "use_2D" in record:
        record["planar"] = record.pop("use_2D")
    if "chemotaxis" in record:
        simple = record["chemotaxis"]
        simple.setdefault("enabled", False)
        if simple.get("substrate"):
            simple.setdefault("direction", 0)
    if "advanced_chemotaxis" in record:
        advanced = record["advanced_chemotaxis"]
        advanced.setdefault("enabled", False)
        if "chemotactic_sensitivities" in advanced:
            advanced["sensitivities"] = {
                row["substrate"]: row.get("value", 0) for row in advanced.pop("chemotactic_sensitivities")
            }


def xml_cell_inheritance(model):
    """Express upstream XML inheritance as explicit native authoring."""
    cells = model.get("cell_definitions", ())
    if not cells:
        return
    names = [cell["name"] for cell in cells]
    substrates = [row["name"] for row in model.get("microenvironment_setup", {}).get("substrates", ())]

    def reset_missing_targets(record, field, targets):
        rows = record.setdefault(field, [])
        if rows:
            specified = {row["name"] for row in rows}
            rows.extend({"name": name, "value": 0} for name in targets if name not in specified)

    for index, cell in enumerate(cells):
        parent = cell.pop("parent_type", None)
        traits = cell.setdefault("phenotype", {})
        interactions = traits.get("cell_interactions")
        if interactions is not None:
            interactions.setdefault("dead_phagocytosis_rate", 0)
            interactions.setdefault("attack_damage_rate", 0)
            interactions.setdefault("attack_duration", 0)
        if parent is not None:
            if parent not in names[:index]:
                raise ValueError(f"XML parent {parent!r} for {cell['name']!r} must be declared first")
            cell["parent"] = parent
            continue
        if index == 0:
            continue
        cell["parent"] = names[0]
        interactions = traits.setdefault("cell_interactions", {
            "dead_phagocytosis_rate": 0, "attack_damage_rate": 1,
        })
        for field in ("live_phagocytosis_rates", "attack_rates", "fusion_rates"):
            reset_missing_targets(interactions, field, names)
        reset_missing_targets(traits.setdefault("cell_transformations", {}), "transformation_rates", names)

        secretion = traits.setdefault("secretion", [])
        if secretion:
            authored = {row["name"]: row for row in secretion}
            for name in substrates:
                if name not in authored:
                    authored[name] = {"name": name}
                    secretion.append(authored[name])
                for field in ("secretion_rate", "secretion_target", "uptake_rate", "net_export_rate"):
                    authored[name].setdefault(field, 0)

        motility = traits.setdefault("motility", {})
        motility.setdefault("enabled", False)
        motility.setdefault("chemotaxis", {"enabled": False})
        advanced = motility.setdefault("advanced_chemotaxis", {"enabled": False})
        sensitivities = advanced.setdefault("sensitivities", {})
        if sensitivities:
            for name in substrates:
                sensitivities.setdefault(name, 0)

        division = traits.setdefault("cycle", {}).setdefault("standard_asymmetric_division", {})
        probabilities = division.setdefault("probabilities", [])
        if probabilities:
            reset_missing_targets(division, "probabilities", names)


def read_fate(record):
    code = record.pop("code", None)
    name = record.pop("name", "")
    if code is not None or name:
        model = MODEL_CODES.get(int(code)) if code is not None else MODEL_NAMES.get(name.lower())
        if model is None:
            raise ValueError(f"Unknown XML cycle or death model {code if code is not None else name!r}")
        record["model"] = model
    if "death_rate" in record:
        record["rate"] = record.pop("death_rate")
    if "phase_transition_rates" in record:
        keys = {"start_index": "start", "end_index": "end", "value": "rate"}
        record["transitions"] = [
            {keys.get(key, key): value for key, value in item.items()}
            for item in record.pop("phase_transition_rates")
        ]
    if "phase_durations" in record:
        keys = {"index": "phase", "value": "duration"}
        record["durations"] = [
            {keys.get(key, key): value for key, value in item.items()}
            for item in record.pop("phase_durations")
        ]
    if "standard_asymmetric_division" in record:
        division = record.pop("standard_asymmetric_division")
        if "probabilities" in division:
            division["probabilities"] = {
                row["name"]: row.get("value", 0) for row in division["probabilities"]
            }
        record["asymmetric_division"] = division


def read_fields(model):
    field_setup = model.pop("microenvironment_setup", None)
    if field_setup is None:
        return
    substrates = {}
    for row in field_setup.get("substrates", ()):
        name = row.pop("name")
        row.pop("ID", None)
        row.update(row.pop("physical_parameter_set", {}))
        if "Dirichlet_boundary_condition" in row:
            row["boundary"] = row.pop("Dirichlet_boundary_condition")
        if "Dirichlet_options" in row:
            row["faces"] = {face.pop("ID"): face for face in row.pop("Dirichlet_options")}
        if name in substrates:
            raise ValueError(f"Duplicate XML substrate {name!r}")
        substrates[name] = row
    model["substrates"] = substrates
    if options := field_setup.get("options"):
        options.pop("calculate_gradients", None)
        if "track_internalized_substrates_in_each_agent" in options:
            options["track_internalized_substrates"] = options.pop("track_internalized_substrates_in_each_agent")
        for field in ("initial_condition", "dirichlet_nodes"):
            if external := options.get(field):
                folder = external.pop("folder", "")
                if external.get("filename") and folder:
                    external["filename"] = str(Path(folder) / external["filename"])
                external.setdefault("enabled", False)
                if external.get("type"):
                    external["type"] = external["type"].lower()
        model["field_options"] = options


def read_xml(root):
    """Bind the upstream PhysiCell XML vocabulary to active configuration fields."""
    if root.tag != "PhysiCell_settings":
        raise ValueError("Expected a PhysiCell_settings XML document")
    model = decode_xml(root) or {}
    model.pop("parallel", None)
    if "domain" in model:
        model["domain"] = xml_domain(model["domain"])

    authored_options = "options" in model
    options = model.get("options") or {}
    if boolean(options.pop("legacy_random_points_on_sphere_in_divide", False)):
        raise ValueError("Legacy random division orientation is unsupported")
    if "disable_automated_spring_adhesions" in options:
        options["automated_spring_adhesions"] = not boolean(options.pop("disable_automated_spring_adhesions"))
    seed = options.pop("random_seed", "")
    parameters = model.pop("user_parameters", {})
    override = parameters.get("random_seed", {})
    if override.get("type") == "int":
        parameters.pop("random_seed")
        legacy_seed = int(override["value"])
        if not -(2**31) <= legacy_seed < 2**31:
            raise ValueError("XML integer random_seed is outside the native signed range")
        options["seed"] = legacy_seed % 2**32
    elif authored_options:
        if seed in ("", "random", "system_clock"):
            options["clock_seed"] = True
        else:
            options["seed"] = int(seed)
    if authored_options or options:
        model["options"] = options

    count = parameters.pop("number_of_cells", None)
    if count is not None and count.get("type") != "int":
        raise ValueError("XML number_of_cells must be an integer")
    read_population(model, int(count["value"]) if count is not None else None)
    if parameters:
        converted = {}
        names = canonical_namespace(parameters)
        alternatives = {"int": ("integer", int), "bool": ("flag", boolean), "string": ("text", str)}
        for name, parameter in parameters.items():
            if name in ("number_of_cells", "random_seed"):
                raise ValueError(f"XML metadata parameter {name} conflicts with a simulation control")
            tag, parse = alternatives.get(parameter.get("type"), ("number", float))
            converted[names[name]] = {tag: parse(parameter["value"])}
            if "units" in parameter:
                converted[names[name]]["units"] = parameter["units"]
        model["parameters"] = converted

    if "cell_rules" in model:
        model["rule_files"] = []
        for ruleset in model.pop("cell_rules"):
            enabled = boolean(ruleset.get("enabled", False))
            filename = ruleset.get("filename")
            if enabled:
                if (ruleset.get("protocol", "CBHG") != "CBHG"
                        or ruleset.get("format", "csv").lower() != "csv"
                        or float(ruleset.get("version", "3.0")) != 3.0):
                    raise ValueError("Enabled XML cell rules require CBHG v3 CSV")
                if not filename:
                    raise ValueError("Enabled XML cell rules require a filename")
            if filename:
                entry = {"filename": str(Path(ruleset.get("folder", "")) / filename)}
                if not enabled:
                    entry["enabled"] = False
                model["rule_files"].append(entry)
    if "cell_insertions" in model:
        model["insertions"] = model.pop("cell_insertions")
    if "save" in model:
        save = model["save"]
        save.pop("legacy_data", None)
        save.pop("SVG", None)
        if "enable" in save.get("full_data", {}):
            save["full_data"]["enabled"] = save["full_data"].pop("enable")
    for cell in model.get("cell_definitions", ()):
        phenotype = cell.get("phenotype", {})
        if "mechanics" in phenotype:
            read_mechanics(phenotype["mechanics"])
        if "motility" in phenotype:
            read_motility(phenotype["motility"])
        for datum in cell.get("custom_data", {}).values():
            datum["value"] = custom_value(datum["value"])
        traction = phenotype.get("spreading", {}).get("traction", {})
        if "initial_pN" in traction:
            initial = traction.pop("initial_pN")
            if initial == "equilibrium":
                traction["initial_equilibrium"] = True
            else:
                traction["initial_pn"] = float(initial)
    xml_cell_inheritance(model)
    read_fields(model)
    cells = {}
    for cell in model.pop("cell_definitions", ()):
        name = cell.pop("name")
        if name in cells:
            raise ValueError(f"Duplicate XML cell name {name!r}")
        if "ID" in cell:
            cell["id"] = cell.pop("ID")
        phenotype = cell.pop("phenotype", {})
        distributions = cell.pop("initial_parameter_distributions", {})
        if boolean(distributions.get("enabled", True)) and "distributions" in distributions:
            cell["distributions"] = [
                read_distribution(row) for row in distributions["distributions"] if boolean(row.get("enabled", True))
            ]
        if "secretion" in phenotype:
            keys = {"secretion_rate": "rate", "secretion_target": "target",
                    "uptake_rate": "uptake", "net_export_rate": "export_rate"}
            phenotype["secretion"] = {
                row.pop("name"): {keys.get(key, key): value for key, value in row.items()}
                for row in phenotype["secretion"]
            }
        if "cell_interactions" in phenotype:
            interactions = phenotype.pop("cell_interactions")
            for key in ("attack", "fusion", "live_phagocytosis"):
                if key + "_rates" in interactions:
                    interactions[key] = {
                        row["name"]: row.get("value", 0) for row in interactions.pop(key + "_rates")
                    }
            phenotype["interactions"] = interactions
        if "cell_transformations" in phenotype:
            transformations = phenotype.pop("cell_transformations")
            phenotype["transformations"] = {
                row["name"]: row.get("value", 0) for row in transformations.get("transformation_rates", ())
            }
        if "cell_integrity" in phenotype:
            phenotype["integrity"] = phenotype.pop("cell_integrity")
        if "cycle" in phenotype:
            read_fate(phenotype["cycle"])
        for death in phenotype.get("death", ()):
            death.setdefault("death_rate", 0)
            read_fate(death)
        cells[name] = {**cell, **phenotype}
    if cells:
        model["cells"] = cells
    return canonicalize_xml_names(model)


