#!/usr/bin/env python3
"""Convert legacy PhysiCell XML into the standalone YAML schema."""

import argparse
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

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

NUMBER = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


def convert(node, *, keep_units=False):
    if node.tag == "cell_rules":
        return [convert(rule) for rule in node.findall("rulesets/ruleset")]
    if node.tag in SEQUENCES:
        return [convert(child) for child in node.findall(SEQUENCES[node.tag])]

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
        value = convert(child, keep_units=node.tag in {"custom_data", "user_parameters"})
        key = LIST_FIELDS.get((node.tag, child.tag))
        if key:
            values.setdefault(key, []).append(value)
        elif counts[child.tag] > 1 or child.tag in values:
            raise ValueError(f"Repeated field {child.tag} in {node.tag}")
        else:
            values["phase_transition_rates" if child.tag == "transition_rates" else child.tag] = value
    return values


def scalar(value):
    if value in {"True", "False", "TRUE", "FALSE"}:
        return value.lower()
    if value in {"true", "false"} or NUMBER.fullmatch(value):
        return value
    if re.fullmatch(r"[A-Za-z_][\w./-]*", value) and value.lower() not in {
        "true", "false", "yes", "no", "on", "off", "null", "y", "n"
    }:
        return value
    return json.dumps(value, ensure_ascii=False)


def flow_mapping(value):
    if not isinstance(value, dict) or not value or not all(isinstance(x, str) for x in value.values()):
        return None
    text = "{" + ", ".join(f"{scalar(key)}: {scalar(item)}" for key, item in value.items()) + "}"
    return text if len(text) <= 88 else None


def yaml_lines(value, indent=0):
    prefix = " " * indent
    if isinstance(value, dict) and value:
        for key, child in value.items():
            if compact := flow_mapping(child):
                yield f"{prefix}{scalar(key)}: {compact}"
                continue
            lines = yaml_lines(child, indent + 2)
            if isinstance(child, (dict, list)) and child:
                yield f"{prefix}{scalar(key)}:"
                yield from lines
            else:
                yield f"{prefix}{scalar(key)}: {next(lines).lstrip()}"
    elif isinstance(value, list) and value:
        for child in value:
            if compact := flow_mapping(child):
                yield f"{prefix}- {compact}"
                continue
            lines = yaml_lines(child, indent + 2)
            yield f"{prefix}- {next(lines).lstrip()}"
            yield from lines
    elif isinstance(value, dict):
        yield prefix + "{}"
    elif isinstance(value, list):
        yield prefix + "[]"
    else:
        yield prefix + scalar(value)


def xml_to_yaml(root: ET.Element) -> str:
    if root.tag != "PhysiCell_settings":
        raise ValueError("Expected a PhysiCell_settings XML document")
    return "\n".join(yaml_lines(convert(root))) + "\n"


def dump_model(root, destination):
    Path(destination).write_text(xml_to_yaml(root), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xml", type=Path)
    parser.add_argument("yaml", type=Path)
    args = parser.parse_args()
    dump_model(ET.parse(args.xml).getroot(), args.yaml)
