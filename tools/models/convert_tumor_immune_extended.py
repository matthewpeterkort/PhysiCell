"""Convert the upstream extended tumor–immune example and seed its planar tissue."""

import argparse
import csv
import math
import random
import xml.etree.ElementTree as ET
from pathlib import Path

from tools.models.convert_model_xml import write_model
from tools.models.xml_config import canonical_namespace, decode_xml, read_xml


def seed_positions(model, positions, cell_names):
    """Place the upstream example's radial cell populations in CSV order."""
    parameters = model["user_parameters"]
    domain = model["domain"]
    if domain["use_2D"].lower() != "true":
        raise ValueError("Expected the planar tumor_immune_extended model")
    x_center = (float(domain["x_min"]) + float(domain["x_max"])) / 2
    y_center = (float(domain["y_min"]) + float(domain["y_max"])) / 2
    rng = random.Random(int(model["options"]["random_seed"]))

    def parameter(name, default=None):
        return parameters.get(name, {}).get("value", default)

    positions.parent.mkdir(parents=True, exist_ok=True)
    with positions.open("w", encoding="utf-8", newline="") as cells:
        writer = csv.writer(cells)
        writer.writerow(("x", "y", "z", "type"))
        for definition in model["cell_definitions"]:
            name = definition["name"]
            key = name.replace(" ", "_")
            count = int(parameter(f"number_of_{key}", parameter("number_of_cells")))
            inner = float(parameter(f"min_position_{key}", parameter("min_position_cells")))
            outer = float(parameter(f"max_position_{key}", parameter("max_position_cells")))
            for _ in range(count):
                radius = math.sqrt(rng.uniform(inner * inner, outer * outer))
                angle = rng.uniform(0, math.tau)
                writer.writerow((x_center + radius * math.cos(angle), y_center + radius * math.sin(angle), 0, cell_names[name]))

def convert_rules(source, destination, cell_names, substrates, custom_data):
    """Write canonical identifiers into the upstream CBHG rule table."""
    def selectors(names, *patterns):
        return {
            pattern.format(original): pattern.format(canonical)
            for original, canonical in names.items()
            for pattern in patterns
        }

    custom_selectors = selectors(custom_data, "custom:{}", "custom: {}")
    signals = (
        selectors(cell_names, "contact with {}")
        | selectors(substrates, "{}", "internalized {}", "{} gradient", "gradient of {}")
        | custom_selectors
    )
    behaviors = (
        selectors(cell_names, "attack {}", "transform to {}", "adhesive affinity to {}", "phagocytose {}",
                  "fuse to {}", "asymmetric division to {}", "immunogenicity to {}")
        | selectors(substrates, "{} secretion", "{} secretion target", "{} uptake", "{} export",
                    "chemotactic sensitivity to {}")
        | custom_selectors
    )
    lines = source.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines, 1):
        if not line.strip() or line.lstrip().startswith("//"):
            continue
        delimiter = "," if line.count(",") == 7 else "\t"
        fields = line.split(delimiter)
        if len(fields) != 8:
            raise ValueError(f"{source}:{i}: expected eight CBHG rule columns")
        if fields[0] not in cell_names:
            raise ValueError(f"{source}:{i}: unknown XML cell {fields[0]!r}")
        fields[0] = cell_names[fields[0]]
        fields[1] = signals.get(fields[1], fields[1])
        fields[3] = behaviors.get(fields[3], fields[3])
        lines[i - 1] = delimiter.join(fields)
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")


def prepare(settings: Path, rules: Path, output: Path) -> None:
    root = ET.parse(settings).getroot()
    model = read_xml(root)
    upstream = decode_xml(root)
    cells = upstream["cell_definitions"]
    cell_names = canonical_namespace(cell["name"] for cell in cells)
    substrates = canonical_namespace(row["name"] for row in upstream["microenvironment_setup"]["substrates"])
    custom_data = canonical_namespace(dict.fromkeys(name for cell in cells for name in cell.get("custom_data", {})))

    positions = output / "cells.csv"
    seed_positions(upstream, positions, cell_names)
    destination_rules = output / "cell_rules.csv"
    convert_rules(rules, destination_rules, cell_names, substrates, custom_data)
    rule_file, = model["rule_files"]
    rule_file.update(filename=str(destination_rules.resolve()))
    model["initial"] = {"enabled": True, "filename": str(positions.resolve())}
    model["save"]["folder"] = str(output / "run")
    write_model(model, output / "model.yaml", input_root=settings.parent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("settings", type=Path)
    parser.add_argument("rules", type=Path)
    parser.add_argument("--output", type=Path, default=Path("output/tumor_immune_extended"))
    args = parser.parse_args()
    prepare(args.settings, args.rules, args.output)
