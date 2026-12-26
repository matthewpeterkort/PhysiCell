"""Convert the upstream extended tumor–immune example and seed its planar tissue."""

import argparse
import csv
import math
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from tools.models.convert_model_xml import write_model
from tools.models.xml_config import decode_xml, read_xml


def seed_positions(root: ET.Element, positions: Path) -> None:
    """Place the upstream example's radial cell populations in CSV order."""
    model = decode_xml(root)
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
                writer.writerow((x_center + radius * math.cos(angle), y_center + radius * math.sin(angle), 0, name))

def prepare(settings: Path, rules: Path, output: Path) -> None:
    root = ET.parse(settings).getroot()
    model = read_xml(root)
    positions = output / "cells.csv"
    seed_positions(root, positions)

    destination_rules = output / "cell_rules.csv"
    if rules.resolve() != destination_rules.resolve():
        shutil.copyfile(rules, destination_rules)
    ruleset, = model["rules"]
    ruleset.update(filename=str(destination_rules.resolve()))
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
