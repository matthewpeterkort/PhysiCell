"""Convert the upstream extended tumor–immune example and seed its planar tissue."""

import argparse
import csv
import math
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from tools.models.convert_model_xml import convert, yaml_lines


def prepare(settings: Path, rules: Path, output: Path) -> None:
    model = convert(ET.parse(settings).getroot())
    model.pop("parallel", None)  # Upstream OpenMP settings are outside the model schema.
    parameters = model["user_parameters"]
    domain = model["domain"]
    if domain["use_2D"].lower() != "true":
        raise ValueError("Expected the planar tumor_immune_extended model")
    ruleset, = model["cell_rules"]
    x_center = (float(domain["x_min"]) + float(domain["x_max"])) / 2
    y_center = (float(domain["y_min"]) + float(domain["y_max"])) / 2
    rng = random.Random(int(model["options"]["random_seed"]))

    def parameter(name, default=None):
        return parameters.get(name, {}).get("value", default)

    output.mkdir(parents=True, exist_ok=True)
    positions = output / "cells.csv"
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

    destination_rules = output / "cell_rules.csv"
    if rules.resolve() != destination_rules.resolve():
        shutil.copyfile(rules, destination_rules)
    ruleset.update(folder=str(output), filename=destination_rules.name)
    parameters["number_of_cells"]["value"] = "0"
    model["initial_conditions"]["cell_positions"] = {
        "enabled": "true", "type": "csv", "folder": str(output), "filename": positions.name
    }
    model["save"]["folder"] = str(output / "run")
    (output / "model.yaml").write_text("\n".join(yaml_lines(model)) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("settings", type=Path)
    parser.add_argument("rules", type=Path)
    parser.add_argument("--output", type=Path, default=Path("output/tumor_immune_extended"))
    args = parser.parse_args()
    prepare(args.settings, args.rules, args.output)
