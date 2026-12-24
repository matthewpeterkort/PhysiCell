"""List the chemistry, protein requests and assumptions resolved for an AU565 arm."""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

from physicell.composition.profiles import name
from physicell.composition.resolution import _native_unit
from physicell.experiments import StudySet


def leaves(node, path="", unit=""):
    """Use the same paths as the profile resolver, including named records."""
    if isinstance(node, dict) and "parameter" not in node:
        for key, value in node.items():
            units = _native_unit(str(key), node) if isinstance(value, int | float) else None
            yield from leaves(value, f"{path}/{key}", units or "")
    elif isinstance(node, (list, tuple)):
        for i, child in enumerate(node):
            yield from leaves(child, f"{path}/{name(child) or i}")
    elif node is not None:
        yield path, node, unit


def inventory(study, case):
    profiles = case.coverage["inputs"]
    origins = {}
    bindings = {}
    for profile in profiles:
        for key, _, _ in leaves(profile["settings"]):
            if key not in origins or any(key == p or key.startswith(p + "/") for p in profile["replaces"]):
                origins[key] = profile
        for param, record in profile["parameters"].items():
            for key in case.coverage["locations"].get(param, ()):
                bindings[key] = param, record

    def describe(group, settings, evidence):
        for path, value, units in leaves(settings):
            owner = origins.get(path) if group in ("model", "fields") else None
            param, record = bindings.get(path, ("", {})) if group == "model" else ("", {})
            source = record.get("evidence", owner["evidence"] if owner else evidence)
            yield dict(group=group, path=path, value=value, parameter=param, units=record.get("units", units),
                       profile=owner["name"] if owner else group, evidence=source.get("status", ""),
                       source=source.get("source", ""), conversion=source.get("conversion", ""),
                       uncertainty=source.get("uncertainty", ""))

    # Native positions, medium events and checkpoint settings are generated from these study inputs.
    yield from describe("model", {"cell_definitions": case.model.settings["cell_definitions"]}, {})
    yield from describe("fields", {"microenvironment_setup": case.model.settings["microenvironment_setup"]}, {})
    yield from describe("protocol", asdict(study.protocol), asdict(study.protocol.evidence))
    yield from describe("observation", asdict(study.observation), {})
    yield from describe("numerics", study.numerics, {})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", help="Pilot experiment YAML including #au565-gemcitabine-series")
    parser.add_argument("--arm", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study = StudySet.from_yaml(args.experiment).arm(args.arm)
    case = next(study.resolve())
    cell = case.model.settings["cell_definitions"][0]
    phenotype = cell["phenotype"]
    network = phenotype["intracellular_chemistry"]
    proteins = phenotype["protein_synthesis"]["proteins"]
    folder = args.output
    folder.mkdir(parents=True, exist_ok=False)

    def write(path, rows):
        with (folder / path).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)

    records = list(inventory(study, case))
    write("inputs.csv", records)
    reactions = network["reactions"]
    write("reactions.csv", [dict(name=r["name"], law=r.get("law", "constant"), rate=r["rate"],
                                 units=_native_unit("rate", r), reactants=json.dumps(r.get("reactants", {})),
                                 products=json.dumps(r.get("products", {})), settings=json.dumps(r))
                            for r in reactions])
    targets = {p["name"]: p for p in proteins}
    write("species.csv", [dict(name=s["name"], starting_fmol=s.get("initial_fmol", ""),
                               substrate=s.get("substrate", ""), inventory=json.dumps(s.get("inventory", {})),
                               translation=json.dumps(targets[s["name"]]) if s["name"] in targets else "")
                          for s in network["species"]])
    (folder / "coverage.json").write_text(json.dumps(case.coverage, indent=2) + "\n")
    print(f"{args.arm} {case.key} | {len(reactions)} reactions, {len(network['species'])} species, "
          f"{len(proteins)} translation targets")


if __name__ == "__main__":
    main()
