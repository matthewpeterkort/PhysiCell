"""Generate deterministic, synthetic native inputs for GPU scaling checks."""

import argparse
import csv
from pathlib import Path

import yaml
from physicell import Model
from physicell.study_profiles import read_input
from well_cases import experiment_path

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
RECIPE = experiment_path("workload")
CASES = ("chain", "active", "shared", "mixed", "mechanics", "off")


def network(case, count, recipe, *, seed_last=False):
    if count < 1:
        raise ValueError("A workload needs at least one reaction")
    chain = case == "chain"
    shared = case == "shared"
    sources = 1 if shared else count
    species, reactions = [], []
    for i in range(sources):
        funded = not chain or i == (count - 1 if seed_last else 0)
        species.append(dict(name=f"input{i}", inventory={"tracer": 1},
                            initial_fmol=recipe["initial_fmol"] if funded else 0))
    for i in range(count):
        source = "input0" if shared else f"input{i}"
        if chain and i + 1 < count:
            target = f"input{i + 1}"
        else:
            target = f"output{i}"
            species.append(dict(name=target, inventory={"tracer": 1}, initial_fmol=0))
        reaction = dict(name=f"step{i}", law="first_order", driver=source,
                        rate=recipe["shared_rate_per_min" if shared else "rate_per_min"],
                        reactants={source: 1}, products={target: 1})
        if not chain:
            reaction["regulators"] = [dict(recipe["contact" if case == "mechanics" else "signal"])]
        reactions.append(reaction)
    return dict(species=species, reactions=reactions)


def profile_network(case, count, cfg, prefix):
    chemistry = network(case, count, cfg)
    for pool in chemistry["species"]:
        pool["name"] = prefix + pool["name"]
    for reaction in chemistry["reactions"]:
        reaction["driver"] = prefix + reaction["driver"]
        for role in ("reactants", "products"):
            reaction[role] = {prefix + k: v for k, v in reaction[role].items()}
        for regulator in reaction.get("regulators", ()):
            if regulator["source"] == "species":
                regulator["name"] = prefix + regulator["name"]
    return chemistry


def generate(directory, case, count, *, large_cells=1, seed_last=False, recipe=RECIPE, profiles=1, private=False):
    cfg = read_input(recipe)
    settings = yaml.safe_load((FIXTURES / "growing/model.yaml").read_text())
    side = cfg["side"]
    if case not in CASES or not 0 <= large_cells <= side**2 or (seed_last and case != "chain"):
        raise ValueError("Invalid case, large cell count or chain control")
    if profiles < 1 or profiles > side**2 or ((profiles > 1 or private) and case not in ("active", "mechanics")):
        raise ValueError("Choose active or mechanics for multiple profiles with at least one cell each")
    directory.mkdir(parents=True, exist_ok=True)
    positions = directory.resolve() / "cells.csv"
    settings["initial_conditions"]["cell_positions"] = dict(enabled=True, filename=str(positions))
    settings["overall"]["max_time"] = cfg["duration_min"]
    settings["save"]["full_data"]["interval"] = cfg["sample_min"]
    extent = side * cfg["spacing_um"]
    settings["domain"].update(use_2D=True, x_min=-extent, y_min=-extent, x_max=extent, y_max=extent)
    definitions = settings["cell_definitions"]
    cell = definitions[0]
    phenotype = cell["phenotype"]
    if case == "mechanics":
        phenotype["cycle"]["phase_transition_rates"][0].update(
            fixed_duration=True, value=1 / cfg["division_min"])
        phenotype["motility"]["options"].update(enabled=True, use_2D=True)
    if case == "mixed":
        phenotype["intracellular_chemistry"] = network("active", 1, cfg)
        definitions.append(dict(name="large", ID=1, parent_type=cell["name"],
                                phenotype=dict(intracellular_chemistry=network("active", count, cfg))))
    elif case != "off":
        phenotype["intracellular_chemistry"] = network(case, count, cfg, seed_last=seed_last)
    for profile in range(1, profiles):
        name = f"type{profile}"
        chemistry = profile_network(case, count, cfg, name + "_" if private else "")
        definitions.append(dict(name=name, ID=profile, parent_type=cell["name"],
                                phenotype=dict(intracellular_chemistry=chemistry)))
    with positions.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("x", "y", "z", "type"))
        for i in range(side**2):
            x, y = (v - (side - 1) / 2 for v in divmod(i, side))
            label = "large" if case == "mixed" and i < large_cells else definitions[i % profiles]["name"]
            writer.writerow((x * cfg["spacing_um"], y * cfg["spacing_um"], 0, label))
    model = Model(settings=settings)
    model.validate()
    path = directory / "model.yaml"
    path.write_text(model.to_yaml())
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--reactions", type=int, required=True)
    parser.add_argument("--large-cells", type=int, default=1)
    parser.add_argument("--profiles", type=int, default=1)
    parser.add_argument("--private", action="store_true", help="Give each additional profile its own pool names")
    parser.add_argument("--seed-last", action="store_true")
    parser.add_argument("--recipe", type=Path, default=RECIPE)
    args = parser.parse_args()
    print(generate(args.directory, args.case, args.reactions, large_cells=args.large_cells,
                   seed_last=args.seed_last, recipe=args.recipe, profiles=args.profiles, private=args.private))
