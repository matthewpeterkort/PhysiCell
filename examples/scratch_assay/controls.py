"""Write matched no-motility and no-division controls for the scratch model."""

import argparse
from copy import deepcopy
from pathlib import Path

import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path(__file__).with_name("model.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model = yaml.safe_load(args.model.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    for name in ("no-motility", "no-division"):
        control = deepcopy(model)
        phenotype = control["cell_definitions"][0]["phenotype"]
        if name == "no-motility":
            phenotype["motility"]["speed"] = 0
        else:
            phenotype["cycle"]["phase_transition_rates"][0]["value"] = 0
        (args.output / f"{name}.yaml").write_text(yaml.safe_dump(control, sort_keys=False))


if __name__ == "__main__":
    main()
