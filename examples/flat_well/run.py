"""Run a synthetic flat-well assay with matched vehicle controls."""

import argparse
from pathlib import Path

from physicell import Model
from physicell.assay import FieldOfView, FlatWellAssay
from physicell.study_profiles import read_input


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--executable", type=Path, help="Use the standalone CLI instead of the Python backend")
    parser.add_argument("--gpus", type=int)
    here = Path(__file__).resolve().parent
    assays = read_input(here / "profiles/components/assays.yaml")
    example = parser.add_mutually_exclusive_group()
    for name in assays:
        example.add_argument("--" + name, dest="assay", action="store_const", const=name)
    args = parser.parse_args()
    spec = assays[args.assay or "demo"]
    model = Model.from_yaml(here / spec.pop("model"), input_root=here.parents[1])
    if spec.pop("replace_drug_schedule", False):
        schedule = model.settings["medium_schedule"]
        if retained := [event for event in schedule if event["substrate"] != spec["drug"]]:
            model.settings["medium_schedule"] = retained
        else:
            del model.settings["medium_schedule"]
    if "duration_min" in spec:
        model.duration = spec.pop("duration_min")
    fields = tuple(FieldOfView.read(f) for f in spec.pop("fields_of_view", ()))
    assay = FlatWellAssay(model=model, fields_of_view=fields, **spec)
    print(assay.run(args.output_dir, executable=args.executable, gpus=args.gpus))


if __name__ == "__main__":
    main()
