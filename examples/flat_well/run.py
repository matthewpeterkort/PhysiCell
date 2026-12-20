"""Run a synthetic flat-well assay with matched vehicle controls."""

import argparse
from pathlib import Path

from physicell import Model
from physicell.assay import FieldOfView, FlatWellAssay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--executable", type=Path, help="Use the standalone CLI instead of the Python backend")
    parser.add_argument("--gpus", type=int)
    parser.add_argument("--mechanistic", action="store_true", help="Run the chemistry and replication example")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    filename = "mechanistic.yaml" if args.mechanistic else "model.yaml"
    model = Model.from_yaml(Path(__file__).with_name(filename), input_root=root)
    if args.mechanistic:
        model.settings.pop("medium_schedule")
        model.duration = 3.75
        assay = FlatWellAssay(
            model=model,
            drug="compound",
            concentrations=(0, 0.1),
            dose_times=(0.25,),
            washout_times=(2,),
            seeds=(1,),
            sample_interval=0.25,
            fields_of_view=(FieldOfView(name="center", x=(-10, 10), y=(-10, 10)),),
            phase_bins={"G1": (4,), "S/G2": (10, 12)},
            record_material=True,
            record_lineage=True,
        )
    else:
        assay = FlatWellAssay(
            model=model,
            drug="demo_compound",
            concentrations=(0, 0.25, 1, 4),
            dose_times=(30,),
            seeds=(17, 25, 108),
            sample_interval=30,
        )
    print(assay.run(args.output_dir, executable=args.executable, gpus=args.gpus))


if __name__ == "__main__":
    main()
