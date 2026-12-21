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
    example = parser.add_mutually_exclusive_group()
    example.add_argument("--mechanistic", action="store_true", help="Run the chemistry and replication example")
    example.add_argument("--checkpoint", action="store_true", help="Compare growth alone with a DNA damage pulse")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    filename = "checkpoint.yaml" if args.checkpoint else "mechanistic.yaml" if args.mechanistic else "model.yaml"
    model = Model.from_yaml(Path(__file__).with_name(filename), input_root=root)
    if args.checkpoint:
        model.settings["medium_schedule"] = [
            event for event in model.settings["medium_schedule"] if event["substrate"] != "damaging_agent"
        ]
        assay = FlatWellAssay(
            model=model,
            drug="damaging_agent",
            concentrations=(0, 0.001),
            dose_times=(60,),
            washout_times=(120,),
            seeds=(17,),
            sample_interval=10,
            record_lineage=True,
            cell_readouts=(
                "current_phase", "total_volume", "quiescent", "dna_lesions", "replication_progress",
                "chemical_pool_p53", "chemical_pool_p21", "chemical_pool_cyclin_D", "chemical_pool_p27",
                "chemical_pool_phospho_Rb", "chemical_pool_E2F", "chemical_pool_active_CDK2",
                "chemical_pool_p21_CDK2", "chemical_pool_p27_CDK2",
            ),
        )
    elif args.mechanistic:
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
