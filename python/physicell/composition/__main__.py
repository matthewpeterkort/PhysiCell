"""Resolve model modules into a standalone YAML file and inspect the active chemistry."""

import argparse
from pathlib import Path

from ..study_profiles import canonical
from .model import assemble


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--capacity", required=True, type=int)
    parser.add_argument("--precision", required=True, choices=("fp32", "fp64"))
    args = parser.parse_args()
    model, report = assemble(args.manifest)
    chemistry = model.inspect_chemistry(capacity=args.capacity, precision=args.precision)
    report["chemistry"] = chemistry
    args.output.mkdir(parents=True)
    (args.output / "model.yaml").write_text(model.to_yaml(), encoding="utf-8")
    (args.output / "report.json").write_text(canonical(report), encoding="utf-8")
    for name, profile in chemistry["profiles"].items():
        print(f"{name}   {len(profile['pools'])} species   {len(profile['reactions'])} explicit reactions   "
              f"{len(profile['generated'])} generated   {profile['allocation']} allocation")
    print(f"Pool and flux storage   {chemistry['estimated_pool_bytes'] + chemistry['estimated_flux_bytes']:,} bytes")
    print(f"Chemistry output   {chemistry['chemistry_snapshot_bytes_per_cell']:,} bytes per cell per frame")
    print(f"{len(report['changes'])} replacements   {len(report['missing'])} missing   "
          f"{len(report['provisional'])} provisional inputs")


if __name__ == "__main__":
    main()
