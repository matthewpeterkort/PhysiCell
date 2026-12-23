"""Inspect, run or score well studies and matched comparisons."""

import argparse
import json
from pathlib import Path

from .analysis.audit import audit
from .analysis.contrasts import interaction, readouts, seed_summary
from .composition.package import split_study
from .experiments.arguments import study_parser
from .experiments.comparison import Comparison
from .study import WellStudy
from .study_profiles import read_input
from .study_scoring import score_study


def _arguments(argv):
    parser = argparse.ArgumentParser(prog="physicell", description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("validate", "explore"):
        command = actions.add_parser(name, help="Check study inputs" if name == "validate" else "List resolved variants")
        command.add_argument("spec", type=Path)
    calibrate = actions.add_parser("calibrate", help="Rank a completed study grid on one observed metric")
    calibrate.add_argument("run", type=Path)
    calibrate.add_argument("observations", type=Path)
    calibrate.add_argument("output", type=Path)
    calibrate.add_argument("--metric", required=True)
    split = actions.add_parser("split", help="Split a study into editable profiles")
    split.add_argument("study", type=Path)
    split.add_argument("--name", default="split")
    preview = actions.add_parser("preview", help="Inspect a matched comparison and memory estimates")
    run = actions.add_parser("run", help="Run a study directory, study file or comparison")
    for command in (preview, run):
        command.add_argument("spec", type=Path)
        command.add_argument("--capacity", type=int, required=True)
    preview.add_argument("--precision", choices=("fp32", "fp64"), required=True)
    preview.add_argument("--details", action="store_true", help="Include the full chemistry and evidence report")
    study_parser(__doc__, parser=run)
    run.add_argument("--temporary-snapshots", type=Path)
    run.add_argument("--checkpoint-interval", type=float)
    run.add_argument("--diagnostic", action="store_true")
    audit_parser = actions.add_parser("audit", help="Verify a saved manifest")
    audit_parser.add_argument("manifest", type=Path)
    audit_parser.add_argument("--case-index", type=int)
    report = actions.add_parser("read", help="Read saved measurements and contrasts")
    report.add_argument("manifest", type=Path)
    report.add_argument("--time-min", required=True, type=float)
    report.add_argument("--quantity", action="append", default=[])
    report.add_argument("--compartment", default="intracellular")
    report.add_argument("--metric", help="Column to summarize or use for an interaction")
    report.add_argument("--interaction", nargs=3, metavar=("FIRST", "SECOND", "BOTH"))
    report.add_argument("--summary", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = _arguments(argv)
    if args.action == "calibrate":
        result = score_study(args.run, args.observations, args.output, ranking_metric=args.metric)
        print(result.parent / "ranking.csv")
        return
    if args.action == "run":
        path = args.spec
        target = Comparison if path.is_file() and "study" in read_input(path) else WellStudy
        options = {k: v for k, v in vars(args).items() if k not in ("action", "spec")}
        print(target.from_yaml(path).run(**options))
        return
    if args.action in ("validate", "explore"):
        count, variants = 0, set()
        for case in WellStudy.from_yaml(args.spec).resolve():
            case.model.validate()
            count += 1
            if args.action == "explore" and case.variant not in variants:
                print(json.dumps(dict(variant=case.variant, volume_ml=case.volume_ml,
                                      parameters=case.coverage["resolved"], evidence=case.coverage["status"])))
            variants.add(case.variant)
        if args.action == "validate":
            print(f"Validated {count} model inputs across {len(variants)} variants in Python")
        return
    if args.action == "split":
        print(split_study(args.study, name=args.name))
        return
    if args.action == "audit":
        rows = audit(args.manifest, case_index=args.case_index)
    elif args.action == "read":
        if (args.summary or args.interaction) and not args.metric:
            raise SystemExit("Supply --metric with --interaction or --summary")
        rows = readouts(args.manifest, time_min=args.time_min, quantities=args.quantity,
                        compartment=args.compartment)
        if args.interaction:
            first, second, both = args.interaction
            rows = interaction(rows, metric=args.metric, first=first, second=second, both=both)
        if args.summary:
            rows = seed_summary(rows, metric="interaction" if args.interaction else args.metric)
    else:
        comparison = Comparison.from_yaml(args.spec)
        rows = comparison.preview(capacity=args.capacity, precision=args.precision)
    for row in rows:
        if args.action == "preview" and not args.details:
            info = row["chemistry"]
            size = info["estimated_pool_bytes"] + info["estimated_flux_bytes"]
            print(f"{row['case']}  {row['path']}  {size:,} pool and flux bytes  "
                  f"{info['chemistry_snapshot_bytes_per_cell']} chemistry bytes/cell/frame  "
                  f"{len(row['missing'])} missing  {len(row['provisional'])} provisional")
            for change in row["changes"]:
                print(f"  {change['path']}  {change['before']} -> {change['after']}")
        else:
            print(json.dumps(row, allow_nan=False))
