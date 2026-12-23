"""Inspect, run or rescore a matched well comparison."""

import argparse
import json
from pathlib import Path

from ..analysis.audit import audit
from ..analysis.contrasts import interaction, readouts, seed_summary
from ..composition.package import split_study
from .comparison import Comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    split = actions.add_parser("split")
    split.add_argument("study", type=Path)
    split.add_argument("--name", default="split")
    preview = actions.add_parser("preview")
    run = actions.add_parser("run")
    for command in (preview, run):
        command.add_argument("spec", type=Path)
        command.add_argument("--capacity", type=int, required=True)
    preview.add_argument("--precision", choices=("fp32", "fp64"), required=True)
    preview.add_argument("--details", action="store_true", help="Include the full chemistry and evidence report")
    run.add_argument("output", type=Path)
    run.add_argument("--temporary-snapshots", type=Path)
    run.add_argument("--checkpoint-interval", type=float)
    run.add_argument("--executable", required=True, type=Path)
    run.add_argument("--backend", required=True)
    run.add_argument("--revision", required=True)
    run.add_argument("--diagnostic", action="store_true")
    audit_parser = actions.add_parser("audit")
    audit_parser.add_argument("manifest", type=Path)
    audit_parser.add_argument("--case-index", type=int)
    report = actions.add_parser("read")
    report.add_argument("manifest", type=Path)
    report.add_argument("--time-min", required=True, type=float)
    report.add_argument("--quantity", action="append", default=[])
    report.add_argument("--compartment", default="intracellular")
    report.add_argument("--metric", help="Column to summarize or use for an interaction")
    report.add_argument("--interaction", nargs=3, metavar=("FIRST", "SECOND", "BOTH"))
    report.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.action == "split":
        print(split_study(args.study, name=args.name))
        return
    if args.action == "audit":
        rows = audit(args.manifest, case_index=args.case_index)
    elif args.action == "read":
        if (args.summary or args.interaction) and not args.metric:
            parser.error("Supply --metric with --interaction or --summary")
        rows = readouts(args.manifest, time_min=args.time_min, quantities=args.quantity,
                        compartment=args.compartment)
        if args.interaction:
            first, second, both = args.interaction
            rows = interaction(rows, metric=args.metric, first=first, second=second, both=both)
        if args.summary:
            rows = seed_summary(rows, metric="interaction" if args.interaction else args.metric)
    else:
        comparison = Comparison.from_yaml(args.spec)
        if args.action == "run":
            print(comparison.run(args.output, executable=args.executable, capacity=args.capacity,
                                 backend=args.backend, revision=args.revision, diagnostic=args.diagnostic,
                                 checkpoint_interval=args.checkpoint_interval,
                                 temporary_snapshots=args.temporary_snapshots))
            return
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


if __name__ == "__main__":
    main()
