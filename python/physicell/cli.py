"""Inspect, run or score well studies and matched comparisons."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from .analysis.audit import audit
from .analysis.contrasts import interaction, readouts, seed_summary
from .composition.package import split_study
from .composition.sources import input_location
from .experiments import Comparison, StudySet
from .study import WellStudy
from .study_profiles import read_input
from .study_scoring import score_study


def _arguments(argv):
    parser = argparse.ArgumentParser(prog="physicell", description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    run = actions.add_parser("run", help="Run a study, study set or matched comparison")
    validate = actions.add_parser("validate", help="Check study inputs")
    explore = actions.add_parser("explore", help="List resolved variants")
    for command in (validate, explore, run):
        command.add_argument("spec", type=Path)
        command.add_argument("--arm", action="append", help="Select a named study arm. Repeat to select several.")
        command.add_argument("--profile", type=Path, action="append", default=[], help="Append a profile to each arm")
        command.add_argument("--readout", action="append", default=[], help="Append a cell readout to each arm")
    calibrate = actions.add_parser("calibrate", help="Rank a completed study grid on one observed metric")
    calibrate.add_argument("run", type=Path)
    calibrate.add_argument("observations", type=Path)
    calibrate.add_argument("output", type=Path)
    calibrate.add_argument("--metric", required=True)
    split = actions.add_parser("split", help="Split a study into editable profiles")
    split.add_argument("study", type=Path)
    split.add_argument("--name", default="split")
    preview = actions.add_parser("preview", help="Inspect a matched comparison and memory estimates")
    preview.add_argument("spec", type=Path)
    for command in (preview, run):
        command.add_argument("--capacity", type=int, required=True)
    preview.add_argument("--precision", choices=("fp32", "fp64"), required=True)
    preview.add_argument("--details", action="store_true", help="Include the full chemistry and evidence report")
    run.add_argument("output", type=Path)
    run.add_argument("--executable", type=Path, required=True)
    run.add_argument("--backend", required=True)
    run.add_argument("--revision", required=True)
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


def _experiment(spec, arm, profile, readout, action, **options):
    if spec.is_dir():
        entries = [p for p in (spec / "experiment.yaml", spec / "study.yaml") if p.is_file()]
        if len(entries) == 1:
            spec, = entries
    doc = read_input(spec) if input_location(spec)[0].is_file() else {}
    if "arms" in doc:
        group = StudySet.from_yaml(spec)
        names = arm or group.arms
        if len(set(names)) != len(names) or set(names) - group.arms.keys():
            raise ValueError(f"Select distinct arms from {list(group.arms)}")
        target = replace(group, arms={name: group.arms[name] for name in names})
    else:
        if arm or profile or readout:
            raise ValueError("--arm, --profile and --readout require a study set")
        target = (Comparison if "study" in doc else WellStudy).from_yaml(spec)
    if action == "run":
        if isinstance(target, StudySet):
            options.update(profiles=profile, readouts=readout)
        print(target.run(**options))
        return
    if isinstance(target, StudySet):
        studies = target.studies(profiles=profile, readouts=readout)
    elif isinstance(target, Comparison):
        studies = target.studies()
    else:
        studies = [(None, target)]
    count, variants = 0, set()
    for name, study in studies:
        for case in study.resolve():
            case.model.validate()
            count += 1
            key = (name, case.variant)
            if action == "explore" and key not in variants:
                row = dict(variant=case.variant, volume_ml=case.volume_ml,
                           parameters=case.coverage["resolved"], evidence=case.coverage["status"])
                if name is not None:
                    row["arm"] = name
                print(json.dumps(row))
            variants.add(key)
    if action == "validate":
        print(f"Validated {count} model inputs across {len(variants)} variants in Python")


def main(argv=None):
    args = _arguments(argv)
    if args.action == "calibrate":
        result = score_study(args.run, args.observations, args.output, ranking_metric=args.metric)
        print(result.parent / "ranking.csv")
        return
    if args.action in ("run", "validate", "explore"):
        return _experiment(**vars(args))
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
