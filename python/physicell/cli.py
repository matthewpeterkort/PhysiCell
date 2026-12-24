"""Inspect, run or score well studies and matched comparisons."""

import argparse
import json
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path

import yaml

from .analysis.audit import audit
from .analysis.contrasts import interaction, readouts, seed_summary
from .composition.model import assemble
from .composition.package import split_study
from .composition.sources import input_location
from .config_schema import validate_config
from .experiments import Comparison, StudySet
from .model import Model
from .plating import plate_input
from .study import WellStudy
from .study_profiles import Profile, read_input
from .study_scoring import score_study


def _arguments(argv):
    parser = argparse.ArgumentParser(prog="physicell", description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    run = actions.add_parser("run", help="Run a study, study set or matched comparison")
    validate = actions.add_parser("validate", help="Check study inputs")
    validate.add_argument("--all-records", action="store_true", help="Check every named record in the YAML file")
    validate.add_argument("--executable", type=Path, help="Also validate each resolved model with this native executable")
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


def _run_native_validation(executable, path, case):
    result = subprocess.run([executable, "--validate", path], capture_output=True, text=True)
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise ValueError(f"Native validation failed for {case}: {detail or f'exit code {result.returncode}'}")


def _validate_native(executable, model, case):
    with tempfile.TemporaryDirectory(prefix="physicell-validate-") as directory:
        path = Path(directory) / "model.yaml"
        path.write_text(model.to_yaml(), encoding="utf-8")
        _run_native_validation(executable, path, case)

def _experiment(spec, arm, profile, readout, action, *, quiet=False, native_executable=None, **options):
    layers = "Python and native host setup" if native_executable is not None else "Python"
    if spec.is_dir():
        entries = [p for p in (spec / "experiment.yaml", spec / "study.yaml") if p.is_file()]
        if len(entries) == 1:
            spec, = entries
    doc = read_input(spec) if input_location(spec)[0].is_file() else {}
    native_keys = {"domain", "overall", "microenvironment_setup", "cell_definitions"}
    if action == "validate" and native_keys & doc.keys() and "schema_version" not in doc:
        if arm or profile or readout:
            raise ValueError("Use --arm, --profile or --readout with a study set")
        model = Model.from_yaml(spec)
        validate_config(model.settings, "model", "completeModel", source=str(spec))
        if native_executable is not None:
            _run_native_validation(native_executable, spec.resolve(), spec)
        if not quiet:
            print(f"Validated the model in {layers}")
        return 1
    if action == "validate" and "profiles" in doc:
        if arm or profile or readout:
            raise ValueError("Use --arm, --profile or --readout with a study set")
        model, _ = assemble(spec)
        validate_config(model.settings, "model", "completeModel", source=str(spec))
        if native_executable is not None:
            _validate_native(native_executable, model, spec)
        if not quiet:
            print(f"Validated the composed model in {layers}")
        return 1
    if action == "validate" and {"name", "settings", "evidence"} <= doc.keys():
        Profile.from_yaml(spec)
        if not quiet:
            print("Validated the mechanism profile")
        return 0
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
        try:
            for case in study.resolve():
                if action == "validate":
                    validate_config(case.model.settings, "model", "completeModel", source=case.key)
                if native_executable is not None:
                    _validate_native(native_executable, case.model, case.key)
                else:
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
        except (ValueError, TypeError, KeyError, OSError) as error:
            context = f"{spec} arm {name!r}" if name is not None else str(spec)
            raise ValueError(f"{context}: {error}") from error
    if action == "validate" and not quiet:
        print(f"Validated {count} model inputs across {len(variants)} variants in {layers}")
    return count


def _validate_records(spec, native_executable=None):
    doc = read_input(spec, whole=True)
    records = doc.get("records", {})
    plates = doc.get("plates", {})
    if not isinstance(records, dict) or not isinstance(plates, dict):
        raise ValueError("records and plates must be mappings")
    default = doc.get("default_record")
    if default is not None:
        validate_config({**doc, "records": {}, "plates": {}}, "experiment", "library", source=str(spec))
        if default not in records:
            raise ValueError(f"default_record {default!r} must name an entry in records")
    targets = [(f"{spec}#{name}", record) for name, record in records.items()]
    if default is None:
        targets.insert(0, (spec, doc))
    errors = []
    cases = 0
    for name in plates:
        try:
            plate_input({"plate": name}, plates)
        except ValueError as error:
            errors.append(f"{spec}: {error}")
    for source, record in targets:
        try:
            if not isinstance(record, dict):
                raise ValueError("A named record must be a mapping")
            if "name" in record and not {"protocol", "study", "profiles"} & record.keys():
                Profile.from_yaml(source)
            else:
                cases += _experiment(Path(source), None, (), (), "validate", quiet=True,
                                     native_executable=native_executable)
        except (KeyError, TypeError, ValueError, OSError, yaml.YAMLError) as error:
            message = str(error)
            errors.append(message if message.startswith(str(source)) else f"{source}: {message}")
    if errors:
        raise ValueError("\n".join(errors))
    layers = "Python and native host setup" if native_executable is not None else "Python"
    print(f"Validated {len(targets)} records, {len(plates)} named plates and {cases} model inputs in {layers}")


def main(argv=None):
    args = _arguments(argv)
    if args.action == "calibrate":
        result = score_study(args.run, args.observations, args.output, ranking_metric=args.metric)
        print(result.parent / "ranking.csv")
        return
    if args.action in ("run", "validate", "explore"):
        options = vars(args).copy()
        all_records = options.pop("all_records", False)
        try:
            if args.action == "validate":
                executable = options.pop("executable")
                if executable is not None:
                    options["native_executable"] = executable.resolve(strict=True)
            if all_records:
                if args.arm or args.profile or args.readout:
                    raise ValueError("--all-records validates the full file and takes no arm, profile or readout selectors")
                return _validate_records(args.spec, options.get("native_executable"))
            _experiment(**options)
        except (KeyError, TypeError, ValueError, OSError, yaml.YAMLError) as error:
            message = str(error)
            raise SystemExit(message if message.startswith(str(args.spec)) else f"{args.spec}: {message}") from None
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
