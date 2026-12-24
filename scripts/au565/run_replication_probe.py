"""Run one frozen AU565 model and extract field and lineage observations.

The model is an explicit input, so a synthetic intervention can be compared
against its exact baseline without changing the study configuration. The
saved reference manifest fixes the observation policy used for the comparison.
"""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from physicell import Model
from physicell.assay import _assay_frames
from physicell.experiments import StudySet
from physicell.runner import _read_result
from physicell.study_profiles import fingerprint
from physicell.well_observations import observe_well, write_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--reference-study", type=Path, required=True)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capacity", type=int, required=True)
    args = parser.parse_args()
    study = StudySet.from_yaml(args.study).arm(args.arm)
    reference = json.loads(args.reference_study.read_text())
    observation = json.loads(json.dumps(asdict(study.observation)))
    if observation != reference["observation"]:
        raise ValueError("Observation policy differs from the saved reference")
    protocol = json.loads(json.dumps(asdict(study.protocol)))
    for key in protocol.keys() - {"wells", "replicate_inputs"}:
        if protocol[key] != reference["protocol"].get(key):
            raise ValueError(f"Protocol {key} differs from the saved reference")
    if fingerprint(args.executable) != reference["binary_sha256"]:
        raise ValueError("Simulator differs from the saved reference")
    case = next(study.resolve())
    if case.key != reference["cases"][0]["path"]:
        raise ValueError("Case differs from the saved reference")
    if json.loads(json.dumps(asdict(case.well))) not in reference["protocol"]["wells"]:
        raise ValueError("Well differs from the saved reference")
    case = replace(case, model=Model.from_yaml(args.model))
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.model, args.output / "model.yaml")
    (args.output / "native").mkdir()
    with tempfile.TemporaryDirectory(dir=args.scratch, prefix="au565-replication-") as temporary:
        native = Path(temporary) / "native"
        command = [str(args.executable.resolve()), str(args.model.resolve()), "--run-dir", str(native),
                   "--snapshots", "on", "--snapshot-format", "compact", "--capacity", str(args.capacity)]
        with (args.output / "native.log").open("w") as log:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
        result = _read_result(native, None)
        for path in native.glob("*.csv"):
            shutil.copyfile(path, args.output / "native" / path.name)
        dt = float(case.model.settings["overall"]["dt_diffusion"])
        frames = _assay_frames(result.snapshots, dt, round(study.observation.interval_min / dt),
                               round(study.protocol.end_min / dt))
        rows = observe_well(study, case, args.output, frames)
        columns = list(dict.fromkeys(key for row in rows for key in row))
        write_rows(args.output / "predictions.csv", rows, columns=columns)
        metadata = {"model_sha256": fingerprint(args.model), "binary_sha256": fingerprint(args.executable),
                    "reference_study_sha256": fingerprint(args.reference_study), "case": case.key,
                    "capacity": args.capacity, "simulation_wall_seconds": result.simulation_wall_seconds,
                    "output_sha256": {p.name: fingerprint(p) for p in sorted(args.output.glob("*.csv"))}}
        (args.output / "probe.json").write_text(json.dumps(metadata, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
