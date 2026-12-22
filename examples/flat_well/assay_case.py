"""Run a resolved diagnostic with the installed command line and keep the exact inputs."""

from __future__ import annotations

import csv
import subprocess
from pathlib import Path

from physicell import Snapshot
from physicell.study_profiles import canonical, fingerprint

HERE = Path(__file__).resolve().parent


def records(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def events(directory, filename):
    # Native event streams are created on the first event.
    path = directory / "native" / filename
    return records(path) if path.exists() else []


def run_case(directory, executable, model, capacity, *, checkpoint=None, resume=None):
    model.validate()
    directory.mkdir(parents=True)
    path = directory / "model.yaml"
    path.write_text(model.to_yaml())
    native = directory / "native"
    args = [str(Path(executable).resolve()), str(path), "--run-dir", str(native), "--snapshots", "on",
            "--snapshot-format", "compact", "--capacity", str(capacity)]
    if checkpoint is not None:
        args.extend(["--checkpoint", str(directory / "state.pc"), "--checkpoint-interval", str(checkpoint)])
    if resume is not None:
        args.extend(["--resume", str(resume)])
    (directory / "command.json").write_text(canonical(dict(argv=args, model_sha256=fingerprint(path))))
    with (directory / "native.log").open("w") as stream:
        status = subprocess.run(args, stdout=stream, stderr=subprocess.STDOUT)
    if status.returncode:
        raise RuntimeError((directory / "native.log").read_text()[-2000:])
    return Snapshot(native / "final.json")


def frames(directory):
    native = directory / "native"
    yield Snapshot(native / "initial.json")
    for path in sorted(native.glob("output*.json")):
        yield Snapshot(path)
