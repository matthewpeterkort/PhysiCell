"""Native case fixtures for restart, field and population tests."""

from physicell import Model, Snapshot
from resident_cases import ROOT, launch
from resident_well import table as records


def experiment_path(name):
    return ROOT / f"tests/fixtures/wells/experiment.yaml#{name}"


def experiment_model(name):
    return Model.from_yaml(experiment_path(name), input_root=ROOT)


def events(directory, filename):
    path = directory / "native" / filename
    return records(path) if path.exists() else []


def frames(directory):
    native = directory / "native"
    yield Snapshot(native / "initial.json")
    for path in sorted(native.glob("output*.json")):
        yield Snapshot(path)


def run_case(directory, executable, model, capacity, *, checkpoint=None, resume=None):
    directory.mkdir(parents=True)
    path = directory / "model.yaml"
    path.write_text(model.to_yaml())
    native = directory / "native"
    flags = ["--run-dir", native, "--snapshots", "on", "--snapshot-format", "compact", "--capacity", str(capacity)]
    if checkpoint is not None:
        flags.extend(["--checkpoint", directory / "state.pc", "--checkpoint-interval", str(checkpoint)])
    if resume is not None:
        flags.extend(["--resume", resume])
    result = launch(executable, path, *flags)
    assert result.returncode == 0, result.stderr + result.stdout
    return Snapshot(native / "final.json")
