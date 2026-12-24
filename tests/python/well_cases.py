"""Native case fixtures for restart, field and population tests."""

import csv

from physicell import InitialConditions, Model, Snapshot
from physicell.composition.sources import read_input
from physicell.study import WellStudy
from resident_cases import ROOT, launch, write_model

CATALOG = ROOT / "tests/fixtures/wells/experiment.yaml"


def experiment_path(name):
    return CATALOG.with_name(f"{CATALOG.name}#{name}")


def native_models():
    for name, record in read_input(CATALOG, whole=True)["records"].items():
        if "cell_definitions" in record or "overall" in record:
            yield experiment_path(name)


def experiment_model(name, *, positions=None):
    model = Model.from_yaml(experiment_path(name), input_root=ROOT)
    if positions is not None:
        model.configure_initial_conditions(InitialConditions(positions=positions))
    return model


def damage_response_model():
    _, exposed = WellStudy.from_yaml(ROOT / "examples/flat_well/profiles/pilot/experiment.yaml#damage").resolve()
    return exposed.model


def table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def values(frame, column):
    return frame.cell_column(column).ravel().tolist() if frame.cell_count else []


def events(directory, filename):
    path = directory / "native" / filename
    return table(path) if path.exists() else []


def frames(directory):
    native = directory / "native"
    yield Snapshot(native / "initial.json")
    for path in sorted(native.glob("output*.json")):
        yield Snapshot(path)


def _execute(source, output, *flags, capacity, timeout, executable=ROOT / "project_gpu"):
    path = source
    if isinstance(source, (Model, dict)):
        path = output.with_suffix(".yaml")
        if isinstance(source, Model):
            path.write_text(source.to_yaml())
        else:
            write_model(source, path)
    result = launch(executable, path, "--run-dir", output, "--snapshots", "on",
                    "--snapshot-format", "compact", "--capacity", str(capacity), *flags, timeout=timeout)
    assert result.returncode == 0, result.stderr + result.stdout


def simulate(source, output, *flags):
    _execute(source, output, *flags, capacity=32, timeout=120)
    return Snapshot(output / "final.json")


def run_series(source, output, *flags, timeout=120):
    _execute(source, output, *flags, capacity=8, timeout=timeout)
    return [Snapshot(path) for path in sorted(output.glob("output*.json"))]


def run_case(directory, executable, model, capacity, *, checkpoint=None, resume=None):
    directory.mkdir(parents=True)
    path = directory / "model.yaml"
    path.write_text(model.to_yaml())
    native = directory / "native"
    flags = []
    if checkpoint is not None:
        flags.extend(["--checkpoint", directory / "state.pc", "--checkpoint-interval", str(checkpoint)])
    if resume is not None:
        flags.extend(["--resume", resume])
    _execute(path, native, *flags, capacity=capacity, timeout=None, executable=executable)
    return Snapshot(native / "final.json")
