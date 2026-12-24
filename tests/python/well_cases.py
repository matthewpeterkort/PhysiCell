"""Native case fixtures for restart, field and population tests."""

from physicell import InitialConditions, Model, Snapshot
from physicell.composition.sources import read_input
from physicell.study import WellStudy
from resident_cases import ROOT, launch
from resident_well import table as records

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
