"""Small public-model fixtures and comparisons for mechanism tests."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import physicell_api as api
import pytest
from physicell import Model, Snapshot, composition
from resident_cases import ROOT, launch

CLI = ROOT / "project_gpu"
DT = 0.25


def one_voxel(cells=1, steps=1):
    model = Model.from_yaml(ROOT / "examples/metabolism/model.yaml")
    settings = model.settings
    settings["overall"].update(
        max_time=(steps - 1) * DT, dt_diffusion=DT, dt_phenotype=DT, dt_mechanics=DT
    )
    settings["save"]["full_data"]["interval"] = DT
    settings["initial"] = {
        "enabled": True, "random_per_type": 0, "defaults": {"cell_type": "hct116"},
        "cells": [{"position_um": [25 * (i - (cells - 1) / 2), 0, 0]} for i in range(cells)],
    }
    return model


def limited_resource():
    model = one_voxel(cells=2)
    # 200 x 200 x 50 cubic microns at 0.001 mM holds 2 fmol.
    model.settings["substrates"]["glucose"]["initial_condition"] = 0.001
    next(iter(model.settings["cells"].values()))["metabolism"]["uptake"] = {'glucose': {'max_rate': 12, 'half_saturation': 0.001}}
    return model


def add_product(model):
    product = deepcopy(composition.require_substrate(model, "glucose"))
    product.name = "product"
    product.initialCondition = 0
    composition.add_named(model.to_object().substrates, product)


def composed_model():
    model = limited_resource()
    add_product(model)
    cell = composition.require_cell(model, "hct116")
    cell.traits.intracellularChemistry = api.IntracellularChemistry()
    composition.extend_chemistry(model, cell, species=[api.IntracellularSpecies(name='a', initial_fmol=2)])
    composition.require_species(cell, "a", compartment="cell")
    composition.extend_chemistry(
        model, cell, species=[api.IntracellularSpecies(name='b', initial_fmol=0)],
        reactions=[api.IntracellularReaction(name='transfer', law='constant', rate=1, reactants={'a': 1}, products={'b': 1})],
    )
    composition.add_conversion(model, cell, api.Conversion(
        substrate="glucose", product="product", yield_per_uptake=1.5
    ))
    model.settings["native_names"]["species"] = {"a": "A", "b": "B"}
    return model


def explicit_model():
    model = limited_resource()
    root = model.to_object()
    substrates = root.substrates
    product = deepcopy(next(row for row in substrates if row.name == "glucose"))
    product.name = "product"
    product.initialCondition = 0
    substrates.append(product)
    phenotype = root.cells[0].traits
    phenotype.intracellularChemistry = api.IntracellularChemistry(
        species={'a': api.IntracellularSpecies(initial_fmol=2), 'b': api.IntracellularSpecies(initial_fmol=0)},
        reactions={'transfer': api.IntracellularReaction(law='constant', rate=1, reactants={'a': 1}, products={'b': 1})},
    )
    phenotype.metabolism.conversions = [
        api.Conversion(substrate="glucose", product="product", yield_per_uptake=1.5)
    ]
    model.settings["native_names"]["species"] = {"a": "A", "b": "B"}
    return model


def schema_witnesses():
    return [
        ROOT / "examples/metabolism/model.yaml",
        ROOT / "examples/glioblastoma/model.yaml",
        ROOT / "examples/immune_heterogeneity/model.yaml",
        *sorted((ROOT / "tests/fixtures/schema").glob("*.yaml")),
    ]


def lifecycle_model():
    """Remove two rows, reuse one at 0.5 min and divide the survivor at 1.25 min."""
    model = one_voxel(cells=4, steps=6)
    settings = model.settings
    definitions = settings["cells"]
    base = deepcopy(next(iter(definitions.values())))
    positions = settings["initial"]["cells"]
    for i, (name, memory, amount) in enumerate([
        ("hct116", 0.1, 1), ("transient", 0.4, 4), ("survivor", 0.9, 9), ("inserted", 0.2, 2)
    ]):
        definition = deepcopy(base)
        definition["id"] = i
        phenotype = definition
        phenotype["adaptation"] = dict(
            oxygen="oxygen", threshold=0.05, induction_time=1, recovery_time=1, initial=memory
        )
        phenotype["intracellular_chemistry"] = dict(species={'marker': {'initial_fmol': amount}})
        tuple(phenotype["metabolism"]["uptake"].values())[0]["max_rate"] = i + 1
        if name == "transient":
            phenotype["death"][0].update(
                rate=100, durations=[dict(phase=0, fixed_duration=True, duration=DT)]
            )
        if name == "survivor":
            # Both persistent values differ from their seeds at the checkpoint.
            phenotype["intracellular_chemistry"]["reactions"] = {'label': {'law': 'constant', 'products': {'marker': 1}, 'rate': 1, 'external': True}}
            # Neutral output isolates occupancy inheritance from marker production.
            phenotype["intracellular_chemistry"]["chromatin"] = {'site': {'transcription': ['label'], 'initial_accessible': 0.5, 'initial_reversible': 0.3, 'initial_persistent': 0.2, 'write_per_min': 0, 'lock_per_min': 0, 'reopen_per_min': 1, 'erase_per_min': 0, 'accessible_output': 1, 'reversible_output': 1, 'persistent_output': 1, 'maintenance': 1}}
            tuple(phenotype["metabolism"]["uptake"].values())[0]["hypoxic_uptake_factor"] = 2
            phenotype["cycle"] = dict(model="live", durations=[dict(phase=0, fixed_duration=True, duration=1.25)])
        if i:
            definition["parent"] = "hct116"
        definitions[name] = definition
        # Two removals leave stale rows for both insertion and division.
        positions[i]["cell_type"] = "transient" if i == 3 else name
    settings["insertions"] = [dict(time=0.5, cells=[dict(cell_type="inserted", position_um=[50, 0, 0])])]
    return model


def validate_flatbuffer(source, error=None):
    def prepare():
        model = Model.from_yaml(source) if isinstance(source, Path) else source
        model.validate_native()

    if error is None:
        prepare()
    else:
        with pytest.raises(ValueError, match=error):
            prepare()


def yaml_path(source, directory):
    if isinstance(source, Path):
        return source
    path = directory / "input.yaml"
    path.write_text(source.to_yaml())
    return path


def validate_yaml(source, directory, error=None):
    result = launch(CLI, "--validate", yaml_path(source, directory), timeout=30)
    message = result.stderr + result.stdout
    if error is None:
        assert result.returncode == 0, message
    else:
        assert result.returncode == 1 and error in message, message


def run_yaml(model, directory, layout="compact"):
    output = directory / "cli"
    result = launch(CLI, yaml_path(model, directory), "--run-dir", output, "--snapshots", "on",
                    "--snapshot-format", layout, "--capacity", "8", timeout=60)
    assert result.returncode == 0, result.stderr + result.stdout
    return output


def frames(directory):
    """Use the simulation clock. The final manifest can repeat the last numbered save."""
    result = {}
    for path in sorted(directory.glob("output*.json")):
        frame = Snapshot(path)
        assert frame.simulation_time not in result
        result[frame.simulation_time] = frame
    assert result
    return result


def by_id(frame, column):
    ids = frame.cell_column("ID").tolist()
    assert len(set(ids)) == frame.cell_count
    return dict(zip(ids, frame.cell_column(column).tolist(), strict=True))


def assert_column(frame, name, units, expected):
    labels = [item for item in frame.metadata["cells"]["columns"] if item["name"] == name]
    assert len(labels) == 1 and labels[0]["units"] == units, labels
    assert by_id(frame, name) == pytest.approx(expected)


def assert_same_observations(expected, actual, columns):
    assert expected.keys() == actual.keys()
    for time, reference in expected.items():
        observed = actual[time]
        np.testing.assert_array_equal(reference.fields(), observed.fields())
        for column in columns:
            assert by_id(reference, column) == by_id(observed, column), (time, column)
