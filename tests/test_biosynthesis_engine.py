"""Typed Python/YAML and native biosynthesis allocation checks."""

from copy import deepcopy

import numpy as np
import pytest
from physicell import (
    BiomassStoichiometry,
    Biosynthesis,
    MaintenanceDemand,
    Metabolism,
    MichaelisMenten,
    Model,
    Snapshot,
)
from resident_cases import ROOT, launch, read_model, write_model

from examples.metabolism.biosynthesis import BiomassStoichiometry as RefStoichiometry
from examples.metabolism.biosynthesis import BiosynthesisModel as RefModel
from examples.metabolism.biosynthesis import MaintenanceDemand as RefMaintenance
from examples.metabolism.biosynthesis import (
    allocate_biomass,
    budget_residuals,
)

EXAMPLE = ROOT / "examples/metabolism/model.yaml"


def typed_biosynthesis(requested=1.0, maintenance_rate=0.1):
    return Biosynthesis(
        stoichiometry=[BiomassStoichiometry(substrate="glucose", coefficient=1.0),
                       BiomassStoichiometry(substrate="glutamine", coefficient=0.5)],
        maintenance=[MaintenanceDemand(substrate="glucose", rate=maintenance_rate)],
        requested_biomass_rate=requested,
    )


def test_typed_biosynthesis_round_trip_and_validation(tmp_path):
    uptake = [MichaelisMenten(substrate="glucose", max_rate=4.272, half_saturation=0.092),
              MichaelisMenten(substrate="glutamine", max_rate=2.56, half_saturation=2.0)]
    synthesis = typed_biosynthesis()
    model = Model.from_yaml(EXAMPLE)
    tumor = model.get_cell_type("HCT116")
    tumor.configure(metabolism=Metabolism(uptake=uptake, biosynthesis=synthesis))
    path = tmp_path / "biosynthesis.yaml"
    path.write_text(model.to_yaml())
    loaded = Model.from_yaml(path).get_cell_type("HCT116").phenotype.metabolism
    assert loaded.biosynthesis == synthesis
    assert loaded.biosynthesis.stoichiometry[1].coefficient == 0.5
    assert loaded.biosynthesis.maintenance[0].rate == 0.1
    with pytest.raises(TypeError, match="Biosynthesis"):
        Metabolism(uptake=uptake, biosynthesis={})
    with pytest.raises(ValueError, match="requires uptake"):
        Metabolism(uptake=uptake[:1], biosynthesis=synthesis)
    with pytest.raises(ValueError, match="at least one"):
        Biosynthesis(stoichiometry=[], maintenance=[], requested_biomass_rate=1)
    duplicate = BiomassStoichiometry(substrate="glucose", coefficient=1)
    with pytest.raises(ValueError, match="unique"):
        Biosynthesis(stoichiometry=[duplicate, duplicate], maintenance=[], requested_biomass_rate=1)
    with pytest.raises(ValueError, match="unique"):
        Biosynthesis(stoichiometry=[duplicate],
                     maintenance=[MaintenanceDemand(substrate="glucose", rate=0.1),
                                  MaintenanceDemand(substrate="glucose", rate=0.2)],
                     requested_biomass_rate=1)
    with pytest.raises(ValueError, match="coefficient"):
        BiomassStoichiometry(substrate="glucose", coefficient=0)
    with pytest.raises(ValueError, match="rate"):
        MaintenanceDemand(substrate="glucose", rate=-1)
    with pytest.raises(ValueError, match="requested_biomass_rate"):
        Biosynthesis(stoichiometry=[duplicate], maintenance=[], requested_biomass_rate=-1)


def biosynthesis_model(requested=1.0, maintenance_rate=0.1, glutamine_initial=2.0):
    model = read_model(EXAMPLE)
    model["overall"].update(max_time=0.25, dt_diffusion=0.25, dt_phenotype=0.25, dt_mechanics=0.25)
    model["save"]["full_data"]["interval"] = 0.25
    fields = model["microenvironment_setup"]["substrates"]
    fields.append(dict(fields[0], name="glutamine", initial_condition=glutamine_initial))
    cell = model["cell_definitions"][0]
    cell["custom_data"] = {"response": {"value": 0}}
    cell["phenotype"]["metabolism"] = {
        "uptake": [
            {"substrate": "glucose", "max_rate": 4.272, "half_saturation": 0.092},
            {"substrate": "glutamine", "max_rate": 2.56, "half_saturation": 2.0},
        ],
        "biosynthesis": {
            "stoichiometry": [
                {"substrate": "glucose", "coefficient": 1.0},
                {"substrate": "glutamine", "coefficient": 0.5},
            ],
            "maintenance": [{"substrate": "glucose", "rate": maintenance_rate}],
            "requested_biomass_rate": requested,
        },
    }
    return model


def simulate(model, root, *flags, rules=None):
    root.mkdir()
    if rules:
        (root / "rules.csv").write_text(rules)
        model["cell_rules"] = [{"enabled": True, "folder": str(root), "filename": "rules.csv"}]
    path = root / "model.yaml"
    write_model(model, path)
    frames = root / "frames"
    result = launch(ROOT / "project_gpu", path, "--run-dir", frames,
                    "--snapshots", "on", "--snapshot-format", "compact", *flags, timeout=120)
    assert result.returncode == 0, result.stderr + result.stdout
    return Snapshot(frames / "final.json")


def seed_cells(model, directory, cells):
    directory.mkdir(exist_ok=True)
    (directory / "cells.csv").write_text("x,y,z,type\n" + "\n".join(cells) + "\n")
    model["initial_conditions"] = {"cell_positions": {
        "enabled": True, "type": "csv", "folder": str(directory), "filename": "cells.csv"
    }}
    model["user_parameters"]["number_of_cells"]["value"] = 0


def reference_allocation(glucose, glutamine, requested=1.0, maintenance_rate=0.1):
    model = RefModel(
        stoichiometry=[RefStoichiometry(substrate="glucose", coefficient=1.0),
                       RefStoichiometry(substrate="glutamine", coefficient=0.5)],
        maintenance=[RefMaintenance(substrate="glucose", rate=maintenance_rate)],
        requested_biomass_rate=requested,
    )
    return allocate_biomass(model, {"glucose": glucose, "glutamine": glutamine})


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for biosynthesis run")
def test_native_biosynthesis_outputs_match_reference_budget_and_rule(tmp_path):
    final = simulate(biosynthesis_model(requested=1.0), tmp_path / "run", rules=(
        "HCT116,biomass production,increases,custom:response,2,1,1,0\n"))
    initial = Snapshot(tmp_path / "run/frames/initial.json")
    for name in ("biomass_produced", "biomass_maintenance_satisfied", "biomass_maintenance_shortfall"):
        assert np.array_equal(initial.cell_column(name), [0.0])
    glucose = float(final.cell_column("metabolic_uptake_glucose")[0])
    glutamine = float(final.cell_column("metabolic_uptake_glutamine")[0])
    expected = reference_allocation(glucose, glutamine, requested=1.0)
    assert max(map(abs, budget_residuals(expected).values())) < 1e-12
    biomass = float(final.cell_column("biomass_produced")[0])
    assert biomass == pytest.approx(expected.biomass_produced, abs=1e-5)
    assert float(final.cell_column("biomass_maintenance_satisfied")[0]) == pytest.approx(1.0)
    assert float(final.cell_column("biomass_maintenance_shortfall")[0]) == pytest.approx(0.0, abs=1e-6)
    assert biomass == pytest.approx(1.0, abs=1e-5)
    assert float(final.cell_column("response")[0]) == pytest.approx(2 * biomass / (1 + biomass), rel=1e-4)


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for biosynthesis run")
def test_native_biosynthesis_actual_limiting_substrate_and_shortfall(tmp_path):
    limited = simulate(biosynthesis_model(requested=3.0), tmp_path / "limited")
    glucose = float(limited.cell_column("metabolic_uptake_glucose")[0])
    glutamine = float(limited.cell_column("metabolic_uptake_glutamine")[0])
    expected = reference_allocation(glucose, glutamine, requested=3.0)
    assert expected.limiting_substrates == ("glutamine",)
    assert float(limited.cell_column("biomass_produced")[0]) == pytest.approx(
        expected.biomass_produced, abs=1e-5)
    assert 0 < float(limited.cell_column("biomass_produced")[0]) < 3.0
    assert float(limited.cell_column("biomass_maintenance_satisfied")[0]) == pytest.approx(1.0)

    short = simulate(biosynthesis_model(requested=1.0, maintenance_rate=5.0), tmp_path / "short")
    glucose = float(short.cell_column("metabolic_uptake_glucose")[0])
    glutamine = float(short.cell_column("metabolic_uptake_glutamine")[0])
    expected = reference_allocation(glucose, glutamine, requested=1.0, maintenance_rate=5.0)
    assert not expected.maintenance_satisfied
    assert float(short.cell_column("biomass_produced")[0]) == pytest.approx(0.0, abs=1e-6)
    assert float(short.cell_column("biomass_maintenance_satisfied")[0]) == pytest.approx(0.0)
    assert float(short.cell_column("biomass_maintenance_shortfall")[0]) == pytest.approx(
        sum(expected.maintenance_shortfall.values()), abs=1e-4)


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for biosynthesis run")
def test_native_biosynthesis_lifecycle_and_restart(tmp_path):
    model = biosynthesis_model(requested=1.0)
    model["overall"].update(max_time=0, dt_phenotype=0.25)
    model["cell_definitions"][0]["phenotype"]["cycle"] = {
        "code": 5, "phase_transition_rates": [
            {"start_index": 0, "end_index": 0, "fixed_duration": False, "value": 100}]}
    divided = simulate(model, tmp_path / "division", "--capacity", "4")
    assert divided.cell_count == 2
    ids = dict(zip(divided.cell_column("ID").tolist(), divided.cell_column("biomass_produced").tolist()))
    assert ids[0] > 0
    assert ids[1] == 0

    model = biosynthesis_model(requested=1.0)
    model["overall"].update(max_time=0, dt_phenotype=0.25)
    source = model["cell_definitions"][0]
    target = dict(deepcopy(source), ID=1, name="converted")
    model["cell_definitions"].append(target)
    source["phenotype"]["cell_transformations"] = {
        "transformation_rates": [{"name": "converted", "value": 100}]}
    seed_cells(model, tmp_path / "cells", ["0,0,0,HCT116"])
    changed = simulate(model, tmp_path / "type")
    assert changed.cell_column("cell_type").tolist() == [1]
    assert float(changed.cell_column("biomass_produced")[0]) == pytest.approx(0.0, abs=1e-6)

    original_dir = tmp_path / "original"
    resumed_dir = tmp_path / "resumed"
    checkpoint = tmp_path / "state.pc"
    original = simulate(biosynthesis_model(requested=3.0), original_dir,
                        "--checkpoint", checkpoint, "--checkpoint-interval", "0.1")
    resumed = simulate(biosynthesis_model(requested=3.0), resumed_dir, "--resume", checkpoint)
    np.testing.assert_array_equal(original.cell_column("biomass_produced"),
                                  resumed.cell_column("biomass_produced"))
    np.testing.assert_array_equal(original.fields(), resumed.fields())


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for biosynthesis run")
def test_native_biosynthesis_feature_off_and_rule_validation(tmp_path):
    enabled = simulate(biosynthesis_model(requested=1.0), tmp_path / "enabled")
    model = biosynthesis_model(requested=1.0)
    model["cell_definitions"][0]["phenotype"]["metabolism"].pop("biosynthesis")
    plain = simulate(model, tmp_path / "off")
    assert not any(item["name"] in {"biomass_produced", "biomass_maintenance_satisfied",
                                    "biomass_maintenance_shortfall"}
                   for item in plain.metadata["cells"]["columns"])
    for name in ("glucose", "oxygen", "glutamine"):
        np.testing.assert_array_equal(enabled.substrate(name), plain.substrate(name))
    for name in ("metabolic_uptake_glucose", "metabolic_uptake_glutamine"):
        np.testing.assert_array_equal(enabled.cell_column(name), plain.cell_column(name))
    with pytest.raises(AssertionError, match="No biosynthesis configured"):
        simulate(model, tmp_path / "bad-rule",
                 rules="HCT116,biomass production,increases,custom:response,2,1,1,0\n")


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for biosynthesis run")
def test_native_biosynthesis_relocate_preserves_survivor_output(tmp_path):
    model = biosynthesis_model(requested=1.0)
    model["overall"].update(max_time=0, dt_phenotype=0.25, dt_mechanics=0.25)
    model["domain"].update(x_min=0, x_max=20, y_min=-5, y_max=5, z_min=-5, z_max=5,
                           dx=10, dy=10, dz=10, use_2D=True)
    base = model["cell_definitions"][0]
    idle = dict(deepcopy(base), ID=1, name="idle")
    model["cell_definitions"].append(idle)
    idle["phenotype"]["metabolism"]["biosynthesis"]["requested_biomass_rate"] = 2.0
    base["phenotype"]["cell_interactions"] = {
        "live_phagocytosis_rates": [{"name": "idle", "value": 100}]}
    # Idle is slot 0 and the surviving eater is the slot-1 tail.
    seed_cells(model, tmp_path / "cells", ["5,0,0,idle", "15,0,0,HCT116"])
    final = simulate(model, tmp_path / "run", "--capacity", "8")
    assert final.cell_count == 1
    assert final.cell_column("ID").tolist() == [1]
    assert float(final.cell_column("biomass_produced")[0]) == pytest.approx(1.0, abs=1e-5)
