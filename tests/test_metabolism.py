"""Nutrient kinetics, finite shared supply and the lifetime of measured fluxes."""

import math
from copy import deepcopy

import numpy as np
import pytest
from physicell import CellType, Metabolism, MichaelisMenten, Model, Phenotype, Snapshot
from resident_cases import ROOT, launch, read_model, write_model

EXAMPLE = ROOT / "examples/metabolism/model.yaml"


def test_typed_metabolism_round_trip(tmp_path):
    glucose = MichaelisMenten(substrate="glucose", max_rate=4.272, half_saturation=0.092)
    metabolism = Metabolism(uptake=[glucose])
    cell = CellType(name="HCT116", id=0, phenotype=Phenotype(metabolism=metabolism))
    assert cell.phenotype.metabolism == metabolism
    model = Model.from_yaml(EXAMPLE)
    tumor = model.get_cell_type("HCT116")
    before = tumor.phenotype
    assert before.metabolism.uptake[0] == glucose
    assert len(before.metabolism.uptake) == 2
    tumor.configure(metabolism=metabolism)
    assert len(before.metabolism.uptake) == 2
    path = tmp_path / "edited.yaml"
    path.write_text(model.to_yaml())
    assert Model.from_yaml(path).get_cell_type("HCT116").phenotype.metabolism == metabolism
    tumor.configure(metabolism=Metabolism())
    assert tumor.phenotype.metabolism.uptake == ()
    assert tumor.phenotype.cycle == before.cycle
    assert CellType(name="other", id=1).phenotype.metabolism is None
    with pytest.raises(ValueError, match="once"):
        Metabolism(uptake=[glucose, glucose])


@pytest.mark.parametrize("value", [0, -1, math.inf, math.nan, True, "1.0", None])
@pytest.mark.parametrize("key", ["max_rate", "half_saturation"])
def test_typed_kinetics_require_positive_finite_values(value, key):
    parameters = dict(substrate="oxygen", max_rate=3.81, half_saturation=0.00133)
    with pytest.raises(ValueError, match=key):
        MichaelisMenten(**{**parameters, key: value})


def test_typed_metabolism_rejects_unusable_inputs():
    with pytest.raises(TypeError, match="MichaelisMenten"):
        Metabolism(uptake=["glucose"])
    with pytest.raises(ValueError, match="substrate"):
        MichaelisMenten(substrate="  ", max_rate=1, half_saturation=1)


def simulate(model, root, *flags, rules=None):
    root.mkdir()
    if rules:
        (root / "rules.csv").write_text(rules)
        model["cell_rules"] = [{"enabled": True, "folder": str(root), "filename": "rules.csv"}]
    path = root / "model.yaml"
    write_model(model, path)
    frames = root / "frames"
    result = launch(ROOT / "project_gpu", path, "--run-dir", frames, "--snapshots", "on", *flags, timeout=120)
    assert result.returncode == 0, result.stderr + result.stdout
    return Snapshot(frames / "final.json")


def seed_cells(model, directory, cells):
    (directory / "cells.csv").write_text("x,y,z,type\n" + "\n".join(cells) + "\n")
    model["initial_conditions"] = {"cell_positions": {
        "enabled": True, "type": "csv", "folder": str(directory), "filename": "cells.csv"
    }}
    model["user_parameters"]["number_of_cells"]["value"] = 0


@pytest.mark.gpu
@pytest.mark.parametrize("layout", ["compact", "legacy"])
def test_experiment_and_restart(tmp_path, layout):
    model = read_model(EXAMPLE)
    state = tmp_path / "state.pc"
    flags = ("--snapshot-format", layout)
    original = simulate(model, tmp_path / "original", *flags, "--checkpoint", state, "--checkpoint-interval", "32")
    resumed = simulate(model, tmp_path / "resumed", *flags, "--resume", state)
    np.testing.assert_array_equal(original.fields(), resumed.fields())
    np.testing.assert_array_equal(original.cells(), resumed.cells())
    assert original.simulation_time == 60
    # The exact solution satisfies C0 - Ct + Km ln(C0 / Ct) = Vmax * t / volume.
    for substrate, c0, vmax, km in [("glucose", 1, 4.272, 0.092), ("oxygen", 0.2, 3.81, 0.00133)]:
        c = float(original.substrate(substrate)[0])
        assert c0 - c + km * math.log(c0 / c) == pytest.approx(vmax * 60 / 2000, rel=1e-4)
        rate = original.cell_column("metabolic_uptake_" + substrate)[0]
        assert 0 < rate < vmax
        assert rate == pytest.approx(vmax * (c + rate * 0.25 / 2000) / (km + c + rate * 0.25 / 2000), rel=1e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_shared_voxel_supply(tmp_path, sparse, reverse):
    model = read_model(EXAMPLE)
    model["overall"].update(max_time=0, dt_diffusion=0.25)
    # 1,000 cubic microns containing 1 mM glucose = 1 fmol.
    extent = 100 if sparse else 5
    model["domain"].update(x_min=-extent, x_max=extent, y_min=-extent, y_max=extent,
                           z_min=-5, z_max=5, dx=10, dy=10, dz=10)
    env = model["microenvironment_setup"]
    env["substrates"] = env["substrates"][:1]
    env["options"] = {"track_internalized_substrates_in_each_agent": True}
    types = model["cell_definitions"]
    types[0]["custom_data"] = {"response": {"value": 0}}
    types[0]["phenotype"]["metabolism"]["uptake"] = [
        {"substrate": "glucose", "max_rate": 8, "half_saturation": 1}
    ]
    types.append(dict(deepcopy(types[0]), name="fast", ID=7))
    types[1]["phenotype"]["metabolism"]["uptake"][0]["max_rate"] = 24
    types.append(dict(deepcopy(types[0]), name="idle", ID=9))
    types[2]["phenotype"]["metabolism"]["uptake"] = []
    cells = ["1,1,0,HCT116", "2,1,0,fast", "3,1,0,idle"]
    if reverse:
        cells.reverse()
    seed_cells(model, tmp_path, cells)
    final = simulate(model, tmp_path / "run", "--capacity", "8", rules=(
        "HCT116,metabolic uptake of glucose,increases,custom:response,2,1,1,0\n"
        "fast,metabolic uptake of glucose,increases,custom:response,2,1,1,0\n"
    ))
    before = Snapshot(tmp_path / "run/frames/initial.json")
    assert np.all(before.cell_column("metabolic_uptake_glucose") == 0)
    order = np.argsort(final.cell_column("cell_type"))
    rates = final.cell_column("metabolic_uptake_glucose")[order]
    np.testing.assert_allclose(rates, [1, 3, 0])
    # The rules see the realized rates (1 and 3), even though the voxel is empty
    # and the cells originally requested four times as much.
    np.testing.assert_allclose(final.cell_column("response")[order], [1, 1.5, 0])
    np.testing.assert_allclose(final.cell_column("internalized_total_substrates").reshape(-1)[order],
                               rates * 0.25 * 1000)
    assert final.substrate("glucose").min() == 0
    assert np.sum(before.substrate("glucose") - final.substrate("glucose")) == pytest.approx(rates.sum() * 0.25)


@pytest.mark.gpu
@pytest.mark.parametrize("fed", [False, True])
def test_cycle_reads_actual_uptake_and_daughter_starts_at_zero(tmp_path, fed):
    model = read_model(EXAMPLE)
    model["overall"]["max_time"] = 0
    # Keep a non-metabolic substrate first. The flux column and field index differ.
    glucose = model["microenvironment_setup"]["substrates"][0]
    glucose["initial_condition"] = 1 if fed else 0
    model["microenvironment_setup"]["substrates"].reverse()
    model["cell_definitions"][0]["phenotype"]["metabolism"]["uptake"].pop()
    final = simulate(model, tmp_path / "run", "--capacity", "4",
                     rules="HCT116,metabolic uptake of glucose,increases,cycle entry,100,1,1,0\n")
    rates = final.cell_column("metabolic_uptake_glucose")
    np.testing.assert_allclose(rates, [4.272 / 1.092, 0] if fed else [0], rtol=1e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("units,scale", [("mM", 1), ("uM", 1000)])
def test_replenished_nutrient_and_units(tmp_path, units, scale):
    model = read_model(EXAMPLE)
    model["overall"]["max_time"] = 0.75
    env = model["microenvironment_setup"]
    env["options"] = {"track_internalized_substrates_in_each_agent": True}
    env["substrates"][0].update(units=units, initial_condition=scale,
                                Dirichlet_boundary_condition={"enabled": True, "value": scale})
    model["cell_definitions"][0]["phenotype"]["metabolism"]["uptake"][0]["half_saturation"] = 0.092 * scale
    final = simulate(model, tmp_path / "run")
    rate = 4.272 / 1.092
    assert final.simulation_time == 1
    assert final.substrate("glucose")[0] == pytest.approx(scale)
    assert final.cell_column("metabolic_uptake_glucose")[0] == pytest.approx(rate)
    assert final.cell_column("internalized_total_substrates")[0, 0] == pytest.approx(rate * 1000 * scale)


@pytest.mark.gpu
def test_death_and_scheduled_insertion_use_the_correct_kinetics(tmp_path):
    model = read_model(EXAMPLE)
    model["overall"]["max_time"] = 0.25
    model["cell_definitions"][0]["phenotype"]["death"][0]["death_rate"] = 100
    model["cell_definitions"].append({
        "name": "new", "ID": 1, "parent_type": "HCT116", "phenotype": {}
    })
    seed_cells(model, tmp_path, ["0,0,0,HCT116"])
    insertion = tmp_path / "insert.csv"
    insertion.write_text("x,y,z,type\n40,0,0,new\n")
    model["cell_insertions"] = [{"time": 0.25, "positions": str(insertion)}]
    final = simulate(model, tmp_path / "inserted")
    # The first cell dies after the first exchange. The second cell inherits
    # the same uptake curve and enters before the second exchange.
    after_one = 1 - (4.272 / 1.092) * 0.25 / 2000
    next_rate = 4.272 * after_one / (after_one + 0.092)
    np.testing.assert_allclose(final.cell_column("metabolic_uptake_glucose"), [0, next_rate], rtol=1e-6)
    assert final.substrate("glucose")[0] == pytest.approx(after_one - next_rate * 0.25 / 2000)


@pytest.mark.gpu
def test_transformation_does_not_apply_previous_type_flux_to_rules(tmp_path):
    model = read_model(EXAMPLE)
    model["overall"]["max_time"] = 0
    source = model["cell_definitions"][0]
    source["custom_data"] = {"response": {"value": 0}}
    target = dict(deepcopy(source), ID=1, name="converted")
    model["cell_definitions"].append(target)
    source["phenotype"]["cell_transformations"] = {"transformation_rates": [{"name": "converted", "value": 100}]}
    seed_cells(model, tmp_path, ["0,0,0,HCT116"])
    final = simulate(model, tmp_path / "transformed",
                     rules="converted,metabolic uptake of glucose,increases,custom:response,2,1,1,0\n")
    assert final.cell_column("cell_type").tolist() == [1]
    assert final.cell_column("response").tolist() == [0]
    assert final.substrate("glucose")[0] < 1


@pytest.mark.gpu
def test_ingestion_moves_last_cells_flux_with_its_id(tmp_path):
    model = read_model(EXAMPLE)
    model["overall"]["max_time"] = 0
    eater = model["cell_definitions"][0]
    idle = dict(deepcopy(eater), ID=1, name="idle")
    idle["phenotype"]["metabolism"]["uptake"] = []
    model["cell_definitions"].append(idle)
    eater["phenotype"]["cell_interactions"] = {"live_phagocytosis_rates": [{"name": "idle", "value": 100}]}
    seed_cells(model, tmp_path, ["0,0,0,idle", "2,0,0,HCT116", "60,0,0,HCT116"])
    final = simulate(model, tmp_path / "ingestion")
    assert final.cell_column("ID").tolist() == [2, 1]
    np.testing.assert_allclose(final.cell_column("metabolic_uptake_glucose"), [4.272 / 1.092] * 2, rtol=1e-6)
