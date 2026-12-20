"""Exercise the typed tumor biology inputs together through the real engine."""

import csv
import math
from copy import deepcopy

import numpy as np
import pytest
import yaml
from physicell import (
    Cycle,
    GrowthControl,
    Mechanics,
    MinimumSupply,
    Model,
    PhaseTransition,
    PressureInhibition,
    Snapshot,
)
from resident_cases import ROOT, launch

from examples.tumor_biology.model import tissue


def test_typed_tissue_round_trip(tmp_path):
    model = tissue()
    path = tmp_path / "tissue.yaml"
    path.write_text(model.to_yaml())
    restored = Model.from_yaml(path)
    assert restored.cell_types[0].phenotype == model.cell_types[0].phenotype
    assert yaml.safe_load(restored.to_yaml()) == yaml.safe_load(model.to_yaml())


def run_tissue(model, output, *flags):
    path = output.parent / "model.yaml"
    path.write_text(model.to_yaml())
    result = launch(ROOT / "project_gpu", path, "--capacity", "32", "--run-dir", output,
                    "--snapshots", "on", *flags, timeout=120)
    assert result.returncode == 0, result.stderr + result.stdout
    return Snapshot(output / "final.json")


@pytest.mark.gpu
def test_combined_tissue_restarts_and_preserves_ancestry(tmp_path):
    model = tissue()
    state = tmp_path / "state.pc"
    final = run_tissue(model, tmp_path / "original", "--checkpoint", state, "--checkpoint-interval", "0.6")
    restored = run_tissue(model, tmp_path / "restart", "--resume", state)
    np.testing.assert_array_equal(final.fields(), restored.fields())
    np.testing.assert_array_equal(final.cells(), restored.cells())
    np.testing.assert_array_equal(final.lineage, restored.lineage)
    assert final.cell_count == 4
    np.testing.assert_array_equal(final.lineage["founder"], 0)
    np.testing.assert_array_equal(final.lineage["generation"], 2)
    np.testing.assert_array_equal(final.substrate("oxygen"), np.float32(0.2) if final.fields().dtype.itemsize == 4 else 0.2)
    np.testing.assert_allclose(final.cell_column("hypoxia_memory"), -math.expm1(-0.5) * math.exp(-0.5 / 2))
    assert final.substrate("glucose")[1] > 0
    uptake = final.cell_column("metabolic_uptake_glucose")
    assert np.count_nonzero(uptake > 0) == 2
    assert np.count_nonzero(uptake == 0) == 2
    assert np.all(final.cell_column("motility_vector")[:, 1:] == 0)
    with (tmp_path / "original" / "lineage.csv").open() as stream:
        events = list(csv.DictReader(stream))
    assert [int(row["daughter_id"]) for row in events] == [1, 2, 3]
    with (tmp_path / "restart" / "lineage.csv").open() as stream:
        assert [int(row["daughter_id"]) for row in csv.DictReader(stream)] == [2, 3]


@pytest.mark.gpu
def test_without_vessel_supply_cycle_stays_quiescent(tmp_path):
    model = tissue()
    model.settings.pop("vascular_supply")
    final = run_tissue(model, tmp_path / "starved")
    assert final.cell_count == 1
    assert final.lineage["generation"][0] == 0
    assert final.cell_column("metabolic_uptake_glucose")[0] == 0


@pytest.mark.gpu
@pytest.mark.parametrize("crowding", [False, True])
def test_growth_responds_to_pressure_after_supply_switch(tmp_path, crowding):
    model = tissue()
    model.duration = 0.25
    model.settings["boundary_schedule"][0]["time"] = 0.25
    positions = tmp_path / "crowded.csv"
    positions.write_text("x,y,z,type\n0,0,0,tumor\n2,0,0,tumor\n")
    model.settings["initial_conditions"]["cell_positions"]["filename"] = str(positions)
    model.get_cell_type("tumor").configure(
        cycle=Cycle(model="live", transitions=[PhaseTransition(start_index=0, end_index=0, rate=100)]),
        mechanics=Mechanics(cell_cell_repulsion_strength=1),
        growth=GrowthControl(
            nutrient=MinimumSupply(substrate="oxygen", half_response=0.05),
            crowding=PressureInhibition(half_response=1e-8) if crowding else None,
        ),
    )
    final = run_tissue(model, tmp_path / "crowded")
    assert final.cell_count == (2 if crowding else 4)


@pytest.mark.gpu
def test_vascular_exchange_has_exact_bidirectional_balance(tmp_path):
    model = tissue()
    model.settings["initial_conditions"]["cell_positions"]["enabled"] = False
    model.settings["microenvironment_setup"]["substrates"][0]["initial_condition"] = 2
    final = run_tissue(model, tmp_path / "washout")
    expected = 1 + math.exp(-5 * 2 * math.pi * 2 * 20 / 64000)
    np.testing.assert_allclose(final.substrate("glucose"), [2, expected, 2], rtol=1e-6)
    assert final.lineage.size == 0


@pytest.mark.gpu
def test_ingestion_records_loss_and_preserves_the_survivor_founder(tmp_path):
    model = tissue()
    model.duration = 0
    model.settings["boundary_schedule"] = []
    tumor = model.settings["cell_definitions"][0]
    idle = dict(deepcopy(tumor), name="idle", ID=1)
    model.settings["cell_definitions"].append(idle)
    tumor["phenotype"]["cell_interactions"] = {
        "live_phagocytosis_rates": [{"name": "idle", "value": 100}],
    }
    positions = tmp_path / "positions.csv"
    positions.write_text("x,y,z,type\n0,0,0,idle\n2,0,0,tumor\n")
    model.settings["initial_conditions"]["cell_positions"]["filename"] = str(positions)
    final = run_tissue(model, tmp_path / "ingestion")
    assert final.cell_column("ID").tolist() == [1]
    assert final.lineage["founder"].tolist() == [1]
    with (tmp_path / "ingestion" / "lineage.csv").open() as stream:
        events = list(csv.DictReader(stream))
    assert [(row["event"], row["cell_id"], row["daughter_id"]) for row in events] == [("loss", "0", "")]


@pytest.mark.gpu
def test_non_tail_removal_preserves_the_moved_cells_state(tmp_path):
    model = tissue()
    model.duration = 0
    model.settings["boundary_schedule"] = []
    tumor = model.settings["cell_definitions"][0]
    target = dict(deepcopy(tumor), name="target", ID=1)
    survivor = dict(deepcopy(tumor), name="survivor", ID=2)
    model.settings["cell_definitions"].extend([target, survivor])
    tumor["phenotype"]["cell_interactions"] = {
        "live_phagocytosis_rates": [{"name": "target", "value": 100}],
    }
    # Only the cell at the tail has a pre-existing exposure and a glucose pool.
    phenotype = survivor["phenotype"]
    phenotype["adaptation"]["initial"] = 0.75
    phenotype["metabolism"]["uptake"][0]["max_rate"] = 1e-12
    model.settings["microenvironment_setup"]["substrates"].append({
        "name": "stored_carbon", "units": "mM", "initial_condition": 0,
        "physical_parameter_set": {"diffusion_coefficient": 0, "decay_rate": 0},
    })
    phenotype["metabolism"]["uptake"].append(
        {"substrate": "stored_carbon", "max_rate": 1e-12, "half_saturation": 1.0})
    phenotype["metabolism"]["membrane"] = [
        {"substrate": "glucose", "kin": 1e-9, "kout": 1e-9, "initial_concentration": 0.625},
        {"substrate": "stored_carbon", "kin": 1e-9, "kout": 1e-9, "initial_concentration": 0.0},
    ]
    phenotype["metabolism"]["carbon_entry"] = {
        "species": [
            {"substrate": "glucose", "carbon_atoms": 6},
            {"substrate": "stored_carbon", "carbon_atoms": 1},
        ],
        "reactions": [{
            "name": "stored_carbon_synthesis",
            "inputs": [{"substrate": "glucose", "coefficient": 1}],
            "outputs": [{"substrate": "stored_carbon", "coefficient": 6}],
            "requested_rate": 0.25,
        }],
    }
    positions = tmp_path / "positions.csv"
    positions.write_text("x,y,z,type\n0,0,0,target\n2,0,0,tumor\n40,0,0,survivor\n")
    model.settings["initial_conditions"]["cell_positions"]["filename"] = str(positions)
    final = run_tissue(model, tmp_path / "compaction")
    ids = final.cell_column("ID")
    assert sorted(ids.tolist()) == [1, 2]
    moved, = np.flatnonzero(ids == 2)
    assert final.lineage["founder"][moved] == 2
    assert final.lineage["generation"][moved] == 0
    assert final.cell_column("hypoxia_memory")[moved] == pytest.approx(1 - 0.25 * math.exp(-0.25))
    glucose = final.cell_column("intracellular_glucose")[moved]
    stored = final.cell_column("intracellular_stored_carbon")[moved]
    assert glucose < 0.625
    assert stored > 0
    assert glucose + stored / 6.0 == pytest.approx(0.625, abs=1e-6)
    with (tmp_path / "compaction" / "lineage.csv").open() as stream:
        assert [(r["event"], r["cell_id"]) for r in csv.DictReader(stream)] == [("loss", "0")]
