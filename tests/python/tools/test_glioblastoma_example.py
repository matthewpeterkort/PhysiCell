"""Check the glioblastoma example's input provenance and spatial summaries without a GPU."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import physicell_api as api
import pytest
import yaml
from glioblastoma_inputs import (
    COUNTS,
    CUTOFF,
    EXAMPLE,
    estimate_levels,
    marker_presence,
    prepare,
    write_model,
)
from physicell import Model

RESULTS = EXAMPLE / "results"


def test_seed_and_dose_inputs_match_archived_run(tmp_path):
    demo = json.loads((RESULTS / "measurements.json").read_text())["demo_run"]
    hashes = demo["sha256"]
    prepare(tmp_path)
    for path in (tmp_path / "tumor.csv", tmp_path / "dose.csv"):
        assert sha256(path.read_bytes()).hexdigest() == hashes[path.name]


def test_demo_lattices_round_trip():
    model = Model.from_yaml(EXAMPLE / "model.yaml")
    restored = Model.from_object(api.Model.InitFromPackedBuf(model.to_bytes()))
    tissue = restored.to_object().initialConditions.cellPositions.lattice
    assert list(tissue.counts) == [100, 80, 10]
    assert tissue.seed == 17
    assert [field.shareZ for field in tissue.customData] == [True, True, True, None]
    [dose] = restored.to_object().cellInsertions
    assert dose.time == 0
    assert [(group.cellType.decode(), group.count) for group in dose.lattice.groups] == [
        (f"immune cell {name}", 100) for name in ("IL13", "EGFR", "HER2")
    ]


def test_demo_uses_builtin_attacks_and_damage_rules():
    model = yaml.safe_load((EXAMPLE / "model.yaml").read_text())
    assert "extensions" not in model
    tumor, *actors = model["cell_definitions"]
    for actor in actors:
        interaction = actor["phenotype"]["cell_interactions"]
        assert interaction["attack_rates"][0]["name"] == tumor["name"]
        assert interaction["attack_damage_rate"] > 0
    rules = model["cell_rules"][0]["csv_data"]
    assert "cancer cell,damage,increases,apoptosis," in rules
    assert "cancer cell,oxygen,decreases,necrosis," in rules


def test_marker_estimates_respect_both_individual_and_joint_counts():
    # Same category sizes as the mixed panel, with a different spatial order.
    labels = np.repeat(np.arange(8), [4289, 466, 116, 169, 369, 299, 379, 1913])
    present = (labels[:, None] & [1, 2, 4]) != 0
    levels = estimate_levels(present)
    np.testing.assert_array_equal(levels >= CUTOFF, present)
    for threshold, count, *individual in COUNTS:
        positive = levels >= threshold
        mask = CUTOFF <= threshold
        np.testing.assert_array_equal(positive.sum(axis=0)[mask], np.array(individual)[mask])
        if mask.all():
            assert positive.any(axis=1).sum() == count
    with pytest.raises(ValueError, match="original"):
        marker_presence(np.zeros((10, 10, 3)))


def test_reconstructed_schedule_preserves_the_dose_and_engine_settings(tmp_path):
    levels = np.zeros((8000, 3))
    levels[0] = [47.5, 57.5, 42.5]
    write_model(tmp_path, levels, "sequential", 108)
    model = Model.from_yaml(tmp_path / "model.yaml").settings
    original = Model.from_yaml(EXAMPLE / "model.yaml").settings
    for section in ("domain", "overall", "cell_definitions", "microenvironment_setup"):
        assert model[section] == original[section]
    [rule] = model["cell_rules"]
    assert rule["csv_data"] == original["cell_rules"][0]["csv_data"]
    assert int(model["options"]["random_seed"]) == 108
    inputs = tmp_path / "input"
    assert sha256((inputs / "dose.csv").read_bytes()).hexdigest() == json.loads(
        (RESULTS / "measurements.json").read_text()
    )["sha256"]["dose.csv"]
    assert [int(event["time"]) for event in model["cell_insertions"]] == [0, 10080, 20160]
    for event, marker in zip(model["cell_insertions"], ("IL13", "HER2", "EGFR"), strict=True):
        group = Path(event["positions"]).read_text().splitlines()[1:]
        assert len(group) == 100 and all(row.endswith("immune cell " + marker) for row in group)
    written = np.loadtxt(inputs / "tumor.csv", delimiter=",", skiprows=1, usecols=(5, 6, 7))
    np.testing.assert_array_equal(written, np.tile(levels, (10, 1)))


def test_daily_counts_match_projected_cells():
    daily = np.genfromtxt(RESULTS / "daily.csv", names=True, delimiter=",")
    np.testing.assert_array_equal(daily["day"], np.arange(22))
    np.testing.assert_array_equal(daily["car_t"], [0] + [300] * 21)
    remaining = daily["viable_tumor"] + daily["dying_tumor"]
    assert remaining[0] == 80_000 and np.all(np.diff(remaining) <= 0)
    with np.load(RESULTS / "maps.npz") as frames:
        days = frames["day"]
        np.testing.assert_array_equal(frames["viable_tumor"].sum(axis=(1, 2)), daily["viable_tumor"][days])
        assert frames["car_xy"].shape == (len(days), 300, 2)
        assert np.isfinite(frames["car_xy"]).all()


def test_pyvista_day21_matches_reconstructed_seed17():
    pv = pytest.importorskip("pyvista")
    cloud = pv.read(RESULTS / "pbt025-day21.vtp")
    measurements = json.loads((RESULTS / "measurements.json").read_text())
    view = measurements["pbt025"]["day21_view"]
    assert cloud.field_data["simulation_time"][0] == pytest.approx(30240, abs=0.005)
    assert cloud.field_data["time_units"][0] == "min"
    assert cloud.field_data["random_seed"][0] == view["seed"] == 17
    assert cloud.field_data["spring_break_distance_um"][0] == view["break_distance_um"]
    assert view["break_distance_um"] == measurements["demo_run"]["break_distance_um"]
    assert cloud.n_points == len(np.unique(cloud["ID"])) == view["cells"]
    assert np.isfinite(cloud.points).all() and (cloud["radius"] > 0).all()
    assert np.count_nonzero(cloud["marker_positive"]) == view["remaining_positive"]
    assert not cloud["marker_positive"][cloud["cell_type"] != 0].any()
    np.testing.assert_array_equal(
        np.unique(cloud["cell_type"], return_counts=True)[1], [view["cells"] - 300, 100, 100, 100]
    )
    half_widths_um = np.array([240, 160, 20])
    mask = (np.abs(cloud.points) <= half_widths_um).all(axis=1)
    slab = cloud.extract_points(mask, adjacent_cells=False)
    assert slab.n_points == view["slab_cells"]
    assert np.count_nonzero(slab["cell_type"] != 0) == view["slab_car_t"]
    assert (np.abs(slab.points) <= [240, 160, 20]).all()
