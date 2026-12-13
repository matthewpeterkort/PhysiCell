"""Check the notebook's input provenance and spatial summaries without a GPU."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from examples.glioblastoma.prepare import prepare

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/glioblastoma"
RESULTS = EXAMPLE / "results"


def test_example_inputs_match_measured_run(tmp_path):
    hashes = json.loads((RESULTS / "measurements.json").read_text())["sha256"]
    prepare(tmp_path)
    for path in [EXAMPLE / "model.yaml", tmp_path / "tumor.csv", tmp_path / "dose.csv"]:
        assert sha256(path.read_bytes()).hexdigest() == hashes[path.name]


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
