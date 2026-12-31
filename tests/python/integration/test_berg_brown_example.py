"""Smoke-test the M2 Berg and Brown example through the GPU CLI."""

import json
import math

import numpy as np
import pytest
from physicell import Snapshot
from resident_cases import ROOT, launch, read_model, write_model

from tools.analysis.drift_speed import analyze_snapshots

pytestmark = pytest.mark.gpu

EXAMPLE = ROOT / "examples/berg_brown_chemotaxis/model.yaml"
CELL_COUNT = 125
MAX_TIME = 0.005
SNAPSHOT_INTERVAL = 0.002
DT = 0.0001


def test_short_example_run_smoke_drift(tmp_path):
    config = read_model(EXAMPLE)
    config["overall"]["max_time"] = str(MAX_TIME)
    config["save"]["full_data"]["interval"] = str(SNAPSHOT_INTERVAL)
    output = tmp_path / "berg_brown_chemotaxis"
    config["save"]["folder"] = str(output)
    model = tmp_path / "model.yaml"
    write_model(config, model)

    result = launch(
        ROOT / "project_gpu",
        model,
        "--run-dir",
        output,
        "--snapshots",
        "on",
        "--snapshot-format",
        "compact",
        "--capacity",
        "512",
        timeout=60,
    )
    assert result.returncode == 0, result.stderr + result.stdout

    initial = Snapshot(output / "initial.json")
    final = Snapshot(output / "final.json")
    expected_ids = np.arange(CELL_COUNT)
    np.testing.assert_array_equal(np.sort(initial.cell_column("ID")), expected_ids)
    np.testing.assert_array_equal(np.sort(final.cell_column("ID")), expected_ids)
    assert initial.cell_count == final.cell_count == CELL_COUNT
    assert not final.cell_column("dead").any()
    assert initial.simulation_time == 0
    assert MAX_TIME < final.simulation_time <= MAX_TIME + DT + 1e-9

    start = initial.cell_column("position")
    end = final.cell_column("position")
    assert start.shape == end.shape == (CELL_COUNT, 3)
    assert np.isfinite(start).all() and np.isfinite(end).all()
    assert not np.allclose(start, end, atol=1e-9)

    field = final.substrate("attractant")
    assert field.size > 0 and np.isfinite(field).all()

    report = analyze_snapshots(output, cell_type="bacterium")
    assert report["undefined"] is None
    assert report["cell_type_filter"]["name"] == "bacterium"
    times = [frame["time"] for frame in report["frames"]]
    assert len(times) >= 3
    assert times == sorted(times) and len(set(times)) == len(times)
    assert times[0] == 0
    assert times[-1] == pytest.approx(final.simulation_time, abs=1e-9)

    drift = report["net_drift"]
    assert drift["matched_count"] == CELL_COUNT
    assert drift["excluded"]["total"] == 0
    assert math.isfinite(drift["drift_speed"]) and drift["drift_speed"] >= 0
    assert drift["mean_path_speed"] >= drift["drift_speed"] - 1e-12
    assert 0 <= drift["coherence_ratio"] <= 1 + 1e-12
    assert drift["drift_speed_um_per_min"] is not None
    assert math.isfinite(drift["drift_speed_um_per_min"])
    assert drift["drift_speed_units"] == f"{report['space_units']}/{report['time_units']}"
    assert len(report["intervals"]) == len(times) - 1
    assert all(interval["matched_count"] == CELL_COUNT for interval in report["intervals"])
    assert all(interval["excluded"]["total"] == 0 for interval in report["intervals"])

    interval_summaries = []
    for interval in report["intervals"]:
        coherence = interval["coherence_ratio"]
        interval_summaries.append(
            {
                "time_start": float(interval["time_start"]),
                "time_end": float(interval["time_end"]),
                "matched_count": int(interval["matched_count"]),
                "excluded_total": int(interval["excluded"]["total"]),
                "drift_speed": float(interval["drift_speed"]),
                "mean_path_speed": float(interval["mean_path_speed"]),
                "coherence_ratio": None if coherence is None else float(coherence),
            }
        )
    coherence = drift["coherence_ratio"]
    summary = {
        "time_units": report["time_units"],
        "space_units": report["space_units"],
        "drift_speed_units": report["drift_speed_units"],
        "time_start": float(drift["time_start"]),
        "time_end": float(drift["time_end"]),
        "matched_count": int(drift["matched_count"]),
        "excluded_total": int(drift["excluded"]["total"]),
        "drift_speed": float(drift["drift_speed"]),
        "drift_vector": [float(component) for component in drift["drift_vector"]],
        "mean_path_speed": float(drift["mean_path_speed"]),
        "coherence_ratio": None if coherence is None else float(coherence),
        "intervals": interval_summaries,
    }
    print("M4_SMOKE_DRIFT_SUMMARY " + json.dumps(summary, sort_keys=True, allow_nan=False))
