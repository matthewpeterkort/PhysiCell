"""Behavior checks for population summaries and the FP64 envelope rule."""

import copy
import json
import struct
import sys

import numpy as np
import pytest
from physicell import Model

sys.path.insert(0, "scripts")
from compare_populations import compare_summaries, main, summarize_run


def test_precision_inputs_only_differ_by_seed(tmp_path):
    models = []
    for seed in (5, 6):
        path = tmp_path / f"model-{seed}.yaml"
        assert main(["prepare", "--seed", str(seed), "--output", str(path)]) == 0
        model = Model.from_yaml(path).settings
        assert int(model["options"].pop("random_seed")) == seed
        assert model["initial_conditions"]["cell_positions"]["enabled"] == "false"
        assert int(model["user_parameters"]["number_of_cells"]["value"]) == 10_000_000
        models.append(model)
    assert models[0] == models[1]


def write_mat(path, data):
    rows, width = data.shape
    path.write_bytes(
        struct.pack("<5i", 0, width, rows, 0, 2) + b"m\0" + np.asarray(data, dtype="<f8").tobytes()
    )


def write_snapshot(directory, name, time, graph, cells):
    write_mat(directory / f"{name}_cells.mat", cells)
    (directory / f"{name}_concentrations.bin").write_bytes(np.asarray([2.0], dtype="<f8").tobytes())
    graphs = {"neighbors": None}
    if graph:
        (directory / f"{name}_neighbors.bin").write_bytes(np.asarray([0, 1, 2, 1, 0], dtype="<u4").tobytes())
        graphs["neighbors"] = f"{name}_neighbors.bin"
    manifest = {
        "schema_version": 3,
        "simulation_time": time,
        "time_units": "min",
        "cells": {
            "count": len(cells),
            "width": 7,
            "file": f"{name}_cells.mat",
            "columns": [
                {"name": "ID", "index": 0, "size": 1},
                {"name": "position", "index": 1, "size": 3},
                {"name": "dead", "index": 4, "size": 1},
                {"name": "cycle_model", "index": 5, "size": 1},
                {"name": "pressure", "index": 6, "size": 1},
            ],
        },
        "mesh": {
            "bounding_box": [-1, -1, -1, 1, 1, 1],
            "x_coordinates": [-0.5, 0.5],
            "y_coordinates": [-0.5, 0.5],
            "z_coordinates": [-0.5, 0.5],
            "voxel_volume": 1,
        },
        "fields": {
            "file": f"{name}_concentrations.bin",
            "layout": "uniform-f64-le",
            "substrates": [{"name": "oxygen", "index": 4}],
        },
        "graphs": graphs,
        "graph_layout": "csr-slots-u32-le",
    }
    (directory / f"{name}.json").write_text(json.dumps(manifest), encoding="utf-8")


@pytest.fixture
def run_dir(tmp_path):
    cells = np.asarray([[1, -0.5, 0, 0, 0, 0, 0.25], [2, 0.5, 0, 0, 1, 101, 0.5]], dtype="<f8")
    write_snapshot(tmp_path, "initial", 0, False, cells)
    write_snapshot(tmp_path, "final", 1, True, cells)
    return tmp_path


def test_summary_streams_observables_and_marks_only_undefined_initial_contacts(run_dir):
    summary = summarize_run(run_dir, radial_bins=1, block_rows=1)
    initial, final = summary["timesteps"]
    assert initial["observables"]["live_count"] == 1
    assert initial["observables"]["dead_count"] == 1
    assert initial["observables"]["total_count"] == 2
    assert initial["observables"]["necrotic_fraction"] == 0.5
    assert initial["observables"]["radial_density_per_um3"] == [0.25]
    assert initial["observables"]["substrate_mass"] == {"oxygen": 16.0}
    assert initial["observables"]["contact_count_histogram"] is None
    assert initial["undefined"]["contact_count_histogram"] == "no mechanics pass is recorded at t=0"
    assert final["observables"]["contact_count_histogram"][:2] == [0, 2]
    assert sum(final["observables"]["pressure_histogram"]) == 2


def test_comparison_is_componentwise_and_zero_baselines_are_exact(tmp_path, run_dir):
    reference = summarize_run(run_dir, radial_bins=1, block_rows=1)
    other_seed = copy.deepcopy(reference)
    other_seed["timesteps"][1]["observables"]["radial_density_per_um3"][0] += 0.1
    same_seed_fp32 = copy.deepcopy(reference)
    paths = [tmp_path / f"{name}.json" for name in ("a", "b", "fp32")]
    for path, value in zip(paths, (reference, other_seed, same_seed_fp32)):
        path.write_text(json.dumps(value), encoding="utf-8")
    passed = compare_summaries(*paths)
    assert passed["passed"]
    assert any(item["zero_baseline_components"] for item in passed["comparisons"])
    assert all(item["zero_baseline_mismatches"] == 0 for item in passed["comparisons"])

    same_seed_fp32["timesteps"][1]["observables"]["total_count"] += 1
    paths[2].write_text(json.dumps(same_seed_fp32), encoding="utf-8")
    failed = compare_summaries(*paths)
    assert not failed["passed"]
    count_result = next(
        item for item in failed["comparisons"] if item["observable"] == "total_count" and item["time"] == 1
    )
    assert count_result["zero_baseline_mismatches"] == 1


def test_comparison_rejects_different_grids(tmp_path):
    summary = {
        "schema_version": 1,
        "time_units": "min",
        "grid": {"radial_edges_um": [0, 1]},
        "timesteps": [],
    }
    different = copy.deepcopy(summary)
    different["grid"]["radial_edges_um"] = [0, 2]
    paths = [tmp_path / f"{i}.json" for i in range(3)]
    for path, value in zip(paths, (summary, summary, different)):
        path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="grid does not match"):
        compare_summaries(*paths)


def test_summary_rejects_nonfinite_snapshot_data(run_dir):
    manifest = json.loads((run_dir / "final.json").read_text(encoding="utf-8"))
    cells = np.asarray([[1, -0.5, 0, 0, 0, 0, np.nan], [2, 0.5, 0, 0, 1, 101, 0.5]])
    write_mat(run_dir / manifest["cells"]["file"], cells)
    with pytest.raises(ValueError, match="non-finite"):
        summarize_run(run_dir, radial_bins=1, block_rows=1)


def test_summary_decodes_compact_profile_columns_in_row_blocks(run_dir):
    manifest_path = run_dir / "final.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cells_path = run_dir / manifest["cells"]["file"]
    with cells_path.open("rb") as stream:
        stream.seek(22)
        cells = np.fromfile(stream, dtype="<f8").reshape(2, 7)
    manifest["cells"]["file"] = "final_dense.mat"
    manifest["cells"]["profiles"] = {
        "file": "final_profiles.bin",
        "columns": [4, 5],
        "count": 2,
        "layout": "rows-f64-le-then-indices-u32-le",
    }
    dense = cells[:, [0, 1, 2, 3, 6]].copy()
    dense[:, 0] = 41
    write_mat(run_dir / "final_dense.mat", dense)
    (run_dir / "final_profiles.bin").write_bytes(
        cells[:, [4, 5]].astype("<f8").tobytes() + np.asarray([0, 1], dtype="<u4").tobytes()
    )
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    final = summarize_run(run_dir, radial_bins=1, block_rows=1)["timesteps"][1]["observables"]
    assert final["live_count"] == 1
    assert final["dead_count"] == 1
    assert final["necrotic_fraction"] == 0.5


def test_summary_decodes_type_defaults_with_cell_overrides(run_dir):
    manifest_path = run_dir / "final.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cells_path = run_dir / manifest["cells"]["file"]
    with cells_path.open("rb") as stream:
        stream.seek(22)
        cells = np.fromfile(stream, dtype="<f8").reshape(2, 7)
    manifest["cells"]["file"] = "final_dense.mat"
    manifest["cells"]["columns"][0] = {"name": "cell_type", "index": 0, "size": 1}
    manifest["cells"]["types"] = [{"id": 41}]
    manifest["cells"]["type_defaults"] = {
        "file": "final_defaults.bin",
        "columns": [4, 5],
        "rows_per_batch": 1,
    }
    dense = cells[:, [0, 1, 2, 3, 6]].copy()
    dense[:, 0] = 41
    write_mat(run_dir / "final_dense.mat", dense)
    defaults = struct.pack("<2dI I 2I 2d", 0.0, 0.0, 0, 2, 0, 1, 1.0, 101.0)
    (run_dir / "final_defaults.bin").write_bytes(defaults)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    final = summarize_run(run_dir, radial_bins=1, block_rows=1)["timesteps"][1]["observables"]
    assert final["live_count"] == 1
    assert final["dead_count"] == 1
    assert final["necrotic_fraction"] == 0.5


def test_json_lines_cli_emits_one_observable_frame_per_snapshot(run_dir, capsys):
    status = main(["summarize", str(run_dir), "--format", "jsonl", "--radial-bins", "1", "--block-rows", "1"])
    assert status == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [line["timestep"]["time"] for line in lines] == [0, 1]
