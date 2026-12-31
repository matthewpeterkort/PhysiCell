"""Synthetic checks for matched-ID drift-speed analysis."""

import json
import math
import struct

import numpy as np
import pytest
from physicell import Snapshot

from tools.analysis.drift_speed import analyze_pair, analyze_snapshots, main

COLUMNS = [
    {"name": "ID", "index": 0, "size": 1},
    {"name": "position", "index": 1, "size": 3},
    {"name": "velocity", "index": 4, "size": 3},
    {"name": "dead", "index": 7, "size": 1},
    {"name": "cell_type", "index": 8, "size": 1},
]
WIDTH = 9


def write_mat(path, data):
    rows, width = data.shape
    path.write_bytes(
        struct.pack("<5i", 0, width, rows, 0, 2)
        + b"m\0"
        + np.asarray(data, dtype="<f8").tobytes()
    )


def write_snapshot(
    directory,
    name,
    time,
    rows,
    *,
    time_units="min",
    space_units="micron",
    types=None,
    exact_ids=None,
    mesh=None,
):
    """Write a minimal snapshot; each row is (id, x, y, z, vx, vy, vz, dead, type)."""
    cells = np.asarray(rows, dtype="<f8").reshape(-1, WIDTH)
    prefix = name
    filenames = {}
    if exact_ids is not None:
        ids = np.asarray(exact_ids, dtype="<u8")
        assert ids.shape == (len(cells),)
        ids.tofile(directory / f"{prefix}_ids.bin")
        filenames["ID"] = {"file": f"{prefix}_ids.bin", "layout": "u64-le", "count": len(cells)}
    write_mat(directory / f"{prefix}_cells.mat", cells)
    snapshot_mesh = {
        "bounding_box": [-10.0, -10.0, -10.0, 10.0, 10.0, 10.0],
        "x_coordinates": [-5.0, 5.0],
        "y_coordinates": [-5.0, 5.0],
        "z_coordinates": [-5.0, 5.0],
        "voxel_volume": 1000.0,
        "uniform": True,
        "units": space_units,
    }
    if mesh:
        snapshot_mesh.update(mesh)
    manifest = {
        "schema_version": 3,
        "simulation_time": time,
        "time_units": time_units,
        "cells": {
            "count": len(cells),
            "width": WIDTH,
            "file": f"{prefix}_cells.mat",
            "columns": COLUMNS,
            "types": types if types is not None else [{"id": 1, "name": "Default"}],
        },
        "mesh": snapshot_mesh,
    }
    if filenames:
        manifest["cells"]["exact_ids"] = filenames
    path = directory / f"{name}.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def row(cell_id, position, *, velocity=(0, 0, 0), dead=0, cell_type=1):
    return [cell_id, *position, *velocity, dead, cell_type]


def test_matched_cohort_drift_ignores_saved_velocity_and_reports_exclusions(tmp_path):
    start = write_snapshot(
        tmp_path,
        "start",
        0.0,
        [
            row(1, (0, 0, 0), velocity=(100, 100, 100)),
            row(2, (0, 0, 0), velocity=(-50, 20, 9)),
            row(3, (5, 5, 5), dead=1),
            row(4, (1, 1, 1)),
            row(5, (2, 2, 2)),
        ],
    )
    end = write_snapshot(
        tmp_path,
        "end",
        2.0,
        [
            row(1, (2, 0, 0), velocity=(-500, 0, 0)),
            row(2, (0, 2, 0), velocity=(500, 0, 0)),
            row(3, (6, 6, 6), dead=1),
            row(5, (np.nan, 2, 2)),
            row(6, (3, 3, 3)),
        ],
    )
    result = analyze_pair(start, end)
    assert result["matched_count"] == 2
    assert result["excluded"] == {
        "absent": 2,
        "absent_in_start_frame": 1,
        "absent_in_end_frame": 1,
        "dead": 1,
        "cell_type": 0,
        "non_finite_position": 1,
        "total": 4,
    }
    np.testing.assert_allclose(result["mean_displacement"], [1.0, 1.0, 0.0])
    np.testing.assert_allclose(result["drift_vector"], [0.5, 0.5, 0.0])
    assert result["dt"] == 2.0
    assert result["drift_speed"] == pytest.approx(math.sqrt(2.0) / 2.0)
    assert result["mean_path_speed"] == pytest.approx(1.0)
    assert result["coherence_ratio"] == pytest.approx(math.sqrt(2.0) / 2.0)
    assert result["drift_speed_units"] == "micron/min"
    assert result["drift_speed_um_per_min"] == pytest.approx(math.sqrt(2.0) / 2.0)
    assert result["undefined"] is None


def test_duplicate_times_are_skipped_and_net_drift_is_not_averaged(tmp_path):
    frames = [
        write_snapshot(tmp_path, "f0", 0.0, [row(1, (0, 0, 0))]),
        write_snapshot(tmp_path, "f1", 1.0, [row(1, (10, 0, 0))]),
        write_snapshot(tmp_path, "f1_dup", 1.0, [row(1, (999, 0, 0))]),
        write_snapshot(tmp_path, "f3", 3.0, [row(1, (12, 0, 0))]),
    ]
    result = analyze_snapshots(frames)
    assert len(result["frames"]) == 3
    assert len(result["skipped_frames"]) == 1
    assert result["skipped_frames"][0]["path"].endswith("f1_dup.json")
    assert [item["drift_speed"] for item in result["intervals"]] == pytest.approx([10.0, 1.0])
    assert result["net_drift"]["time_start"] == 0.0
    assert result["net_drift"]["time_end"] == 3.0
    assert result["net_drift"]["drift_speed"] == pytest.approx(4.0)
    assert result["net_drift"]["drift_speed"] != pytest.approx(5.5)


def test_no_matches_is_undefined_not_zero(tmp_path):
    start = write_snapshot(tmp_path, "start", 0.0, [row(1, (0, 0, 0)), row(2, (1, 1, 1))])
    end = write_snapshot(tmp_path, "end", 1.0, [row(1, (1, 0, 0), dead=1), row(3, (2, 2, 2))])
    result = analyze_pair(start, end)
    assert result["matched_count"] == 0
    assert result["drift_speed"] is None
    assert result["drift_vector"] is None
    assert result["mean_displacement"] is None
    assert result["drift_speed_um_per_min"] is None
    assert result["undefined"] == "no matched cells"
    assert result["excluded"]["dead"] == 1
    assert result["excluded"]["absent"] == 2


def test_cell_type_filter_by_name_and_id_excludes_mismatches(tmp_path):
    types = [{"id": 2, "name": "Tumor"}, {"id": 3, "name": "Stroma"}]
    start = write_snapshot(
        tmp_path,
        "start",
        0.0,
        [
            row(1, (0, 0, 0), cell_type=2),
            row(2, (0, 0, 0), cell_type=2),
            row(3, (0, 0, 0), cell_type=3),
            row(4, (0, 0, 0), cell_type=2),
            row(5, (0, 0, 0), cell_type=2),
        ],
        types=types,
    )
    end = write_snapshot(
        tmp_path,
        "end",
        1.0,
        [
            row(1, (3, 0, 0), cell_type=2),
            row(2, (4, 0, 0), cell_type=3),
            row(3, (5, 0, 0), cell_type=3),
            row(4, (6, 0, 0), dead=1, cell_type=2),
            row(5, (np.inf, 0, 0), cell_type=2),
        ],
        types=types,
    )
    by_name = analyze_snapshots([start, end], "Tumor")
    assert by_name["cell_type_filter"] == {"id": 2, "name": "Tumor"}
    interval = by_name["intervals"][0]
    assert interval["matched_count"] == 1
    assert interval["drift_speed"] == pytest.approx(3.0)
    assert interval["excluded"]["cell_type"] == 2
    assert interval["excluded"]["dead"] == 1
    assert interval["excluded"]["non_finite_position"] == 1

    by_id = analyze_pair(start, end, 2)
    assert by_id["matched_count"] == 1
    assert by_id["excluded"] == interval["excluded"]
    with pytest.raises(ValueError, match="unknown cell type"):
        analyze_pair(start, end, "Missing")


def test_exact_large_ids_and_unit_conversion(tmp_path):
    big = [2**53 + 1, 2**53 + 2]
    cells_start = [row(np.nan, (0, 0, 0)), row(np.nan, (0, 0, 0))]
    # Rows are reordered in the second frame; exact IDs must still pair the cells.
    # The matrix ID column uses NaN for values the sidecar defines as inexact.
    cells_end = [row(np.nan, (0, 120, 0)), row(np.nan, (60, 0, 0))]
    start = write_snapshot(
        tmp_path, "start", 0.0, cells_start, exact_ids=big, time_units="s", space_units="um"
    )
    end = write_snapshot(
        tmp_path,
        "end",
        2.0,
        cells_end,
        exact_ids=list(reversed(big)),
        time_units="s",
        space_units="um",
    )
    result = analyze_pair(start, end)
    assert result["matched_count"] == 2
    np.testing.assert_allclose(result["mean_displacement"], [30.0, 60.0, 0.0])
    assert result["drift_speed"] == pytest.approx(math.hypot(15.0, 30.0))
    assert result["drift_speed_um_per_min"] == pytest.approx(math.hypot(15.0, 30.0) * 60.0)
    assert result["drift_speed_units"] == "um/s"

    unknown = analyze_snapshots(
        [
            write_snapshot(tmp_path, "u0", 0.0, [row(1, (0, 0, 0))], space_units="furlong", time_units="fortnight"),
            write_snapshot(tmp_path, "u1", 1.0, [row(1, (1, 0, 0))], space_units="furlong", time_units="fortnight"),
        ]
    )
    assert unknown["intervals"][0]["drift_speed"] == pytest.approx(1.0)
    assert unknown["intervals"][0]["drift_speed_um_per_min"] is None


def test_cli_discovers_directory_and_emits_json(tmp_path, capsys):
    write_snapshot(tmp_path, "initial", 0.0, [row(1, (0, 0, 0))])
    write_snapshot(tmp_path, "output00000002", 2.0, [row(1, (4, 0, 0))])
    write_snapshot(tmp_path, "final", 4.0, [row(1, (8, 0, 0))])
    status = main([str(tmp_path), "--cell-type", "Default"])
    assert status == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["space_units"] == "micron"
    assert payload["time_units"] == "min"
    assert payload["cell_type_filter"] == {"id": 1, "name": "Default"}
    assert [item["drift_speed"] for item in payload["intervals"]] == pytest.approx([2.0, 2.0])
    assert payload["net_drift"]["drift_speed"] == pytest.approx(2.0)
    assert "velocity_column" in payload["assumptions"]
    assert "velocity column is never read" in payload["assumptions"]["velocity_column"]


def test_incompatible_units_and_missing_type_column_are_rejected(tmp_path):
    start = write_snapshot(tmp_path, "start", 0.0, [row(1, (0, 0, 0))], time_units="min")
    end = write_snapshot(tmp_path, "end", 1.0, [row(1, (1, 0, 0))], time_units="s")
    with pytest.raises(ValueError, match="time units differ"):
        analyze_pair(start, end)

    manifest = json.loads(start.read_text(encoding="utf-8"))
    manifest["cells"]["columns"] = [c for c in COLUMNS if c["name"] != "cell_type"]
    manifest["cells"]["file"] = "no_type.mat"
    no_type_cells = np.asarray([row(1, (0, 0, 0))], dtype="<f8").reshape(-1, WIDTH)
    write_mat(tmp_path / "no_type.mat", no_type_cells[:, [0, 1, 2, 3, 4, 5, 6, 7]])
    manifest["cells"]["width"] = 8
    manifest["cells"]["columns"] = [
        {"name": "ID", "index": 0, "size": 1},
        {"name": "position", "index": 1, "size": 3},
        {"name": "dead", "index": 7, "size": 1},
    ]
    no_type = tmp_path / "no_type.json"
    no_type.write_text(json.dumps(manifest), encoding="utf-8")
    other = write_snapshot(tmp_path, "other", 1.0, [row(1, (1, 0, 0))])
    with pytest.raises(ValueError, match="cell_type column is required"):
        analyze_pair(no_type, other, "Default")


def test_duplicate_ids_are_rejected(tmp_path):
    start = write_snapshot(
        tmp_path, "dup_start", 0.0, [row(1, (0, 0, 0)), row(1, (1, 0, 0))]
    )
    end = write_snapshot(tmp_path, "dup_end", 1.0, [row(1, (2, 0, 0))])
    with pytest.raises(ValueError, match="duplicate cell IDs"):
        analyze_pair(start, end)


@pytest.mark.parametrize("bad_time", [math.nan, math.inf, -math.inf])
def test_non_finite_simulation_time_is_rejected(tmp_path, bad_time):
    start = write_snapshot(tmp_path, "time_start", 0.0, [row(1, (0, 0, 0))])
    bad = write_snapshot(tmp_path, "time_bad", bad_time, [row(1, (1, 0, 0))])
    with pytest.raises(ValueError, match="simulation_time must be finite"):
        analyze_pair(start, bad)
    with pytest.raises(ValueError, match="simulation_time must be finite"):
        analyze_snapshots([start, bad])


def test_cell_type_resolution_happens_after_duplicate_time_skips(tmp_path):
    tumor = [{"id": 2, "name": "Tumor"}]
    conflicting = [{"id": 2, "name": "Other"}]
    start = write_snapshot(
        tmp_path, "t_start", 0.0, [row(1, (0, 0, 0), cell_type=2)], types=tumor
    )
    kept = write_snapshot(
        tmp_path, "t_kept", 1.0, [row(1, (2, 0, 0), cell_type=2)], types=tumor
    )
    skipped = write_snapshot(
        tmp_path, "t_skipped", 1.0, [row(1, (99, 0, 0), cell_type=2)], types=conflicting
    )
    end = write_snapshot(
        tmp_path, "t_end", 2.0, [row(1, (4, 0, 0), cell_type=2)], types=tumor
    )
    result = analyze_snapshots([start, kept, skipped, end], "Tumor")
    assert result["cell_type_filter"] == {"id": 2, "name": "Tumor"}
    assert len(result["frames"]) == 3
    assert [frame["time"] for frame in result["frames"]] == [0.0, 1.0, 2.0]
    assert len(result["skipped_frames"]) == 1
    assert result["skipped_frames"][0]["path"].endswith("t_skipped.json")


def test_cell_type_filter_rejects_unknown_and_conflicting_numeric_ids(tmp_path):
    types = [{"id": 2, "name": "Tumor"}, {"id": 3, "name": "2"}]
    start = write_snapshot(
        tmp_path, "type_start", 0.0, [row(1, (0, 0, 0), cell_type=2)], types=types
    )
    end = write_snapshot(
        tmp_path, "type_end", 1.0, [row(1, (1, 0, 0), cell_type=2)], types=types
    )
    with pytest.raises(ValueError, match="unknown cell type id 99"):
        analyze_pair(start, end, 99)
    with pytest.raises(ValueError, match="unknown cell type id 99"):
        analyze_pair(start, end, "99")
    with pytest.raises(ValueError, match="matches both a name"):
        analyze_pair(start, end, "2")

    conflict_start = write_snapshot(
        tmp_path,
        "conflict_start",
        0.0,
        [row(1, (0, 0, 0), cell_type=2)],
        types=[{"id": 2, "name": "Tumor"}],
    )
    conflict_end = write_snapshot(
        tmp_path,
        "conflict_end",
        1.0,
        [row(1, (1, 0, 0), cell_type=2)],
        types=[{"id": 2, "name": "Stroma"}],
    )
    with pytest.raises(ValueError, match="conflicting names"):
        analyze_pair(conflict_start, conflict_end, 2)


def test_name_filter_rejects_conflicting_type_names_across_frames(tmp_path):
    start = write_snapshot(
        tmp_path,
        "name_conflict_start",
        0.0,
        [row(1, (0, 0, 0), cell_type=2)],
        types=[{"id": 2, "name": "Tumor"}],
    )
    end = write_snapshot(
        tmp_path,
        "name_conflict_end",
        1.0,
        [row(1, (1, 0, 0), cell_type=2)],
        types=[{"id": 2, "name": "Stroma"}],
    )
    with pytest.raises(ValueError, match="conflicting names"):
        analyze_snapshots([start, end], "Tumor")


def test_interval_and_net_drift_records_share_key_schema(tmp_path):
    frame0 = write_snapshot(tmp_path, "schema_f0", 0.0, [row(1, (0, 0, 0))])
    frame1 = write_snapshot(tmp_path, "schema_f1", 1.0, [row(1, (1, 0, 0))])
    frame2 = write_snapshot(tmp_path, "schema_f2", 2.0, [row(1, (3, 0, 0))])
    multi = analyze_snapshots([frame0, frame1, frame2])
    expected_keys = set(multi["intervals"][0])
    assert len(multi["intervals"]) == 2
    assert all(set(interval) == expected_keys for interval in multi["intervals"])
    assert set(multi["net_drift"]) == expected_keys

    no_match_start = write_snapshot(
        tmp_path, "schema_no_match_start", 0.0, [row(1, (0, 0, 0))]
    )
    no_match_end = write_snapshot(
        tmp_path, "schema_no_match_end", 1.0, [row(1, (1, 0, 0), dead=1)]
    )
    no_match = analyze_snapshots([no_match_start, no_match_end])
    assert set(no_match["intervals"][0]) == expected_keys
    assert set(no_match["net_drift"]) == expected_keys

    empty_start = write_snapshot(tmp_path, "schema_empty_start", 0.0, [])
    empty_end = write_snapshot(tmp_path, "schema_empty_end", 1.0, [])
    empty_pair = analyze_pair(empty_start, empty_end)
    assert set(empty_pair) == expected_keys

    single = analyze_snapshots([frame0])
    assert single["intervals"] == []
    assert set(single["net_drift"]) == expected_keys


def test_empty_and_single_frame_inputs_are_defined(tmp_path):
    with pytest.raises(ValueError, match="at least one snapshot is required"):
        analyze_snapshots([])

    single = write_snapshot(tmp_path, "single", 0.0, [row(1, (0, 0, 0))])
    result = analyze_snapshots([single])
    assert len(result["frames"]) == 1
    assert result["intervals"] == []
    assert result["net_drift"]["drift_speed"] is None
    assert result["net_drift"]["undefined"] == "fewer than two distinct-time frames"
    assert result["undefined"] == "fewer than two distinct-time frames"

    empty_start = write_snapshot(tmp_path, "empty_start", 0.0, [])
    empty_end = write_snapshot(tmp_path, "empty_end", 1.0, [])
    empty_pair = analyze_pair(empty_start, empty_end)
    assert empty_pair["matched_count"] == 0
    assert empty_pair["drift_speed"] is None
    assert empty_pair["undefined"] == "no matched cells"


def test_space_and_mesh_mismatch_are_rejected(tmp_path):
    start = write_snapshot(tmp_path, "geom_start", 0.0, [row(1, (0, 0, 0))])
    space_end = write_snapshot(
        tmp_path, "space_end", 1.0, [row(1, (1, 0, 0))], space_units="mm"
    )
    with pytest.raises(ValueError, match="space units differ"):
        analyze_pair(start, space_end)

    mesh_end = write_snapshot(
        tmp_path,
        "mesh_end",
        1.0,
        [row(1, (1, 0, 0))],
        mesh={"x_coordinates": [-4.0, 4.0]},
    )
    with pytest.raises(ValueError, match="mesh geometry or mesh metadata differs"):
        analyze_pair(start, mesh_end)


def test_cli_writes_output_file(tmp_path, capsys):
    start = write_snapshot(tmp_path, "cli_start", 0.0, [row(1, (0, 0, 0))])
    end = write_snapshot(tmp_path, "cli_end", 1.0, [row(1, (3, 0, 0))])
    output = tmp_path / "drift.json"
    status = main([str(start), str(end), "--cell-type", "Default", "-o", str(output)])
    assert status == 0
    assert capsys.readouterr().out == ""
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["cell_type_filter"] == {"id": 1, "name": "Default"}
    assert payload["intervals"][0]["drift_speed"] == pytest.approx(3.0)
    assert payload["net_drift"]["drift_speed"] == pytest.approx(3.0)


@pytest.mark.parametrize("bad_dead", [math.nan, math.inf])
def test_non_finite_dead_is_rejected(tmp_path, bad_dead):
    start = write_snapshot(
        tmp_path, "dead_start", 0.0, [row(1, (0, 0, 0), dead=bad_dead)]
    )
    end = write_snapshot(tmp_path, "dead_end", 1.0, [row(1, (1, 0, 0))])
    with pytest.raises(ValueError, match="dead column contains a non-finite value"):
        analyze_pair(start, end)


def test_analyze_pair_rejects_reversed_and_equal_times(tmp_path):
    start = write_snapshot(tmp_path, "order_start", 2.0, [row(1, (0, 0, 0))])
    reversed_end = write_snapshot(tmp_path, "order_reversed", 1.0, [row(1, (1, 0, 0))])
    equal_end = write_snapshot(tmp_path, "order_equal", 2.0, [row(1, (1, 0, 0))])
    with pytest.raises(ValueError, match="strictly increasing times"):
        analyze_pair(start, reversed_end)
    with pytest.raises(ValueError, match="strictly increasing times"):
        analyze_pair(start, equal_end)


def test_analyze_snapshots_accepts_directory_and_snapshot_inputs(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    write_snapshot(run_dir, "initial", 0.0, [row(1, (0, 0, 0))])
    write_snapshot(run_dir, "output00000001", 1.0, [row(1, (1, 0, 0))])
    write_snapshot(run_dir, "final", 2.0, [row(1, (2, 0, 0))])

    from_path = analyze_snapshots(run_dir)
    assert [frame["time"] for frame in from_path["frames"]] == [0.0, 1.0, 2.0]
    assert from_path["net_drift"]["drift_speed"] == pytest.approx(1.0)

    from_str = analyze_snapshots(str(run_dir))
    assert [frame["time"] for frame in from_str["frames"]] == [0.0, 1.0, 2.0]
    assert from_str["net_drift"]["drift_speed"] == pytest.approx(1.0)

    snapshots = [Snapshot(run_dir / "initial.json"), Snapshot(run_dir / "final.json")]
    from_objects = analyze_snapshots(snapshots)
    assert [frame["time"] for frame in from_objects["frames"]] == [0.0, 2.0]
    assert from_objects["net_drift"]["drift_speed"] == pytest.approx(1.0)

    single_object = analyze_snapshots(Snapshot(run_dir / "initial.json"))
    assert [frame["time"] for frame in single_object["frames"]] == [0.0]
    assert single_object["undefined"] == "fewer than two distinct-time frames"


def test_duplicate_ids_in_end_frame_are_rejected(tmp_path):
    start = write_snapshot(tmp_path, "end_dup_start", 0.0, [row(1, (0, 0, 0))])
    end = write_snapshot(
        tmp_path,
        "end_dup_end",
        1.0,
        [row(1, (1, 0, 0)), row(1, (2, 0, 0))],
    )
    with pytest.raises(ValueError, match="duplicate cell IDs"):
        analyze_pair(start, end)


def test_unit_conversion_note_wording(tmp_path):
    recognized = analyze_snapshots(
        [
            write_snapshot(tmp_path, "known0", 0.0, [row(1, (0, 0, 0))], space_units="um", time_units="s"),
            write_snapshot(tmp_path, "known1", 1.0, [row(1, (1, 0, 0))], space_units="um", time_units="s"),
        ]
    )
    assert recognized["unit_conversion"] == (
        "native units reported; um/min conversion uses recognized unit aliases"
    )

    unrecognized = analyze_snapshots(
        [
            write_snapshot(tmp_path, "unknown0", 0.0, [row(1, (0, 0, 0))], space_units="furlong", time_units="min"),
            write_snapshot(tmp_path, "unknown1", 1.0, [row(1, (1, 0, 0))], space_units="furlong", time_units="min"),
        ]
    )
    assert unrecognized["unit_conversion"] == (
        "native units reported; um/min conversion unavailable for unrecognized units"
    )


def test_empty_string_and_boolean_cell_type_filters_are_rejected(tmp_path):
    start = write_snapshot(tmp_path, "filter_start", 0.0, [row(1, (0, 0, 0))])
    end = write_snapshot(tmp_path, "filter_end", 1.0, [row(1, (1, 0, 0))])
    with pytest.raises(ValueError, match="non-empty type name or integer id"):
        analyze_pair(start, end, "")
    with pytest.raises(ValueError, match="cell type filter must be a type name or integer id"):
        analyze_pair(start, end, True)
    with pytest.raises(ValueError, match="cell type filter must be a type name or integer id"):
        analyze_pair(start, end, False)


def test_mesh_metadata_variation_is_rejected(tmp_path):
    start = write_snapshot(tmp_path, "meta_start", 0.0, [row(1, (0, 0, 0))])
    volume_end = write_snapshot(
        tmp_path,
        "meta_volume_end",
        1.0,
        [row(1, (1, 0, 0))],
        mesh={"voxel_volume": 2000.0},
    )
    with pytest.raises(ValueError, match="mesh geometry or mesh metadata differs"):
        analyze_pair(start, volume_end)

    uniform_end = write_snapshot(
        tmp_path,
        "meta_uniform_end",
        1.0,
        [row(1, (1, 0, 0))],
        mesh={"uniform": False},
    )
    with pytest.raises(ValueError, match="mesh geometry or mesh metadata differs"):
        analyze_pair(start, uniform_end)
