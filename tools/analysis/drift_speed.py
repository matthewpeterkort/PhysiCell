#!/usr/bin/env python3
"""Read-only matched-cohort drift-speed analysis for PhysiCell snapshots."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from physicell import Snapshot

SCHEMA = 1

SPACE_TO_UM = {
    "nm": 1e-3,
    "nanometer": 1e-3,
    "nanometers": 1e-3,
    "um": 1.0,
    "µm": 1.0,
    "μm": 1.0,
    "micron": 1.0,
    "microns": 1.0,
    "micrometer": 1.0,
    "micrometers": 1.0,
    "mm": 1e3,
    "millimeter": 1e3,
    "millimeters": 1e3,
    "cm": 1e4,
    "centimeter": 1e4,
    "centimeters": 1e4,
    "m": 1e6,
    "meter": 1e6,
    "meters": 1e6,
}
TIME_TO_MIN = {
    "s": 1.0 / 60.0,
    "sec": 1.0 / 60.0,
    "second": 1.0 / 60.0,
    "seconds": 1.0 / 60.0,
    "min": 1.0,
    "minute": 1.0,
    "minutes": 1.0,
    "h": 60.0,
    "hr": 60.0,
    "hour": 60.0,
    "hours": 60.0,
    "d": 1440.0,
    "day": 1440.0,
    "days": 1440.0,
}


def _normalize_unit(unit):
    return str(unit).strip().lower()


def _unit_scale(unit, table):
    return table.get(_normalize_unit(unit))


def _speed_um_per_min(value, space_units, time_units):
    if value is None:
        return None
    space_scale = _unit_scale(space_units, SPACE_TO_UM)
    time_scale = _unit_scale(time_units, TIME_TO_MIN)
    if space_scale is None or time_scale is None:
        return None
    return value * space_scale / time_scale


def _unit_conversion_note(space_units, time_units):
    if _unit_scale(space_units, SPACE_TO_UM) is None or _unit_scale(time_units, TIME_TO_MIN) is None:
        return "native units reported; um/min conversion unavailable for unrecognized units"
    return "native units reported; um/min conversion uses recognized unit aliases"


def _as_snapshot(value):
    if isinstance(value, Snapshot):
        return value
    return Snapshot(value)


def _discover_snapshots(inputs):
    paths = []
    for item in inputs:
        path = Path(item)
        if not path.exists():
            raise ValueError(f"{path}: snapshot path does not exist")
        if path.is_dir():
            initial = path / "initial.json"
            final = path / "final.json"
            numbered = sorted(
                (p for p in path.glob("output*.json") if re.fullmatch(r"output[0-9]+", p.stem)),
                key=lambda p: int(p.stem[6:]),
            )
            found = [p for p in (initial, *numbered, final) if p.is_file()]
            if not found:
                raise ValueError(f"{path}: no initial/outputN/final snapshot manifests found")
            paths.extend(found)
        else:
            paths.append(path)
    if not paths:
        raise ValueError("at least one snapshot manifest is required")
    return paths


def _resolve_numeric_cell_type(snapshots, type_id):
    names = set()
    for snapshot in snapshots:
        name = snapshot.cell_types.get(type_id)
        if name is not None:
            names.add(name)
    if not names:
        choices = sorted(
            {
                int(other_id)
                for snapshot in snapshots
                for other_id in snapshot.cell_types
            }
        )
        ids = ", ".join(str(other_id) for other_id in choices) or "none"
        raise ValueError(f"unknown cell type id {type_id}; available ids: {ids}")
    if len(names) > 1:
        raise ValueError(
            f"cell type id {type_id} has conflicting names across snapshots: {sorted(names)}"
        )
    return next(iter(names))


def _resolve_cell_type(snapshots, cell_type):
    if cell_type is None:
        return None, None
    if isinstance(cell_type, bool):
        raise ValueError("cell type filter must be a type name or integer id")
    if isinstance(cell_type, (int, np.integer)):
        type_id = int(cell_type)
        return type_id, _resolve_numeric_cell_type(snapshots, type_id)
    if not isinstance(cell_type, str) or not cell_type:
        raise ValueError("cell type filter must be a non-empty type name or integer id")
    matches = {}
    names_by_id = {}
    available = set()
    known_ids = set()
    for snapshot in snapshots:
        for raw_id, name in snapshot.cell_types.items():
            type_id = int(raw_id)
            known_ids.add(type_id)
            available.add(name)
            names_by_id.setdefault(type_id, set()).add(name)
            if name == cell_type:
                matches.setdefault(type_id, name)
    numeric_id = None
    try:
        numeric_id = int(cell_type)
    except ValueError:
        pass
    if len(matches) == 1:
        type_id, name = next(iter(matches.items()))
        if len(names_by_id[type_id]) > 1:
            raise ValueError(
                f"cell type id {type_id} has conflicting names across snapshots: {sorted(names_by_id[type_id])}"
            )
        if numeric_id is not None and numeric_id != type_id and numeric_id in known_ids:
            raise ValueError(
                f"cell type filter {cell_type!r} matches both a name (id {type_id}) and id {numeric_id}"
            )
        return type_id, name
    if len(matches) > 1:
        raise ValueError(f"cell type name {cell_type!r} maps to multiple ids: {sorted(matches)}")
    if numeric_id is not None:
        return numeric_id, _resolve_numeric_cell_type(snapshots, numeric_id)
    choices = ", ".join(sorted(available)) or "none"
    raise ValueError(f"unknown cell type {cell_type!r}; available types: {choices}")


def _validate_compatible(first, second):
    if first.time_units != second.time_units:
        raise ValueError(
            f"{first.path} and {second.path}: time units differ "
            f"({first.time_units!r} != {second.time_units!r})"
        )
    if first.space_units != second.space_units:
        raise ValueError(
            f"{first.path} and {second.path}: space units differ "
            f"({first.space_units!r} != {second.space_units!r})"
        )
    if first.mesh != second.mesh:
        raise ValueError(f"{first.path} and {second.path}: mesh geometry or mesh metadata differs")


def _finite_time(snapshot):
    try:
        time = float(snapshot.simulation_time)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{snapshot.path}: simulation_time must be finite") from error
    if not math.isfinite(time):
        raise ValueError(f"{snapshot.path}: simulation_time must be finite")
    return time


def _read_frame(snapshot, cell_type_id):
    time = _finite_time(snapshot)
    count = snapshot.cell_count
    ids = np.asarray(snapshot.cell_column("ID"))
    if ids.shape != (count,):
        raise ValueError(f"{snapshot.path}: ID column must have one scalar per cell")
    invalid_id_message = (
        f"{snapshot.path}: ID column must contain non-negative integer values representable as uint64"
    )
    if ids.dtype.kind == "u":
        pass
    elif ids.dtype.kind == "f":
        if (
            not np.isfinite(ids).all()
            or not np.equal(ids, np.floor(ids)).all()
            or (ids < 0).any()
            or (ids >= 2**64).any()
        ):
            raise ValueError(invalid_id_message)
        ids = ids.astype(np.uint64)
    elif ids.dtype.kind == "i":
        if (ids < 0).any():
            raise ValueError(invalid_id_message)
        ids = ids.astype(np.uint64)
    else:
        raise ValueError(invalid_id_message)
    if len(np.unique(ids)) != count:
        raise ValueError(f"{snapshot.path}: duplicate cell IDs make matched-ID drift undefined")

    position = np.asarray(snapshot.cell_column("position"), dtype=np.float64)
    if position.shape != (count, 3):
        raise ValueError(f"{snapshot.path}: position column must have three components per cell")
    dead = np.asarray(snapshot.cell_column("dead"), dtype=np.float64)
    if dead.shape != (count,):
        raise ValueError(f"{snapshot.path}: dead column must have one scalar per cell")
    if not np.isfinite(dead).all():
        raise ValueError(f"{snapshot.path}: dead column contains a non-finite value")

    cell_types = None
    if cell_type_id is not None:
        try:
            cell_types = np.asarray(snapshot.cell_column("cell_type"), dtype=np.float64)
        except KeyError as error:
            raise ValueError(
                f"{snapshot.path}: cell_type column is required for a cell-type filter"
            ) from error
        if cell_types.shape != (count,):
            raise ValueError(f"{snapshot.path}: cell_type column must have one scalar per cell")

    return {
        "snapshot": snapshot,
        "path": str(snapshot.path),
        "time": time,
        "ids": ids,
        "index": {int(cell_id): row for row, cell_id in enumerate(ids)},
        "position": position,
        "dead": dead != 0,
        "cell_types": cell_types,
    }


def _empty_interval(first, second, dt, cell_type_id, counts):
    first_snapshot = first["snapshot"]
    return {
        "time_start": first["time"],
        "time_end": second["time"],
        "dt": dt,
        "time_units": first_snapshot.time_units,
        "space_units": first_snapshot.space_units,
        "drift_speed_units": f"{first_snapshot.space_units}/{first_snapshot.time_units}",
        "cell_type_id": cell_type_id,
        "matched_count": 0,
        "matched_count_detail": "cells with matching exact ID, live, type-compatible when filtered, finite positions",
        "present_both_count": 0,
        "excluded": counts,
        "mean_displacement": None,
        "mean_displacement_units": first_snapshot.space_units,
        "drift_vector": None,
        "drift_speed": None,
        "mean_displacement_magnitude": None,
        "mean_path_speed": None,
        "coherence_ratio": None,
        "drift_speed_um_per_min": None,
        "undefined": "no matched cells",
    }


def _pair_result(first, second, cell_type_id):
    if second["time"] <= first["time"]:
        raise ValueError(
            f"{first['path']} and {second['path']}: comparison requires strictly increasing times"
        )
    _validate_compatible(first["snapshot"], second["snapshot"])
    dt = second["time"] - first["time"]

    ids_first = first["ids"]
    ids_second = second["ids"]
    ids_first_set = set(map(int, ids_first))
    ids_second_set = set(map(int, ids_second))
    common = sorted(ids_first_set & ids_second_set)

    absent_from_start = len(ids_second_set - ids_first_set)
    absent_from_end = len(ids_first_set - ids_second_set)
    absent = absent_from_start + absent_from_end
    dead_count = 0
    type_count = 0
    non_finite_count = 0
    displacement = []

    for cell_id in common:
        i = first["index"][cell_id]
        j = second["index"][cell_id]
        if first["dead"][i] or second["dead"][j]:
            dead_count += 1
            continue
        if cell_type_id is not None:
            type_first = first["cell_types"][i]
            type_second = second["cell_types"][j]
            if not (
                math.isfinite(type_first)
                and math.isfinite(type_second)
                and type_first == cell_type_id
                and type_second == cell_type_id
            ):
                type_count += 1
                continue
        p0 = first["position"][i]
        p1 = second["position"][j]
        if not (np.isfinite(p0).all() and np.isfinite(p1).all()):
            non_finite_count += 1
            continue
        displacement.append(p1 - p0)

    counts = {
        "absent": absent,
        "absent_in_start_frame": absent_from_start,
        "absent_in_end_frame": absent_from_end,
        "dead": dead_count,
        "cell_type": type_count,
        "non_finite_position": non_finite_count,
        "total": absent + dead_count + type_count + non_finite_count,
    }
    matched = len(displacement)
    if matched == 0:
        result = _empty_interval(first, second, dt, cell_type_id, counts)
        result["present_both_count"] = len(common)
        return result

    displacements = np.asarray(displacement, dtype=np.float64)
    mean_displacement = displacements.mean(axis=0)
    mean_magnitude = float(np.linalg.norm(mean_displacement))
    drift_speed = mean_magnitude / dt
    mean_path = float(np.linalg.norm(displacements, axis=1).mean())
    coherence = mean_magnitude / mean_path if mean_path > 0 else None
    first_snapshot = first["snapshot"]
    return {
        "time_start": first["time"],
        "time_end": second["time"],
        "dt": dt,
        "time_units": first_snapshot.time_units,
        "space_units": first_snapshot.space_units,
        "drift_speed_units": f"{first_snapshot.space_units}/{first_snapshot.time_units}",
        "cell_type_id": cell_type_id,
        "matched_count": matched,
        "matched_count_detail": "cells with matching exact ID, live, type-compatible when filtered, finite positions",
        "present_both_count": len(common),
        "excluded": counts,
        "mean_displacement": mean_displacement.tolist(),
        "mean_displacement_units": first_snapshot.space_units,
        "drift_vector": (mean_displacement / dt).tolist(),
        "drift_speed": drift_speed,
        "mean_displacement_magnitude": mean_magnitude,
        "mean_path_speed": mean_path / dt,
        "coherence_ratio": coherence,
        "drift_speed_um_per_min": _speed_um_per_min(
            drift_speed, first_snapshot.space_units, first_snapshot.time_units
        ),
        "undefined": None,
    }


def analyze_pair(start, end, cell_type=None):
    """Analyze one interval between two snapshots (paths or Snapshot objects)."""
    first_snap = _as_snapshot(start)
    second_snap = _as_snapshot(end)
    _finite_time(first_snap)
    _finite_time(second_snap)
    type_id, _ = _resolve_cell_type((first_snap, second_snap), cell_type)
    first = _read_frame(first_snap, type_id)
    second = _read_frame(second_snap, type_id)
    return _pair_result(first, second, type_id)


def analyze_snapshots(inputs, cell_type=None):
    """Analyze consecutive distinct-time snapshots and the overall net window."""
    if isinstance(inputs, (str, Path, Snapshot)):
        inputs = [inputs]
    snapshot_objects = []
    for item in inputs:
        if isinstance(item, Snapshot):
            snapshot_objects.append(item)
        elif isinstance(item, Path) and item.exists() and item.is_dir():
            snapshot_objects.extend(Snapshot(path) for path in _discover_snapshots([item]))
        elif isinstance(item, str):
            path = Path(item)
            if path.exists() and path.is_dir():
                snapshot_objects.extend(Snapshot(child) for child in _discover_snapshots([path]))
            else:
                snapshot_objects.append(Snapshot(item))
        else:
            snapshot_objects.append(_as_snapshot(item))
    if not snapshot_objects:
        raise ValueError("at least one snapshot is required")

    for snapshot in snapshot_objects:
        _finite_time(snapshot)

    ordered = sorted(
        enumerate(snapshot_objects),
        key=lambda pair: (float(pair[1].simulation_time), pair[0]),
    )
    kept = []
    skipped = []
    seen_times = set()
    for _, snapshot in ordered:
        time = float(snapshot.simulation_time)
        if time in seen_times:
            skipped.append(
                {
                    "path": str(snapshot.path),
                    "time": time,
                    "reason": "duplicate simulation_time; frame skipped for interval calculation",
                }
            )
            continue
        seen_times.add(time)
        kept.append(snapshot)

    type_id, type_name = _resolve_cell_type(kept, cell_type)
    frames = [_read_frame(snapshot, type_id) for snapshot in kept]
    intervals = [
        _pair_result(first, second, type_id)
        for first, second in zip(frames, frames[1:])
    ]

    if len(frames) >= 2:
        net_drift = _pair_result(frames[0], frames[-1], type_id)
    else:
        only_snapshot = frames[0]["snapshot"]
        net_drift = {
            "time_start": frames[0]["time"],
            "time_end": frames[0]["time"],
            "dt": 0.0,
            "time_units": only_snapshot.time_units,
            "space_units": only_snapshot.space_units,
            "drift_speed_units": f"{only_snapshot.space_units}/{only_snapshot.time_units}",
            "cell_type_id": type_id,
            "matched_count": 0,
            "matched_count_detail": "cells with matching exact ID, live, type-compatible when filtered, finite positions",
            "present_both_count": 0,
            "excluded": {
                "absent": 0,
                "absent_in_start_frame": 0,
                "absent_in_end_frame": 0,
                "dead": 0,
                "cell_type": 0,
                "non_finite_position": 0,
                "total": 0,
            },
            "mean_displacement": None,
            "mean_displacement_units": only_snapshot.space_units,
            "drift_vector": None,
            "drift_speed": None,
            "mean_displacement_magnitude": None,
            "mean_path_speed": None,
            "coherence_ratio": None,
            "drift_speed_um_per_min": None,
            "undefined": "fewer than two distinct-time frames",
        }

    first_snapshot = frames[0]["snapshot"]
    root_undefined = None
    if len(frames) < 2:
        root_undefined = "fewer than two distinct-time frames"
    elif net_drift["matched_count"] == 0:
        root_undefined = net_drift["undefined"]

    return {
        "schema_version": SCHEMA,
        "assumptions": {
            "metric": "drift speed = norm(mean endpoint displacement) / dt over a matched-ID cohort",
            "cohort": (
                "cells with the same exact ID in both frames, live in both frames, "
                "matching the optional cell type in both frames, and finite positions in both frames"
            ),
            "displacement": "direct endpoint difference in 3D world Cartesian position; no projection or wrapping",
            "velocity_column": "the saved velocity column is never read or used",
            "weighting": "unweighted mean of matched cell-center displacements",
            "intervals": "computed between consecutive distinct-time frames; duplicate-time frames are skipped",
            "net_drift": "direct comparison of the first and last distinct-time frames, not an average of interval speeds",
            "units": "native snapshot space_units per time_units; um/min conversion only for recognized units",
        },
        "space_units": first_snapshot.space_units,
        "time_units": first_snapshot.time_units,
        "drift_speed_units": f"{first_snapshot.space_units}/{first_snapshot.time_units}",
        "unit_conversion": _unit_conversion_note(first_snapshot.space_units, first_snapshot.time_units),
        "cell_type_filter": (
            {"id": type_id, "name": type_name} if type_id is not None else None
        ),
        "frames": [
            {"path": frame["path"], "time": frame["time"], "cell_count": int(len(frame["ids"]))}
            for frame in frames
        ],
        "skipped_frames": skipped,
        "intervals": intervals,
        "net_drift": net_drift,
        "undefined": root_undefined,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "snapshots",
        nargs="+",
        type=Path,
        help="snapshot JSON manifests or run directories (initial/outputN/final)",
    )
    parser.add_argument(
        "--cell-type",
        help="optional cell type name or integer ID; matched cells must have this type in both frames",
    )
    parser.add_argument("-o", "--output", type=Path, help="write JSON to this file instead of stdout")
    args = parser.parse_args(argv)
    try:
        paths = _discover_snapshots(args.snapshots)
        result = analyze_snapshots([Snapshot(path) for path in paths], args.cell_type)
        text = json.dumps(result, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
        return 0
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
