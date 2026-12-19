"""Geometric spheroid readouts from saved PhysiCell snapshots.

Observation definitions are explicit: equatorial slab or 2-D projection, outer
radius by equivalent area of the convex hull of cell disks, inhibited boundary
where the live cycling fraction crosses 20%, necrotic radius from dead cells in
the serialized necrosis model (code 101), and hypoxic radius from the oxygen
field at 1.32% O2. These are observation utilities, not calibrated biological
mechanisms.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from physicell import Snapshot

CYCLING_PHASES = {0: {0, 1}, 1: {2}, 2: {4, 10, 11}, 5: {14}, 6: {4, 10, 12, 13}, 7: {17}}
NECROSIS_CODE = 101
DEFAULT_OXYGEN_THRESHOLD_PERCENT = 1.32
DEFAULT_NORMOXIA_O2_MM = 0.2
DEFAULT_NORMOXIA_O2_PERCENT = 21.0
DEFAULT_CYCLING_THRESHOLD = 0.20


def _convex_hull(points):
    ordered = sorted(set(map(tuple, np.asarray(points, dtype=float))))
    if len(ordered) <= 1:
        return np.asarray(ordered)
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower = []
    for point in ordered:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper = []
    for point in reversed(ordered):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    return np.asarray(lower[:-1] + upper[:-1])


def _hull_area(points):
    hull = _convex_hull(points)
    if len(hull) < 3:
        return 0.0
    x, y = hull[:, 0], hull[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def region_radius(xy, radii, *, center=None, circle_segments=24):
    xy = np.asarray(xy, dtype=float)
    radii = np.asarray(radii, dtype=float)
    if xy.size == 0:
        return 0.0
    if center is not None:
        xy = xy - np.asarray(center, dtype=float)[:2]
    else:
        xy = xy - xy.mean(axis=0)
    if len(xy) == 1:
        return float(radii[0])
    angles = np.linspace(0.0, 2.0 * math.pi, circle_segments, endpoint=False)
    circle = np.column_stack([np.cos(angles), np.sin(angles)])
    points = (xy[:, None, :] + radii[:, None, None] * circle[None, :, :]).reshape(-1, 2)
    return math.sqrt(_hull_area(points) / math.pi)


def cycling_mask(dead, cycle_model, current_phase):
    dead = np.asarray(dead, dtype=float)
    alive = dead <= 0.0
    if cycle_model is None or current_phase is None:
        return np.zeros(len(dead), dtype=bool)
    model = np.asarray(cycle_model, dtype=float)
    phase = np.asarray(current_phase, dtype=float)
    result = np.zeros(len(dead), dtype=bool)
    for code, allowed in CYCLING_PHASES.items():
        result |= (model == code) & np.isin(phase, list(allowed))
    return result & alive


def inhibited_radius(radial_distance, live, cycling, outer_radius=None, *,
                     threshold=DEFAULT_CYCLING_THRESHOLD, bins=20):
    live = np.asarray(live, dtype=bool)
    cycling = np.asarray(cycling, dtype=bool)
    values = np.asarray(radial_distance, dtype=float)
    if not live.any():
        return 0.0
    if outer_radius is None:
        outer_radius = float(np.max(values[live]))
    if outer_radius <= 0.0:
        return 0.0
    edges = np.linspace(0.0, outer_radius, max(2, bins) + 1)
    centers, fractions = [], []
    for index in range(len(edges) - 1):
        if index == len(edges) - 2:
            selected = live & (values >= edges[index]) & (values <= edges[index + 1])
        else:
            selected = live & (values >= edges[index]) & (values < edges[index + 1])
        if not selected.any():
            continue
        centers.append(0.5 * (edges[index] + edges[index + 1]))
        fractions.append(float(np.mean(cycling[selected])))
    if not centers:
        return 0.0
    if fractions[0] >= threshold:
        return 0.0
    for left in range(len(centers) - 1):
        f0, f1 = fractions[left], fractions[left + 1]
        if f0 < threshold <= f1:
            fraction = (threshold - f0) / (f1 - f0)
            return float(centers[left] + fraction * (centers[left + 1] - centers[left]))
    return 0.0


def necrotic_radius(xy, radii, dead, cycle_model, center):
    mask = (np.asarray(dead, dtype=float) > 0) & (
        np.asarray(cycle_model, dtype=float) == NECROSIS_CODE
    )
    if not mask.any():
        return 0.0
    relative = np.asarray(xy, dtype=float)[mask] - np.asarray(center, dtype=float)
    return float(np.max(np.hypot(relative[:, 0], relative[:, 1]) + np.asarray(radii)[mask]))


def oxygen_percent(values, units, *, normoxia_o2_mM=DEFAULT_NORMOXIA_O2_MM,
                   normoxia_o2_percent=DEFAULT_NORMOXIA_O2_PERCENT):
    values = np.asarray(values, dtype=float)
    unit = units.strip().lower()
    if unit in {"%", "percent", "% o2", "%o2"}:
        return values
    if unit in {"mm", "millimolar"}:
        return values * normoxia_o2_percent / normoxia_o2_mM
    if unit in {"um", "µm", "μm", "micromolar"}:
        return values * 1e-3 * normoxia_o2_percent / normoxia_o2_mM
    raise ValueError(f"unsupported oxygen units: {units!r}")


def hypoxic_radius_from_fields(fields, oxygen_column, center, *, z_center=0.0,
                               slice_half_width_um=None,
                               threshold_percent=DEFAULT_OXYGEN_THRESHOLD_PERCENT,
                               normoxia_o2_mM=DEFAULT_NORMOXIA_O2_MM,
                               normoxia_o2_percent=DEFAULT_NORMOXIA_O2_PERCENT,
                               units="mM", bins=20):
    fields = np.asarray(fields, dtype=float)
    if len(fields) == 0:
        return 0.0
    selected = np.ones(len(fields), dtype=bool)
    if slice_half_width_um is not None:
        if slice_half_width_um <= 0:
            raise ValueError("slice_half_width_um must be positive")
        selected &= np.abs(fields[:, 2] - z_center) <= slice_half_width_um
    if not selected.any():
        return 0.0
    r = np.hypot(fields[selected, 0] - center[0], fields[selected, 1] - center[1])
    oxygen = oxygen_percent(fields[selected, oxygen_column], units,
                            normoxia_o2_mM=normoxia_o2_mM,
                            normoxia_o2_percent=normoxia_o2_percent)
    max_radius = float(r.max()) if r.size else 0.0
    if max_radius <= 0.0:
        return 0.0
    edges = np.linspace(0.0, max_radius, max(2, bins) + 1)
    centers, medians = [], []
    for index in range(len(edges) - 1):
        if index == len(edges) - 2:
            in_bin = (r >= edges[index]) & (r <= edges[index + 1])
        else:
            in_bin = (r >= edges[index]) & (r < edges[index + 1])
        if not in_bin.any():
            continue
        centers.append(0.5 * (edges[index] + edges[index + 1]))
        medians.append(float(np.median(oxygen[in_bin])))
    if not centers:
        return 0.0
    if medians[0] >= threshold_percent:
        return 0.0
    for left in range(len(centers) - 1):
        low, high = medians[left], medians[left + 1]
        if low < threshold_percent <= high:
            fraction = (threshold_percent - low) / (high - low)
            return float(centers[left] + fraction * (centers[left + 1] - centers[left]))
    return float(max_radius)


hypoxic_radius = hypoxic_radius_from_fields


def _has_column(snapshot, name):
    return any(item.get("name") == name for item in snapshot.metadata["cells"]["columns"])


def _hypoxic_radius(snapshot, center, *, threshold_percent, normoxia_o2_mM,
                    normoxia_o2_percent, slice_half_width_um, bins):
    match = next((item for item in snapshot.substrates if item.name.lower() == "oxygen"), None)
    if match is None:
        return None
    substrate = next(item for item in snapshot.metadata["fields"]["substrates"]
                     if item["name"] == match.name)
    column = 4 + int(substrate.get("index", 4)) - 4
    return hypoxic_radius_from_fields(
        snapshot.fields(), column, center[:2], z_center=center[2],
        slice_half_width_um=slice_half_width_um,
        threshold_percent=threshold_percent,
        normoxia_o2_mM=normoxia_o2_mM,
        normoxia_o2_percent=normoxia_o2_percent,
        units=match.units or "mM", bins=bins,
    )


def read_snapshot(snapshot, *, center=None, slice_half_width_um=None,
                  oxygen_threshold_percent=DEFAULT_OXYGEN_THRESHOLD_PERCENT,
                  normoxia_o2_mM=DEFAULT_NORMOXIA_O2_MM,
                  normoxia_o2_percent=DEFAULT_NORMOXIA_O2_PERCENT,
                  cycling_threshold=DEFAULT_CYCLING_THRESHOLD,
                  radial_bins=20):
    if slice_half_width_um is not None and slice_half_width_um <= 0:
        raise ValueError("slice_half_width_um must be positive")
    positions = np.asarray(snapshot.cell_column("position"), dtype=float)
    count = len(positions)
    if count == 0:
        return {
            "time_min": snapshot.simulation_time, "cell_count": 0,
            "selected_cell_count": 0, "live_count": 0, "necrotic_cell_count": 0,
            "center_x_um": 0.0, "center_y_um": 0.0, "center_z_um": 0.0,
            "outer_radius_um": 0.0, "inhibited_radius_um": 0.0,
            "necrotic_radius_um": 0.0, "hypoxic_radius_um": None,
        }
    radii = (np.asarray(snapshot.cell_column("radius"), dtype=float)
             if _has_column(snapshot, "radius") else np.zeros(count))
    dead = (np.asarray(snapshot.cell_column("dead"), dtype=float)
            if _has_column(snapshot, "dead") else np.zeros(count))
    cycle_model = (np.asarray(snapshot.cell_column("cycle_model"), dtype=float)
                   if _has_column(snapshot, "cycle_model") else None)
    phase = (np.asarray(snapshot.cell_column("current_phase"), dtype=float)
             if _has_column(snapshot, "current_phase") else None)
    z_mid = float(np.median(positions[:, 2]))
    if center is not None:
        center_xyz = (float(center[0]), float(center[1]), float(center[2]))
    else:
        center_xyz = (float(positions[:, 0].mean()), float(positions[:, 1].mean()), z_mid)
    selected = np.ones(count, dtype=bool)
    if slice_half_width_um is not None:
        selected = np.abs(positions[:, 2] - center_xyz[2]) <= slice_half_width_um
        if not selected.any():
            raise ValueError("equatorial slice contains no cells")
    positions = positions[selected]
    radii = radii[selected]
    dead = dead[selected]
    if cycle_model is not None:
        cycle_model = cycle_model[selected]
    if phase is not None:
        phase = phase[selected]
    xy = positions[:, :2]
    outer = region_radius(xy, radii, center=center_xyz[:2])
    radial = np.hypot(xy[:, 0] - center_xyz[0], xy[:, 1] - center_xyz[1])
    live = dead <= 0.0
    cycling = cycling_mask(dead, cycle_model, phase)
    inhibited = inhibited_radius(radial, live, cycling, outer,
                                threshold=cycling_threshold, bins=radial_bins)
    if cycle_model is not None:
        necrotic_mask = (dead > 0.0) & (cycle_model == NECROSIS_CODE)
    else:
        necrotic_mask = np.zeros(len(dead), dtype=bool)
    necrotic = (necrotic_radius(xy, radii, dead, cycle_model, center_xyz[:2])
                if necrotic_mask.any() else 0.0)
    hypoxic = _hypoxic_radius(
        snapshot, center_xyz, threshold_percent=oxygen_threshold_percent,
        normoxia_o2_mM=normoxia_o2_mM, normoxia_o2_percent=normoxia_o2_percent,
        slice_half_width_um=slice_half_width_um, bins=radial_bins,
    )
    return {
        "time_min": snapshot.simulation_time,
        "cell_count": int(count), "selected_cell_count": int(len(positions)),
        "live_count": int(np.sum(live)), "necrotic_cell_count": int(np.sum(necrotic_mask)),
        "outer_radius_um": float(outer), "inhibited_radius_um": float(inhibited),
        "necrotic_radius_um": float(necrotic),
        "hypoxic_radius_um": None if hypoxic is None else float(hypoxic),
        "center_x_um": float(center_xyz[0]), "center_y_um": float(center_xyz[1]),
        "center_z_um": float(center_xyz[2]),
    }


def snapshots(directory):
    paths = sorted(
        (path for path in Path(directory).glob("output*.json")
         if re.fullmatch(r"output[0-9]+", path.stem)),
        key=lambda path: int(path.stem.removeprefix("output")),
    )
    paths.extend([Path(directory) / "final.json", Path(directory) / "initial.json"])
    frames = [Snapshot(path) for path in paths if path.is_file()]
    if not frames:
        raise ValueError(f"{directory}: no snapshot manifests found")
    by_time = {frame.simulation_time: frame for frame in frames}
    return [by_time[time] for time in sorted(by_time)]


def read_run(directory, **kwargs):
    return [read_snapshot(frame, **kwargs) for frame in snapshots(directory)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--slice-half-width-um", type=float, default=None)
    parser.add_argument("--center", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    rows = read_run(args.run_dir, center=tuple(args.center) if args.center else None,
                    slice_half_width_um=args.slice_half_width_um)
    columns = ["time_min", "cell_count", "selected_cell_count", "live_count",
               "necrotic_cell_count", "center_x_um", "center_y_um", "center_z_um",
               "outer_radius_um", "inhibited_radius_um", "necrotic_radius_um",
               "hypoxic_radius_um"]
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: row[key] for key in columns})
    print(json.dumps(rows, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
