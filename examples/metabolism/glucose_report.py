"""Summarize glucose in saved PhysiCell snapshots as CSV."""

import argparse
import csv
import math
import re
import sys
from pathlib import Path

import numpy as np
from physicell import Snapshot


def snapshots(directory):
    paths = sorted(
        (path for path in directory.glob("output*.json") if re.fullmatch(r"output[0-9]+", path.stem)),
        key=lambda path: int(path.stem.removeprefix("output")),
    )
    paths.extend([directory / "final.json", directory / "initial.json"])
    frames = [Snapshot(path) for path in paths if path.is_file()]
    if not frames:
        raise ValueError(f"{directory}: no snapshot manifests found")
    # Prefer the initial and final snapshots over numbered snapshots at the same time.
    by_time = {frame.simulation_time: frame for frame in frames}
    return [by_time[time] for time in sorted(by_time)]


def glucose_rows(directory, *, center=(0, 0, 0), radius=None, uptake_only=False):
    frames = snapshots(directory)
    if uptake_only and not (directory / "initial.json").is_file():
        raise ValueError("--uptake-only requires initial.json for the starting glucose amount")
    mesh = frames[0].mesh
    if mesh.units not in {"micron", "um", "µm", "μm"}:
        raise ValueError("Glucose reporting requires mesh coordinates in microns")

    if radius is not None:
        if not math.isfinite(radius) or radius <= 0 or not all(map(math.isfinite, center)):
            raise ValueError("The spheroid radius must be positive and its geometry must be finite")
        x, y, z = [(np.asarray(axis) - origin) ** 2 for axis, origin in zip(mesh.coordinates, center)]
        distance_squared = (z[:, None, None] + y[None, :, None] + x[None, None, :]).ravel()
        core = distance_squared <= (radius / 2) ** 2
        rim = (distance_squared <= radius**2) & ~core
        if not core.any() or not rim.any():
            raise ValueError("The specified spheroid needs at least one voxel center in both the core and rim")

    initial_amount = None
    for frame in frames:
        if frame.mesh != mesh or frame.time_units != "min":
            raise ValueError(f"{frame.path}: expected the same mesh and simulation time in minutes")
        units = next((entry.units for entry in frame.substrates if entry.name == "glucose"), None)
        if units not in {"mM", "uM", "µM", "μM"}:
            raise ValueError(f"{frame.path}: expected glucose in mM or µM")
        scale = 1 if units == "mM" else 0.001
        glucose = frame.substrate("glucose")
        # A cubic micron of 1 mM glucose contains 0.001 fmol.
        voxel_volumes = frame.fields()[:, 3] if frame.metadata["schema_version"] == 1 else None
        if voxel_volumes is None:
            amount = np.sum(glucose, dtype=np.float64) * mesh.voxel_volume * scale / 1000
        else:
            amount = np.dot(glucose.astype(np.float64), voxel_volumes) * scale / 1000
        rate = np.sum(frame.cell_column("metabolic_uptake_glucose"), dtype=np.float64)
        row = [frame.simulation_time, amount, rate]
        if radius is not None:
            for region in (core, rim):
                weights = None if voxel_volumes is None else voxel_volumes[region]
                row.append(np.average(glucose[region], weights=weights) * scale)
        if uptake_only:
            if initial_amount is None:
                if frame.path.name != "initial.json":
                    raise ValueError("initial.json must be the first snapshot in an uptake-only report")
                initial_amount = amount
            row.append(initial_amount - amount)
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="run directory containing saved snapshots")
    parser.add_argument("--radius", type=float, help="fixed spheroid radius in microns")
    parser.add_argument("--center", type=float, nargs=3, default=(0, 0, 0), metavar=("X", "Y", "Z"))
    parser.add_argument("--uptake-only", action="store_true",
                        help="report cumulative uptake for runs where glucose changes only through cellular uptake")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    columns = ["time_min", "extracellular_glucose_fmol", "last_step_glucose_uptake_fmol_per_min"]
    if args.radius is not None:
        columns.extend(["core_glucose_mM", "rim_glucose_mM"])
    if args.uptake_only:
        columns.append("cumulative_glucose_uptake_fmol")
    try:
        rows = glucose_rows(args.run_dir, center=args.center, radius=args.radius, uptake_only=args.uptake_only)
        writer.writerow(columns)
        writer.writerows(rows)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
