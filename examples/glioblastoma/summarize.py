"""Reduce the example's snapshots to daily counts and three XY projections."""

import argparse
import csv
from pathlib import Path

import numpy as np
from physicell import Snapshot

MAP_DAYS = (1, 7, 21)
XY_LIMITS = ((-900, 900), (-750, 750))


def summarize(run: Path, destination: Path) -> None:
    # The initial frame precedes injection. Numbered snapshots land at the
    # daily boundaries. The final file can be one diffusion step later.
    manifests = [run / "initial.json", *sorted(run.glob("output*.json"))]
    if len(manifests) != 22:
        raise ValueError("Expected an initial snapshot and 21 daily snapshots")
    counts, maps, positions = [], [], []
    for day, path in enumerate(manifests):
        frame = Snapshot(path)
        if frame.time_units != "min" or abs(frame.simulation_time - day * 1440) > 0.005:
            raise ValueError(f"Unexpected simulation time in {path}")
        types = frame.cell_column("cell_type")
        tumor = types == 0
        dead = frame.cell_column("dead").astype(bool)
        xyz = frame.cell_column("position")
        viable = tumor & ~dead
        if not np.isfinite(xyz).all() or not np.isfinite(frame.fields()).all():
            raise ValueError(f"Nonfinite data in {path}")
        if len(np.unique(frame.cell_column("ID"))) != frame.cell_count:
            raise ValueError(f"Duplicate cell ID in {path}")
        car = ~tumor
        if any(np.count_nonzero(types == i) != (100 if day else 0) for i in (1, 2, 3)):
            raise ValueError(f"Unexpected CAR T-cell count in {path}")
        distances = np.linalg.norm(xyz[car], axis=1)
        counts.append({
            "day": day,
            "viable_tumor": viable.sum(),
            "dying_tumor": (tumor & dead).sum(),
            "car_t": car.sum(),
            "attached": len(frame.graph("springs")[1]) // 2,
            "mean_car_distance_um": round(float(distances.mean()), 3) if day else "",
            "mean_oxygen_mmHg": round(float(frame.substrate("oxygen").mean(dtype=float)), 4),
        })
        if day in MAP_DAYS:
            # One 30 × 30 µm square per bin, integrated over the full depth.
            grid = np.histogram2d(*xyz[viable, :2].T, bins=(60, 50), range=XY_LIMITS)[0]
            if grid.sum() != viable.sum():
                raise ValueError(f"Projection excludes tumor cells in {path}")
            maps.append(grid.T.astype(np.uint32))
            positions.append(xyz[car, :2])

    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "daily.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, counts[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(counts)
    np.savez_compressed(destination / "maps.npz", day=MAP_DAYS, xy_limits=XY_LIMITS,
                        viable_tumor=maps, car_xy=positions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    summarize(args.run, args.destination)
