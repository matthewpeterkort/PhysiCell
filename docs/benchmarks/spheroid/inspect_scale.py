"""Check a large spheroid run one frame at a time, outside the timed process."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from physicell import Snapshot


def require(condition, frame, error):
    if not condition:
        raise ValueError(f"{frame.path.name} has {error}")


def inspect(path):
    frame = Snapshot(path)
    half_extent = frame.metadata["mesh"]["bounding_box"][3]
    ids = frame.cell_column("ID")
    dead = frame.cell_column("dead")
    xyz = frame.cell_column("position")
    volumes = frame.cell_column("total_volume")
    radii = frame.cell_column("radius")
    nutrient = frame.substrate("nutrient")
    offsets, targets = frame.graph()
    count = frame.cell_count
    require(len(ids) == count and np.isfinite(ids).all(), frame, "invalid cell IDs")
    require(not count or (ids.min() >= 0 and ids.max() < 2**31), frame, "out-of-range cell IDs")
    highest = int(ids.max()) if count else -1
    seen = np.zeros(highest + 1, dtype=bool)
    living = core = near_wall = most_contacts = 0
    extent = radius = total = 0.
    batch = 500_000
    for first in range(0, count, batch):
        end = min(first + batch, count)
        rows = slice(first, end)
        indices = ids[rows].astype(np.int64)
        require((indices == ids[rows]).all(), frame, "non-integer cell IDs")
        seen[indices] = True
        live = dead[rows] == 0
        require((live | (dead[rows] == 1)).all(), frame, "invalid death flags")
        living += int(live.sum())
        positions = xyz[rows]
        for values in (positions, volumes[rows], radii[rows]):
            require(np.isfinite(values).all(), frame, "non-finite geometry")
        require((volumes[rows] >= 0).all() and (radii[rows] >= 0).all(), frame, "negative volume or radius")
        distance = np.linalg.norm(positions, axis=1)
        total += float(volumes[rows].sum())
        extreme = np.abs(positions).max(axis=1)
        near_wall += int((extreme >= half_extent - 10).sum())
        extent = max(extent, float(extreme.max()))
        radius = max(radius, float(distance.max()))
        core += int((live & (distance <= half_extent / 3)).sum())
        most_contacts = max(most_contacts, int(np.diff(offsets[first:end + 1]).max()))

    require(np.count_nonzero(seen) == count, frame, "duplicate IDs")
    require(math.isfinite(total) and np.isfinite(nutrient).all(), frame, "non-finite volume or field")
    return {
        "name": path.stem, "t": frame.simulation_time, "count": count,
        "live": living, "dead": count - living, "core": core, "near_wall_10um": near_wall,
        "max_abs": extent, "radius_max": radius, "volume": total, "max_id": highest,
        "nutrient_min": float(nutrient.min()), "nutrient_max": float(nutrient.max()),
        "nutrient_mean": float(nutrient.mean()),
        "max_contacts": most_contacts, "contacts": len(targets),
        "bytes": sum(p.stat().st_size for p in path.parent.glob(path.stem + "*")),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    root = parser.parse_args().output
    for file in [root / "initial.json", *sorted(root.glob("output*.json")), root / "final.json"]:
        print("SCALE_FRAME", json.dumps(inspect(file), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
