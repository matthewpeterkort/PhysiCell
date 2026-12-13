"""Generate reproducible cell positions on a spherical lattice."""

import argparse
from math import ceil, pi, sqrt
from pathlib import Path
from typing import BinaryIO

import numpy as np


LATTICE_SPACING_UM = 16.0


def _ordered_sites(axis: np.ndarray, population: int) -> tuple[np.ndarray, int]:
    """Count sites by squared distance, breaking ties by x, then y, then z."""
    squared = axis * axis
    plane = (squared[:, None] + squared).ravel()
    # Every X slice uses exactly the same YZ ordering. A stable sort keeps
    # the original, lexicographic order within each circle.
    yz = np.argsort(plane, kind="stable")
    distance = plane[yz]
    circles = np.bincount(distance)
    starts = np.cumsum(circles) - circles
    within_circle = np.arange(yz.size) - starts[distance]

    shells = np.zeros(int(squared[0]) + 1, dtype=np.int64)
    for x2 in squared:
        shells[x2:] += circles[:shells.size - x2]
    ends = np.cumsum(shells)
    last = int(ends.searchsorted(population))
    if last == shells.size:
        raise ValueError("Lattice radius does not cover the requested population")
    cursor = (ends - shells)[:last + 1]

    # A flattened site number suffices to recover all three coordinates.
    dtype = np.uint32 if axis.size**3 <= 2**32 else np.uint64
    sites = np.empty(population, dtype=dtype)
    for x_index, x2 in enumerate(squared):
        if x2 > last:
            continue
        stop = distance.searchsorted(last - x2, side="right")
        destinations = cursor[x2 + distance[:stop]] + within_circle[:stop]
        # Only the final shell can be partially filled.
        keep = destinations.searchsorted(population)
        sites[destinations[:keep]] = x_index * plane.size + yz[:keep]
        cursor[x2:] += circles[:last + 1 - x2]
    return sites, last


def _write_sites(stream: BinaryIO, sites: np.ndarray, axis: np.ndarray, spacing: int) -> None:
    # Format each distinct coordinate once. Strip the zero padding from each
    # fixed-width batch before writing the ordinary, variable-length CSV.
    labels = np.array([f"{int(value) * spacing},".encode("ascii") for value in axis])
    suffix = b"spheroid\n"
    records = np.empty(min(sites.size, 262_144),
                       dtype=[("xyz", labels.dtype, 3), ("type", f"S{len(suffix)}")])
    records["type"] = suffix
    stream.write(b"x,y,z,type\n")
    for start in range(0, sites.size, records.size):
        batch = sites[start:start + records.size]
        rows = records[:batch.size]
        x, yz = np.divmod(batch, axis.size**2)
        y, z = np.divmod(yz, axis.size)
        for column, indices in enumerate((x, y, z)):
            rows["xyz"][:, column] = labels[indices]
        stream.write(rows.tobytes().translate(None, b"\0"))


def generate_lattice_csv(path: Path, population: int, spacing_um: float = LATTICE_SPACING_UM) -> float:
    """Write the nearest lattice sites to the origin and return the outer radius in µm."""
    if population < 1:
        raise ValueError("population must be positive")
    if not float(spacing_um).is_integer() or spacing_um <= 0:
        raise ValueError("lattice spacing must be a positive integer number of microns")
    radius = ceil((3.0 * population / (4.0 * pi)) ** (1.0 / 3.0)) + 4
    axis = np.arange(-radius, radius + 1, dtype=np.int32)
    sites, outer_distance = _ordered_sites(axis, population)
    with path.open("wb") as stream:
        _write_sites(stream, sites, axis, int(spacing_um))
    return sqrt(outer_distance) * spacing_um


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Path to the cell positions CSV")
    parser.add_argument("--population", required=True, type=int, help="Number of initial cells")
    parser.add_argument("--spacing-um", type=int, default=int(LATTICE_SPACING_UM))
    args = parser.parse_args()
    try:
        radius = generate_lattice_csv(args.output, args.population, args.spacing_um)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Generated {args.population} cells with an outer radius of {radius:.6f} µm")


if __name__ == "__main__":
    main()
