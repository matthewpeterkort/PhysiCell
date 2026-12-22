"""Prepare initial cells from a segmented 3D tissue sample."""

import csv
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike


def write_biopsy_cells(
    path: Path | str,
    labels: ArrayLike,
    cell_types: Mapping[int, str],
    *,
    spacing_um: tuple[float, float, float],
    origin_um: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Path:
    """Write a PhysiCell positions CSV with measured centroids and volumes.

    The label array is indexed as (z, y, x). Each positive integer identifies
    one whole cell and zero is background. Map each label to a cell definition
    name from the model. Spacing and the origin of the first voxel's lower
    corner use (x, y, z) order in micrometers.
    """
    labels = np.asarray(labels)
    if labels.ndim != 3 or labels.dtype.kind not in "iu" or np.any(labels < 0):
        raise ValueError("Biopsy labels must be a 3D array of nonnegative integers")

    spacing = np.asarray(spacing_um, dtype=float)
    origin = np.asarray(origin_um, dtype=float)
    if spacing.shape != (3,) or not np.all(np.isfinite(spacing) & (spacing > 0)):
        raise ValueError("Biopsy spacing must contain three finite positive values")
    if origin.shape != (3,) or not np.all(np.isfinite(origin)):
        raise ValueError("Biopsy origin must contain three finite values")

    indices = np.flatnonzero(labels)
    if not indices.size:
        raise ValueError("Biopsy labels contain no cells")
    ids, groups, counts = np.unique(labels.flat[indices], return_inverse=True, return_counts=True)
    missing = [label for label in ids if label not in cell_types]
    if missing:
        raise ValueError(f"No cell type for {len(missing)} biopsy labels, starting with {missing[0]}")
    types = [cell_types[label] for label in ids]
    if any(not isinstance(name, str) or not name.strip() or any(c in name for c in ',"\r\n') for name in types):
        raise ValueError("Biopsy cell type names must be nonempty and contain no CSV delimiters or quotes")

    centers = np.column_stack([
        np.bincount(groups, weights=axis) / counts
        for axis in reversed(np.unravel_index(indices, labels.shape))
    ])
    centers = origin + (centers + 0.5) * spacing
    volumes = counts * np.prod(spacing)
    if not np.all(np.isfinite(centers)) or not np.all(np.isfinite(volumes) & (volumes > 0)):
        raise ValueError("Biopsy positions and volumes must be finite with positive volumes")

    path = Path(path)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("x", "y", "z", "type", "volume"))
        for (x, y, z), name, volume in zip(centers, types, volumes, strict=True):
            writer.writerow((x, y, z, name, volume))
    return path
