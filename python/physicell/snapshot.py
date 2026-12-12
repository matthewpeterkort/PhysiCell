"""Read schema-1 snapshot metadata and memory-map its MAT v4 payloads."""

from __future__ import annotations

import json
import math
from os import PathLike, fstat
from pathlib import Path
import struct
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from numpy import float64
    from numpy.typing import NDArray

_MAT_HEADER = struct.Struct("<5i")


class Snapshot:
    """A saved snapshot. Its arrays are loaded lazily as read-only NumPy views."""

    def __init__(self, manifest: str | PathLike[str]):
        self.path = Path(manifest).resolve(strict=True)
        self.metadata = json.loads(self.path.read_text(encoding="utf-8"))
        if self.metadata.get("schema_version") != 1:
            raise ValueError(f"{self.path}: unsupported PhysiCell snapshot schema version")

    @property
    def simulation_time(self) -> float:
        return self.metadata["simulation_time"]

    @property
    def time_units(self) -> str:
        return self.metadata["time_units"]

    @property
    def cell_count(self) -> int:
        return self.metadata["cells"]["count"]

    def cells(self) -> NDArray[float64]:
        """Return a matrix with one row per cell and columns described by the manifest."""
        cells = self.metadata["cells"]
        return _map_matrix(self.path.parent / cells["file"], cells["width"], cells["count"])

    def cell_column(self, name: str) -> NDArray[float64]:
        """Return a named cell column or an array of its vector components."""
        for item in self.metadata["cells"]["columns"]:
            if item["name"] == name:
                index, size = item["index"], item["size"]
                cells = self.cells()
                if index < 0 or size < 1 or index + size > cells.shape[1]:
                    raise ValueError(f"{self.path}: invalid cell column {name!r}")
                if size == 1:
                    return cells[:, index]
                return cells[:, index:index + size]
        raise KeyError(name)

    def fields(self) -> NDArray[float64]:
        """Return one row per voxel with XYZ, volume, and substrate concentrations."""
        fields = self.metadata["fields"]
        mesh = self.metadata["mesh"]
        count = math.prod(len(mesh[f"{axis}_coordinates"]) for axis in "xyz")
        width = 4 + len(fields["substrates"])
        return _map_matrix(self.path.parent / fields["file"], width, count)

    def substrate(self, name: str) -> NDArray[float64]:
        """Return the concentration of a named substrate in voxel order."""
        for item in self.metadata["fields"]["substrates"]:
            if item["name"] == name:
                index = item["index"]
                fields = self.fields()
                if not 4 <= index < fields.shape[1]:
                    raise ValueError(f"{self.path}: invalid substrate index for {name!r}")
                return fields[:, index]
        raise KeyError(name)


def _map_matrix(path: Path, width: int, count: int) -> NDArray[float64]:
    import numpy as np

    with path.open("rb") as stream:
        header = stream.read(_MAT_HEADER.size)
        if len(header) != _MAT_HEADER.size:
            raise ValueError(f"{path}: incomplete MAT v4 header")
        mode, rows, columns, imaginary, name_size = _MAT_HEADER.unpack(header)
        if mode != 0 or imaginary != 0 or rows != width or columns != count:
            raise ValueError(f"{path}: MAT v4 matrix type or shape does not match the manifest")
        offset = _MAT_HEADER.size + name_size
        dtype = np.dtype("<f8")
        if width < 1 or count < 0 or name_size < 1 or (
            offset + width * count * dtype.itemsize != fstat(stream.fileno()).st_size
        ):
            raise ValueError(f"{path}: MAT v4 size does not match its header")
        if count == 0:
            empty = np.empty((0, width), dtype=dtype)
            empty.flags.writeable = False
            return empty
        return np.memmap(stream, dtype=dtype, mode="r", offset=offset, shape=(count, width))
