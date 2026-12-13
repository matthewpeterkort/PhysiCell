"""Read snapshot manifests and map their numeric payloads."""

from __future__ import annotations

import json
import math
import struct
from os import PathLike, fstat
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from numpy import float64, uint32, uint64
    from numpy.typing import NDArray

_MAT_HEADER = struct.Struct("<5i")
_BATCH_COUNT = struct.Struct("<I")
_DENSE_BATCH = 2**32 - 1


class Snapshot:
    """A saved snapshot with read-only NumPy access to its cells and fields."""

    def __init__(self, manifest: str | PathLike[str]):
        self.path = Path(manifest).resolve(strict=True)
        self.metadata = json.loads(self.path.read_text(encoding="utf-8"))
        if self.metadata.get("schema_version") not in (1, 2, 3):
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
        self._validate_id_columns()
        return self._cells_matrix()

    def _cells_matrix(self) -> NDArray[float64]:
        dense, shared, stored = self._cell_storage()
        if not shared:
            return stored
        import numpy as np

        rows = np.empty((self.cell_count, len(dense) + len(shared)), dtype="<f8")
        rows[:, dense] = stored
        for batch, values in self._shared_batches(dense, stored, list(range(len(shared)))):
            rows[batch, shared] = values
        rows.flags.writeable = False
        return rows

    def cell_column(self, name: str) -> NDArray[float64] | NDArray[uint64]:
        """Return a named cell column or an array of its vector components."""
        if name == "ID":
            return self.cell_ids()
        values = self._cell_column_values(name)
        if name == "attack_target":
            self.cell_id_column(name)
        return values

    def cell_ids(self) -> NDArray[uint64]:
        """Return stable cell IDs as exact, read-only uint64 values."""
        return self.cell_id_column("ID")

    def cell_id_column(self, name: str) -> NDArray[uint64]:
        """Return an exact ID-valued column. Missing attack targets use uint64 max."""
        if name not in ("ID", "attack_target"):
            raise KeyError(name)
        values = self._cell_column_values(name)
        exact = self.metadata["cells"].get("exact_ids", {})
        if not isinstance(exact, dict) or any(key not in ("ID", "attack_target") for key in exact):
            raise ValueError(f"{self.path}: invalid exact ID metadata")
        layout = exact.get(name)
        if name == "ID":
            if layout is None:
                return _legacy_ids(values, name, self.path)
            if not isinstance(layout, dict) or not isinstance(layout.get("file"), str):
                raise ValueError(f"{self.path}: invalid exact cell ID metadata")
            return _mapped_cell_ids(self.path.parent / layout["file"], layout, values, self.cell_count, self.path)
        if layout is None:
            return _legacy_ids(values, name, self.path)
        if not isinstance(layout, dict) or not isinstance(layout.get("file"), str):
            raise ValueError(f"{self.path}: invalid exact attack target metadata")
        return _mapped_attack_target_ids(self.path.parent / layout["file"], layout, values, self.cell_count, self.path)

    def _validate_id_columns(self) -> None:
        self.cell_ids()
        if any(item.get("name") == "attack_target" for item in self.metadata["cells"]["columns"]):
            self.cell_id_column("attack_target")

    def _cell_column_values(self, name: str) -> NDArray[float64]:
        for item in self.metadata["cells"]["columns"]:
            if item["name"] == name:
                index, size = item["index"], item["size"]
                if index < 0 or size < 1 or index + size > self.metadata["cells"]["width"]:
                    raise ValueError(f"{self.path}: invalid cell column {name!r}")
                dense, shared, stored = self._cell_storage()
                indices = range(index, index + size)
                if all(col in dense for col in indices):
                    first = dense.index(index)
                    columns = stored[:, first:first + size]
                elif all(col in shared for col in indices):
                    import numpy as np

                    columns = np.empty((self.cell_count, size), dtype="<f8")
                    requested = [shared.index(col) for col in indices]
                    for batch, values in self._shared_batches(dense, stored, requested):
                        columns[batch] = values
                    columns.flags.writeable = False
                else:
                    columns = self._cells_matrix()[:, index:index + size]
                return columns[:, 0] if size == 1 else columns
        raise KeyError(name)

    def _cell_storage(self):
        cells = self.metadata["cells"]
        shared = cells.get("profiles", cells.get("type_defaults", {})).get("columns", [])
        if shared != sorted(set(shared)) or any(not 0 <= col < cells["width"] for col in shared):
            raise ValueError(f"{self.path}: invalid shared cell columns")
        dense = [col for col in range(cells["width"]) if col not in shared]
        return dense, shared, _map_matrix(self.path.parent / cells["file"], len(dense), cells["count"])

    def _profile_batches(self, layout, requested):
        import numpy as np

        path = self.path.parent / layout["file"]
        count = layout["count"]
        width = len(layout["columns"])
        index_offset = count * width * 8
        if (layout.get("layout") != "rows-f64-le-then-indices-u32-le"
                or not 1 <= count <= self.cell_count
                or path.stat().st_size != index_offset + self.cell_count * 4):
            raise ValueError(f"{path}: cell profiles do not match the manifest")
        table = np.memmap(path, dtype="<f8", mode="r", shape=(count, width))
        indices = np.memmap(path, dtype="<u4", mode="r", offset=index_offset, shape=(self.cell_count,))
        columns = table if len(requested) == width else table[:, requested]
        batch_size = max(1, (1024 * 1024) // (len(requested) * 8))
        for start in range(0, self.cell_count, batch_size):
            batch = slice(start, min(start + batch_size, self.cell_count))
            rows = indices[batch]
            if (rows >= count).any():
                raise ValueError(f"{path}: invalid cell profile index")
            yield batch, columns[rows]

    def _shared_batches(self, dense, stored, requested):
        import numpy as np

        cells = self.metadata["cells"]
        if "profiles" in cells:
            yield from self._profile_batches(cells["profiles"], requested)
            return
        layout = cells["type_defaults"]
        path = self.path.parent / layout["file"]
        width = len(layout["columns"])
        batch_size = layout["rows_per_batch"]
        if batch_size < 1:
            raise ValueError(f"{path}: invalid cell batch size")
        type_ids = np.asarray([item["id"] for item in cells["types"]])
        type_column = next(item["index"] for item in cells["columns"] if item["name"] == "cell_type")
        row_type = stored[:, dense.index(type_column)]
        order = np.argsort(type_ids)
        sorted_ids = type_ids[order]

        lookup = np.full(width, -1, dtype=np.intp)
        lookup[requested] = np.arange(len(requested))
        with path.open("rb") as stream:
            def read(nbytes):
                value = stream.read(nbytes)
                if len(value) != nbytes:
                    raise ValueError(f"{path}: truncated cell defaults payload")
                return value

            defaults = np.frombuffer(read(len(type_ids) * width * 8), "<f8").reshape(len(type_ids), width)
            defaults = defaults[:, requested]
            for start in range(0, len(stored), batch_size):
                stop = min(start + batch_size, len(stored))
                size = (stop - start) * width
                overrides, = _BATCH_COUNT.unpack(read(_BATCH_COUNT.size))
                if overrides == _DENSE_BATCH:
                    block = np.frombuffer(read(size * 8), "<f8").reshape(stop - start, width)
                    yield slice(start, stop), block[:, requested]
                    continue
                if overrides > size:
                    raise ValueError(f"{path}: invalid cell override count")
                offsets = np.frombuffer(read(overrides * 4), "<u4")
                values = np.frombuffer(read(overrides * 8), "<f8")
                if (offsets >= size).any() or (offsets[1:] <= offsets[:-1]).any():
                    raise ValueError(f"{path}: invalid cell override offsets")
                ids = row_type[start:stop]
                ranks = np.searchsorted(sorted_ids, ids)
                if (ranks >= len(sorted_ids)).any() or not np.array_equal(sorted_ids[ranks], ids):
                    raise ValueError(f"{path}: unknown cell type")
                block = defaults[order[ranks]]
                columns = lookup[offsets % width]
                keep = columns >= 0
                block[offsets[keep] // width, columns[keep]] = values[keep]
                yield slice(start, stop), block
            if stream.read(1):
                raise ValueError(f"{path}: unexpected cell defaults data")

    def fields(self) -> NDArray[float64]:
        """Return one row per voxel with XYZ, volume, and substrate concentrations."""
        fields = self.metadata["fields"]
        mesh = self.metadata["mesh"]
        count = math.prod(len(mesh[f"{axis}_coordinates"]) for axis in "xyz")
        width = 4 + len(fields["substrates"])
        if self.metadata["schema_version"] >= 2:
            import numpy as np

            x, y, z = (mesh[f"{axis}_coordinates"] for axis in "xyz")
            values = self._concentrations(count)
            rows = np.empty((count, width), dtype="<f8")
            grid = rows.reshape(len(z), len(y), len(x), width)
            grid[..., 0] = np.asarray(x)[None, None, :]
            grid[..., 1] = np.asarray(y)[None, :, None]
            grid[..., 2] = np.asarray(z)[:, None, None]
            grid[..., 3] = mesh["voxel_volume"]
            rows[:, 4:] = values
            rows.flags.writeable = False
            return rows
        return _map_matrix(self.path.parent / fields["file"], width, count)

    def substrate(self, name: str) -> NDArray[float64]:
        """Return the concentration of a named substrate in voxel order."""
        for item in self.metadata["fields"]["substrates"]:
            if item["name"] == name:
                index = item["index"]
                if not 4 <= index < 4 + len(self.metadata["fields"]["substrates"]):
                    raise ValueError(f"{self.path}: invalid substrate index for {name!r}")
                if self.metadata["schema_version"] >= 2:
                    mesh = self.metadata["mesh"]
                    count = math.prod(len(mesh[f"{axis}_coordinates"]) for axis in "xyz")
                    return self._concentrations(count)[:, index - 4]
                return self.fields()[:, index]
        raise KeyError(name)

    def _concentrations(self, count: int) -> NDArray[float64]:
        import numpy as np

        fields = self.metadata["fields"]
        path = self.path.parent / fields["file"]
        width = len(fields["substrates"])
        layout = fields.get("layout")
        stored = 1 if layout == "uniform-f64-le" else count
        with path.open("rb") as stream:
            if (layout not in ("uniform-f64-le", "substrate-major-f64-le", "voxel-major-f64-le")
                    or count < 1 or width < 1 or fstat(stream.fileno()).st_size != 8 * stored * width):
                raise ValueError(f"{path}: concentration payload does not match the manifest")
            if layout == "uniform-f64-le":
                values = np.memmap(stream, dtype="<f8", mode="r", shape=(width,))
                return np.broadcast_to(values, (count, width))
            if layout == "substrate-major-f64-le":
                return np.memmap(stream, dtype="<f8", mode="r", shape=(width, count)).T
            return np.memmap(stream, dtype="<f8", mode="r", shape=(count, width))

    def graph(self, name: str = "neighbors") -> tuple[NDArray[uint32], NDArray[uint32]]:
        """Return read-only CSR offsets and target rows in the cell matrix.

        For row i, targets[offsets[i]:offsets[i+1]] preserves the recorded
        traversal order. Index cell_column("ID") with these rows for stable IDs.
        """
        import numpy as np

        filename = self.metadata["graphs"][name]
        if self.metadata["schema_version"] < 3:
            return self._text_graph(self.path.parent / filename)
        if self.metadata.get("graph_layout") != "csr-slots-u32-le":
            raise ValueError(f"{self.path}: unsupported graph layout")
        if filename is None:
            return np.broadcast_to(np.uint32(0), self.cell_count + 1), np.frombuffer(b"", "<u4")
        path = self.path.parent / filename
        with path.open("rb") as stream:
            size = fstat(stream.fileno()).st_size
            if size % 4 or size < (self.cell_count + 1) * 4:
                raise ValueError(f"{path}: invalid graph length")
            data = np.memmap(stream, dtype="<u4", mode="r")
        offsets, targets = data[:self.cell_count + 1], data[self.cell_count + 1:]
        if offsets[0] != 0 or offsets[-1] != len(targets):
            raise ValueError(f"{path}: invalid graph offsets")
        # Keep temporary arrays bounded when validating large graphs.
        chunk = 1 << 20
        for start in range(0, self.cell_count, chunk):
            block = offsets[start:start + chunk + 1]
            if (block[1:] < block[:-1]).any():
                raise ValueError(f"{path}: nonmonotonic graph offsets")
        for start in range(0, len(targets), chunk):
            if (targets[start:start + chunk] >= self.cell_count).any():
                raise ValueError(f"{path}: invalid graph target")
        return offsets, targets

    def _text_graph(self, path: Path) -> tuple[NDArray[uint32], NDArray[uint32]]:
        from array import array

        import numpy as np

        ids = self.cell_column("ID")
        slots = {int(cell_id): slot for slot, cell_id in enumerate(ids)}
        edges = array("I")
        offsets = np.zeros(self.cell_count + 1, dtype=np.uint32)
        rows = 0
        with path.open(encoding="ascii") as stream:
            for rows, line in enumerate(stream, 1):
                source, values = line.split(":", 1)
                if rows > len(ids) or int(source) != ids[rows - 1]:
                    raise ValueError(f"{path}: graph rows disagree with cell IDs")
                if values.strip():
                    try:
                        edges.extend(slots[int(v)] for v in values.split(","))
                    except KeyError as error:
                        raise ValueError(f"{path}: unknown graph target") from error
                offsets[rows] = len(edges)
        if rows != self.cell_count:
            raise ValueError(f"{path}: incomplete graph")
        targets = np.asarray(edges, dtype=np.uint32)
        offsets.flags.writeable = targets.flags.writeable = False
        return offsets, targets


_MAX_EXACT_FLOAT_ID = 1 << 53
_NO_TARGET_ID = (1 << 64) - 1
_ID_BATCH_ROWS = 65_536


def _legacy_ids(values, name: str, manifest: Path):
    import numpy as np

    result = np.empty(len(values), dtype="<u8")
    for first in range(0, len(values), _ID_BATCH_ROWS):
        stop = min(first + _ID_BATCH_ROWS, len(values))
        block = values[first:stop]
        missing = block == -1.0 if name == "attack_target" else np.zeros(len(block), dtype=bool)
        valid = ~missing
        if ((~np.isfinite(block) & valid).any() or (block[valid] < 0).any()
                or (block[valid] > _MAX_EXACT_FLOAT_ID).any()
                or (block[valid] != np.floor(block[valid])).any()):
            raise ValueError(f"{manifest}: legacy {name} values are not provably exact integers")
        target = result[first:stop]
        target[missing] = _NO_TARGET_ID
        target[valid] = block[valid].astype("<u8")
    result.flags.writeable = False
    return result


def _mapped_cell_ids(path: Path, layout, values, count: int, manifest: Path):
    import numpy as np

    if (not isinstance(layout, dict) or layout.get("layout") != "u64-le"
            or layout.get("count") != count or path.stat().st_size != count * 8):
        raise ValueError(f"{path}: exact cell ID payload does not match the manifest")
    if count == 0:
        ids = np.empty(0, dtype="<u8")
    else:
        ids = np.memmap(path, dtype="<u8", mode="r", shape=(count,))
    for first in range(0, count, _ID_BATCH_ROWS):
        stop = min(first + _ID_BATCH_ROWS, count)
        id_block = ids[first:stop]
        matrix_block = values[first:stop]
        if (id_block == _NO_TARGET_ID).any():
            raise ValueError(f"{path}: reserved cell ID in exact payload")
        high = id_block > _MAX_EXACT_FLOAT_ID
        if not np.array_equal(np.isnan(matrix_block), high):
            raise ValueError(f"{manifest}: ID matrix does not mark inexact values")
        if not np.array_equal(matrix_block[~high], id_block[~high].astype("<f8")):
            raise ValueError(f"{manifest}: ID matrix disagrees with exact ID payload")
    ids.flags.writeable = False
    return ids


def _mapped_attack_target_ids(path: Path, layout, values, count: int, manifest: Path):
    import numpy as np

    target_count = layout.get("count") if isinstance(layout, dict) else None
    record_dtype = np.dtype({"names": ["row", "id"], "formats": ["<u4", "<u8"],
                             "offsets": [0, 4], "itemsize": 12})
    if (not isinstance(layout, dict) or layout.get("layout") != "row-u32-id-u64-le"
            or not isinstance(target_count, int) or target_count < 1
            or path.stat().st_size != target_count * record_dtype.itemsize):
        raise ValueError(f"{path}: exact attack target payload does not match the manifest")
    records = np.memmap(path, dtype=record_dtype, mode="r", shape=(target_count,))
    rows, ids = records["row"], records["id"]
    if ((rows >= count).any() or (rows[1:] <= rows[:-1]).any()
            or (ids <= _MAX_EXACT_FLOAT_ID).any() or (ids == _NO_TARGET_ID).any()):
        raise ValueError(f"{path}: invalid exact attack target records")

    result = np.empty(count, dtype="<u8")
    for first in range(0, count, _ID_BATCH_ROWS):
        stop = min(first + _ID_BATCH_ROWS, count)
        block = values[first:stop]
        record_first = np.searchsorted(rows, first, side="left")
        record_stop = np.searchsorted(rows, stop, side="left")
        high_rows = rows[record_first:record_stop]
        if not np.array_equal(np.flatnonzero(np.isnan(block)) + first, high_rows):
            raise ValueError(f"{manifest}: attack target matrix does not mark inexact values")
        missing = block == -1.0
        normal = ~np.isnan(block) & ~missing
        if ((~np.isfinite(block) & ~np.isnan(block)).any() or (block[normal] < 0).any()
                or (block[normal] > _MAX_EXACT_FLOAT_ID).any()
                or (block[normal] != np.floor(block[normal])).any()):
            raise ValueError(f"{manifest}: attack target matrix contains an inexact ID")
        output = result[first:stop]
        output[missing] = _NO_TARGET_ID
        output[normal] = block[normal].astype("<u8")
        output[high_rows.astype(np.intp) - first] = ids[record_first:record_stop]
    result.flags.writeable = False
    return result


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
