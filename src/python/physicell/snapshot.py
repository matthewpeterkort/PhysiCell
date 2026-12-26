"""Read snapshot manifests and map their numeric payloads."""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from operator import index
from os import PathLike, fstat
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from numpy import float32, float64, uint32, uint64
    from numpy.typing import NDArray

_MAT_HEADER = struct.Struct("<5i")
_BATCH_COUNT = struct.Struct("<I")
_DENSE_BATCH = 2**32 - 1
_SCALAR_TYPES = {
    "f32-le": {"dtype": "<f4", "size": 4, "mat_mode": 10, "exact_id_max": 1 << 24},
    "f64-le": {"dtype": "<f8", "size": 8, "mat_mode": 0, "exact_id_max": 1 << 53},
}


@dataclass(frozen=True)
class SnapshotMesh:
    bounding_box: tuple[float, ...]
    coordinates: tuple[tuple[float, ...], ...]
    voxel_volume: float
    units: str
    uniform: bool


@dataclass(frozen=True)
class SnapshotSubstrate:
    name: str
    units: str


class Snapshot:
    """A saved snapshot with read-only NumPy access to its cells and fields."""

    def __init__(self, manifest: str | PathLike[str]):
        self.path = Path(manifest).resolve(strict=True)
        self.metadata = json.loads(self.path.read_text(encoding="utf-8"))
        version = self.metadata.get("schema_version") if isinstance(self.metadata, dict) else None
        if type(version) is not int or version not in (1, 2, 3, 4, 5):
            raise ValueError(f"{self.path}: unsupported PhysiCell snapshot schema version")

        cells = self.metadata.get("cells")
        if (not isinstance(cells, dict)
                or type(cells.get("count")) is not int or not 0 <= cells["count"] < 2**31
                or type(cells.get("width")) is not int or not 1 <= cells["width"] < 2**31):
            raise ValueError(f"{self.path}: invalid cell dimensions")

        if version == 5:
            totals = self.metadata.get("resident_flux_totals")
            if not isinstance(totals, dict) or any(
                not isinstance(pair, dict) or pair.keys() != {"rate_fmol_per_min", "extent_fmol"}
                or any(type(x) not in (int, float) or not math.isfinite(x) for x in pair.values())
                for pair in totals.values()
            ):
                raise ValueError(f"{self.path}: invalid resident flux totals")
            for col in self.metadata["cells"]["columns"]:
                if col["name"].startswith(("chemical_rate_", "chemical_extent_")) and col["name"].split("_", 2)[2] not in totals:
                    raise ValueError(f"{self.path}: missing total for {col['name']}")

    def flux_totals(self):
        """Sum over resident cells only. Removed extents have their own ledger."""
        if self.metadata["schema_version"] == 5:
            return {key: dict(pair) for key, pair in self.metadata["resident_flux_totals"].items()}
        result = {}
        for col in self.metadata["cells"]["columns"]:
            name = col["name"]
            if name.startswith(("chemical_rate_", "chemical_extent_")):
                _, kind, reaction = name.split("_", 2)
                unit = "rate_fmol_per_min" if kind == "rate" else "extent_fmol"
                result.setdefault(reaction, {})[unit] = float(self.cell_column(name).sum(dtype=float)) if self.cell_count else 0.
        return result

    @property
    def simulation_time(self) -> float:
        return self.metadata["simulation_time"]

    @property
    def time_units(self) -> str:
        return self.metadata["time_units"]

    @property
    def cell_count(self) -> int:
        return self.metadata["cells"]["count"]

    @property
    def space_units(self) -> str:
        return self.metadata["mesh"].get("units", "")

    @property
    def mesh(self) -> SnapshotMesh:
        mesh = self.metadata["mesh"]
        bounds = tuple(mesh["bounding_box"])
        coords = tuple(tuple(mesh[f"{axis}_coordinates"]) for axis in "xyz")
        if len(bounds) != 6 or not all(map(math.isfinite, bounds)):
            raise ValueError(f"{self.path}: invalid mesh bounding box")
        if any(not axis or not all(map(math.isfinite, axis)) for axis in coords):
            raise ValueError(f"{self.path}: invalid mesh coordinates")
        if "column_fraction" in self.metadata.get("well_fluid", {}):
            volume = self.metadata["well_fluid"]["volume_ml"] * 1e12 / math.prod(map(len, coords))
        elif self.metadata["schema_version"] == 1 and "voxel_volume" not in mesh:
            # Legacy field matrices store XYZ and volume before the substrates.
            volume = self.fields()[0, 3]
        else:
            volume = mesh["voxel_volume"]
        return SnapshotMesh(bounds, coords, float(volume), self.space_units, mesh.get("uniform", False))

    @property
    def lineage(self):
        """Read exact founder IDs, parent IDs and generations in cell row order."""
        import numpy as np

        path = self.path.parent / self.metadata["cells"]["lineage"]
        dtype = np.dtype([("founder", "<u8"), ("parent", "<u8"), ("generation", "<u8")])
        with path.open("rb") as stream:
            if fstat(stream.fileno()).st_size != self.cell_count * dtype.itemsize:
                raise ValueError(f"{path}: lineage size does not match the snapshot")
            if self.cell_count:
                return np.memmap(stream, dtype=dtype, mode="r", shape=(self.cell_count,))
            empty = np.empty(0, dtype=dtype)
            empty.flags.writeable = False
            return empty

    @property
    def substrates(self) -> tuple[SnapshotSubstrate, ...]:
        return tuple(SnapshotSubstrate(item["name"], item.get("units", ""))
                     for item in self.metadata["fields"]["substrates"])

    def liquid_columns(self):
        """Return x-fastest fractions of liquid volume or None for a uniform well."""
        import numpy as np

        fractions = self.metadata.get("well_fluid", {}).get("column_fraction")
        if fractions is None:
            return None
        nx, ny, _ = map(len, self.mesh.coordinates)
        weights = np.asarray(fractions, dtype=np.float64)
        if (weights.shape != (nx * ny,) or (weights < 0).any()
                or not math.isclose(float(weights.sum()), 1, rel_tol=1e-8)):
            raise ValueError(f"{self.path}: invalid liquid volume map")
        return weights

    def cell_liquid_columns(self):
        """Exact x-fastest wet column per cell, or None for older and uniform wells."""
        import numpy as np

        layout = self.metadata.get("well_fluid", {}).get("cell_columns")
        if layout is None:
            return None
        weights = self.liquid_columns()
        if weights is None or layout.get("layout") != "u32-le-v1":
            raise ValueError(f"{self.path}: invalid wet column layout")
        path = self.path.parent / layout["file"]
        with path.open("rb") as stream:
            if fstat(stream.fileno()).st_size != 4 * self.cell_count:
                raise ValueError(f"{path}: wet column count differs from cell count")
            columns = np.fromfile(stream, dtype="<u4", count=self.cell_count)
        if len(columns) != self.cell_count or (columns >= len(weights)).any() or (weights[columns] <= 0).any():
            raise ValueError(f"{path}: invalid wet column for a resident cell")
        columns.flags.writeable = False
        return columns

    def voxel_volumes_um3(self):
        """One volume per field voxel in µm³. Dry locations have zero capacity."""
        import numpy as np

        nx, ny, nz = map(len, self.mesh.coordinates)
        weights = self.liquid_columns()
        if weights is None:
            return np.broadcast_to(float(self.mesh.voxel_volume), nx * ny * nz)
        return np.tile(weights, nz) * (self.metadata["well_fluid"]["volume_ml"] * 1e12 / nz)

    def well_mask(self, x_um, y_um):
        """Evaluate the wet floor at broadcastable world-coordinate arrays."""
        import numpy as np

        x, y = np.broadcast_arrays(np.asarray(x_um, dtype=float), np.asarray(y_um, dtype=float))
        bounds = self.mesh.bounding_box
        nx, ny, _ = map(len, self.mesh.coordinates)
        inside = (x >= bounds[0]) & (x < bounds[3]) & (y >= bounds[1]) & (y < bounds[4])
        weights = self.liquid_columns()
        if weights is not None:
            ix = np.clip(((x - bounds[0]) * nx / (bounds[3] - bounds[0])).astype(int), 0, nx - 1)
            iy = np.clip(((y - bounds[1]) * ny / (bounds[4] - bounds[1])).astype(int), 0, ny - 1)
            inside &= weights[iy * nx + ix] > 0
            disk = self.metadata["well_fluid"].get("disk")
            if disk:
                u, v = disk["center_um"]
                inside &= (x - u)**2 + (y - v)**2 <= disk["radius_um"]**2
        return inside

    def extracellular_fmol(self):
        """Read per-column bound and lost amounts and per-voxel signed extents in fmol."""
        import numpy as np

        chemistry = self.metadata.get("well_fluid", {}).get("chemistry")
        if chemistry is None:
            return {}
        if chemistry["layout"] != "plate-then-extent-f64-le-v1":
            raise ValueError("Unsupported extracellular chemistry format")
        nx, ny, nz = map(len, self.mesh.coordinates)
        plane, count = nx * ny, nx * ny * nz
        sites, channels = chemistry["sites"], chemistry["channels"]
        start = 2 * plane * len(sites)
        expected = start + count * len(channels)
        path = self.path.parent / chemistry["file"]
        if (not expected or len(set((*sites, *channels))) != len(sites) + len(channels)
                or path.stat().st_size != 8 * expected):
            raise ValueError("Inconsistent extracellular chemistry layout")
        payload = np.memmap(path, dtype="<f8", mode="r", shape=(expected,))
        wall = payload[:start].reshape(len(sites), plane, 2)
        changes = payload[start:].reshape(len(channels), count)
        return {"surface_bound": {key: wall[i, :, 0] for i, key in enumerate(sites)},
                "surface_lost": {key: wall[i, :, 1] for i, key in enumerate(sites)},
                "extracellular_extent": dict(zip(channels, changes, strict=True))}

    def well_material_fmol(self) -> dict[str, dict[str, float]]:
        """Sum field and cellular amounts and return the committed removal ledger.

        Reaction extents describe turnover. They are not an extra material pool.
        """
        import numpy as np

        scales = {"mM": 1e-3, "uM": 1e-6, "µM": 1e-6, "μM": 1e-6, "nM": 1e-9}
        volumes = self.voxel_volumes_um3() if "column_fraction" in self.metadata.get("well_fluid", {}) else None

        def weighted_sum(name):
            data = self.substrate(name)
            if volumes is None:
                return np.sum(data, dtype=np.float64) * self.mesh.voxel_volume
            return np.dot(data, volumes)

        bath = {
            substrate.name: float(weighted_sum(substrate.name) * scales[substrate.units])
            for substrate in self.substrates if substrate.units in scales
        }
        columns = [
            row["name"] for row in self.metadata["cells"]["columns"]
            if row["name"].startswith(("chemical_pool_", "intracellular_"))
            or (self.metadata["schema_version"] != 5 and row["name"].startswith("chemical_extent_"))
            or row["name"] in {"dna_nucleotide", "dna_analog"}
        ]
        membrane = [i for i, name in enumerate(columns) if name.startswith("intracellular_")]
        intracellular = [i for i, name in enumerate(columns) if not name.startswith("intracellular_")]
        totals = np.zeros(len(columns))
        if self.cell_count and columns:
            for _, block in self.iter_cell_blocks([("total_volume", 1), *((name, 1) for name in columns)]):
                values = block[:, 1:]
                totals[intracellular] += values[:, intracellular].sum(axis=0)
                if membrane:
                    totals[membrane] += (block[:, :1] * 1e-3 * values[:, membrane]).sum(axis=0)
        amounts = {}
        extents = {"chemical_extent_" + name: float(pair["extent_fmol"])
                   for name, pair in self.metadata.get("resident_flux_totals", {}).items()}
        for name, amount in zip(columns, totals, strict=True):
            if name.startswith("intracellular_"):
                name = "membrane_" + name.removeprefix("intracellular_")
            target = extents if name.startswith("chemical_extent_") else amounts
            target[name] = float(amount)
        if self.cell_count:
            pools = [key for key in columns if key.startswith("chemical_pool_")]
            for column in self.metadata["cells"]["columns"]:
                name = column["name"]
                if name.startswith("repair_carrier_"):
                    index = int(name.removeprefix("repair_carrier_").split(".", 1)[0])
                    amounts[pools[index]] += float(self.cell_column(name).sum(dtype=np.float64))
        if self.cell_count and any(c["name"] == "repair_free_index" for c in self.metadata["cells"]["columns"]):
            names = [k for k in columns if k.startswith("chemical_pool_")]
            names += ["membrane_" + substrate.name for substrate in self.substrates]
            for column in self.metadata["cells"]["columns"]:
                if column["name"].startswith("fork_aux_index_"):
                    indices = self.cell_column(column["name"])
                    low = self.cell_column(column["name"].replace("_index_", "_remainder_"))
                    for index in np.unique(indices):
                        if index >= 0:
                            amounts[names[int(index)]] += float(low[indices == index].sum(dtype=np.float64))
            for role in ("free", "product"):
                indices = self.cell_column(f"repair_{role}_index")
                low = self.cell_column(f"repair_{role}_remainder")
                for index in np.unique(indices):
                    if index >= 0:
                        key = names[int(index)]
                        amounts[key] = amounts.get(key, 0) + float(low[indices == index].sum(dtype=np.float64))
            for role, key in (("natural", "dna_nucleotide"), ("analog", "dna_analog")):
                amounts[key] += float(self.cell_column(f"repair_{role}_remainder").sum(dtype=np.float64))
        retained = self.metadata.get("removed_chemistry_fmol", {})
        for name in retained:
            if name.startswith("membrane_"):
                amounts.setdefault(name, 0.0)
        result = {"field": bath, "intracellular": amounts, "reaction_extent": extents, "removed": dict(retained)}
        for kind, columns in self.extracellular_fmol().items():
            result[kind] = {key: float(column.sum(dtype=np.float64)) for key, column in columns.items()}
        return result

    @property
    def cell_types(self) -> dict[int, str]:
        return {item["id"]: item["name"] for item in self.metadata["cells"]["types"]}

    @property
    def graph_names(self) -> tuple[str, ...]:
        return tuple(name for name, payload in self.metadata.get("graphs", {}).items() if payload is not None)

    def _scalar_format(self):
        scalar_type = self.metadata["cells"].get("scalar_type", "f64-le")
        try:
            return _SCALAR_TYPES[scalar_type]
        except (KeyError, TypeError) as error:
            raise ValueError(f"{self.path}: unsupported cell scalar type") from error

    def cells(self) -> NDArray[float32] | NDArray[float64]:
        """Return a matrix with one row per cell and columns described by the manifest."""
        self._validate_id_columns()
        return self._cells_matrix()

    def _cells_matrix(self) -> NDArray[float32] | NDArray[float64]:
        dense, shared, stored = self._cell_storage()
        if not shared:
            return stored
        import numpy as np

        rows = np.empty((self.cell_count, len(dense) + len(shared)), dtype=self._scalar_format()["dtype"])
        rows[:, dense] = stored
        for batch, values in self._shared_batches(dense, stored, list(range(len(shared)))):
            rows[batch, shared] = values
        rows.flags.writeable = False
        return rows

    def cell_column(self, name: str) -> NDArray[float32] | NDArray[float64] | NDArray[uint64]:
        """Return a named cell column or an array of its vector components."""
        if name in ("ID", "attack_target"):
            return self._exact_id_column(name)
        return self._cell_column_values(name)

    def _exact_id_column(self, name: str) -> NDArray[uint64]:
        values = self._cell_column_values(name)
        max_exact = self._scalar_format()["exact_id_max"]
        exact = self.metadata["cells"].get("exact_ids", {})
        if not isinstance(exact, dict) or any(key not in ("ID", "attack_target") for key in exact):
            raise ValueError(f"{self.path}: invalid exact ID metadata")
        layout = exact.get(name)
        if layout is None:
            return _legacy_ids(values, name, self.path, max_exact)
        if not isinstance(layout, dict) or not isinstance(layout.get("file"), str):
            label = "cell ID" if name == "ID" else "attack target"
            raise ValueError(f"{self.path}: invalid exact {label} metadata")
        read = _mapped_cell_ids if name == "ID" else _mapped_attack_target_ids
        return read(self.path.parent / layout["file"], layout, values, self.cell_count, self.path, max_exact)

    def _validate_id_columns(self) -> None:
        self._exact_id_column("ID")
        if any(item.get("name") == "attack_target" for item in self.metadata["cells"]["columns"]):
            self._exact_id_column("attack_target")

    def _cell_column_indices(self, name: str) -> range:
        cells = self.metadata["cells"]
        for item in cells["columns"]:
            if item["name"] == name:
                index, size = item["index"], item["size"]
                if (type(index) is not int or type(size) is not int
                        or index < 0 or size < 1 or index + size > cells["width"]
                        or (name in ("ID", "attack_target") and size != 1)):
                    raise ValueError(f"{self.path}: invalid cell column {name!r}")
                return range(index, index + size)
        raise KeyError(name)

    def _cell_column_values(self, name: str) -> NDArray[float32] | NDArray[float64]:
        indices = self._cell_column_indices(name)
        dense, shared, stored = self._cell_storage()
        size = len(indices)
        if all(col in dense for col in indices):
            first = dense.index(indices.start)
            columns = stored[:, first:first + size]
        elif all(col in shared for col in indices):
            import numpy as np

            columns = np.empty((self.cell_count, size), dtype=self._scalar_format()["dtype"])
            requested = [shared.index(col) for col in indices]
            for batch, values in self._shared_batches(dense, stored, requested):
                columns[batch] = values
            columns.flags.writeable = False
        else:
            columns = self._cells_matrix()[:, indices.start:indices.stop]
        return columns[:, 0] if size == 1 else columns

    def iter_cell_blocks(self, columns, *, block_rows: int = 8192):
        """Yield row slices and read-only numeric matrices for (name, width) pairs.

        Each matrix has at most block_rows rows. Use cell_column for exact IDs.
        """
        import numpy as np

        block_rows = index(block_rows)
        if block_rows <= 0:
            raise ValueError("block_rows must be positive")
        dense, shared, stored = self._cell_storage()
        indices = []
        for name, size in columns:
            if name in ("ID", "attack_target"):
                raise ValueError(f"Use cell_column({name!r}) for exact IDs")
            try:
                columns = self._cell_column_indices(name)
            except KeyError as error:
                raise ValueError(f"{self.path}: required cell column {name!r} is missing") from error
            if len(columns) != size:
                raise ValueError(f"{self.path}: {name} must have {size} component(s)")
            indices.extend(columns)
        shared_indices = [col for col in indices if col in shared]
        shared_position = {col: i for i, col in enumerate(shared_indices)}
        dense_position = {col: i for i, col in enumerate(dense)}
        if shared_indices:
            batches = self._shared_batches(dense, stored, [shared.index(col) for col in shared_indices], block_rows)
        else:
            batches = (
                (slice(start, min(start + block_rows, self.cell_count)), None)
                for start in range(0, self.cell_count, block_rows)
            )
        for batch, shared_values in batches:
            for start in range(batch.start, batch.stop, block_rows):
                stop = min(start + block_rows, batch.stop)
                rows = slice(start, stop)
                result = np.empty((stop - start, len(indices)), dtype=np.float64)
                for out, col in enumerate(indices):
                    if col in dense_position:
                        result[:, out] = stored[rows, dense_position[col]]
                    else:
                        result[:, out] = shared_values[start - batch.start:stop - batch.start, shared_position[col]]
                result.flags.writeable = False
                yield rows, result

    def _cell_storage(self):
        cells = self.metadata["cells"]
        shared = cells.get("profiles", cells.get("type_defaults", {})).get("columns", [])
        if (not isinstance(shared, list) or any(type(col) is not int or not 0 <= col < cells["width"] for col in shared)
                or shared != sorted(set(shared))):
            raise ValueError(f"{self.path}: invalid shared cell columns")
        stored = _map_matrix(
            self.path.parent / cells["file"], cells["width"] - len(shared), cells["count"], self._scalar_format()
        )
        if not shared:
            return range(cells["width"]), shared, stored
        shared_set = set(shared)
        dense = [col for col in range(cells["width"]) if col not in shared_set]
        return dense, shared, stored

    def _profile_batches(self, layout, requested, max_rows=None):
        import numpy as np

        path = self.path.parent / layout["file"]
        count = layout["count"]
        width = len(layout["columns"])
        scalar = self._scalar_format()
        if type(count) is not int or not 1 <= count <= self.cell_count:
            raise ValueError(f"{path}: invalid cell profile count")
        index_offset = count * width * scalar["size"]
        profile_layout = "rows-f32-le-then-indices-u32-le" if scalar["size"] == 4 else "rows-f64-le-then-indices-u32-le"
        if (layout.get("layout") != profile_layout
                or path.stat().st_size != index_offset + self.cell_count * 4):
            raise ValueError(f"{path}: cell profiles do not match the manifest")
        table = np.memmap(path, dtype=scalar["dtype"], mode="r", shape=(count, width))
        indices = np.memmap(path, dtype="<u4", mode="r", offset=index_offset, shape=(self.cell_count,))
        columns = np.asarray(requested, dtype=np.intp)
        batch_size = max(1, (1024 * 1024) // (len(requested) * scalar["size"]))
        if max_rows is not None:
            batch_size = min(batch_size, max_rows)
        for start in range(0, self.cell_count, batch_size):
            batch = slice(start, min(start + batch_size, self.cell_count))
            rows = indices[batch]
            if (rows >= count).any():
                raise ValueError(f"{path}: invalid cell profile index")
            yield batch, table[rows[:, None], columns[None, :]]

    def _shared_batches(self, dense, stored, requested, max_rows=None):
        import numpy as np

        cells = self.metadata["cells"]
        if "profiles" in cells:
            yield from self._profile_batches(cells["profiles"], requested, max_rows)
            return
        layout = cells["type_defaults"]
        path = self.path.parent / layout["file"]
        width = len(layout["columns"])
        scalar = self._scalar_format()
        batch_size = layout["rows_per_batch"]
        if type(batch_size) is not int or batch_size < 1:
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

            defaults = np.frombuffer(read(len(type_ids) * width * scalar["size"]), scalar["dtype"]).reshape(len(type_ids), width)
            defaults = defaults[:, requested]
            for start in range(0, len(stored), batch_size):
                stop = min(start + batch_size, len(stored))
                size = (stop - start) * width
                overrides, = _BATCH_COUNT.unpack(read(_BATCH_COUNT.size))
                if overrides == _DENSE_BATCH:
                    block = np.frombuffer(read(size * scalar["size"]), scalar["dtype"]).reshape(stop - start, width)
                    yield slice(start, stop), block[:, requested]
                    continue
                if overrides > size:
                    raise ValueError(f"{path}: invalid cell override count")
                offsets = np.frombuffer(read(overrides * 4), "<u4")
                values = np.frombuffer(read(overrides * scalar["size"]), scalar["dtype"])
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

    def fields(self) -> NDArray[float32] | NDArray[float64]:
        """Return one row per voxel with XYZ, volume, and substrate concentrations."""
        fields = self.metadata["fields"]
        mesh = self.metadata["mesh"]
        count = math.prod(len(mesh[f"{axis}_coordinates"]) for axis in "xyz")
        width = 4 + len(fields["substrates"])
        if self.metadata["schema_version"] >= 2:
            import numpy as np

            x, y, z = (mesh[f"{axis}_coordinates"] for axis in "xyz")
            values = self._concentrations(count)
            scalar = self._scalar_format()
            rows = np.empty((count, width), dtype=scalar["dtype"])
            grid = rows.reshape(len(z), len(y), len(x), width)
            grid[..., 0] = np.asarray(x)[None, None, :]
            grid[..., 1] = np.asarray(y)[None, :, None]
            grid[..., 2] = np.asarray(z)[:, None, None]
            weights = self.liquid_columns()
            if weights is not None:
                grid[..., 2] *= weights.reshape(len(y), len(x)) * np.count_nonzero(weights)
                rows[:, 3] = self.voxel_volumes_um3()
            else:
                grid[..., 3] = mesh["voxel_volume"]
            rows[:, 4:] = values
            rows.flags.writeable = False
            return rows
        return _map_matrix(self.path.parent / fields["file"], width, count, self._scalar_format())

    def substrate(self, name: str) -> NDArray[float32] | NDArray[float64]:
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

    def _concentrations(self, count: int) -> NDArray[float32] | NDArray[float64]:
        import numpy as np

        fields = self.metadata["fields"]
        path = self.path.parent / fields["file"]
        width = len(fields["substrates"])
        layout = fields.get("layout")
        scalar = self._scalar_format()
        suffix = "f32-le" if scalar["size"] == 4 else "f64-le"
        itemsize = scalar["size"]
        stored = 1 if layout == f"uniform-{suffix}" else count
        with path.open("rb") as stream:
            supported = (f"uniform-{suffix}", f"substrate-major-{suffix}", f"voxel-major-{suffix}")
            if (layout not in supported or count < 1 or width < 1
                    or fstat(stream.fileno()).st_size != itemsize * stored * width):
                raise ValueError(f"{path}: concentration payload does not match the manifest")
            if layout == f"uniform-{suffix}":
                values = np.memmap(stream, dtype=scalar["dtype"], mode="r", shape=(width,))
                return np.broadcast_to(values, (count, width))
            if layout == f"substrate-major-{suffix}":
                return np.memmap(stream, dtype=scalar["dtype"], mode="r", shape=(width, count)).T
            return np.memmap(stream, dtype=scalar["dtype"], mode="r", shape=(count, width))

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


_NO_TARGET_ID = (1 << 64) - 1
_ID_BATCH_ROWS = 65_536


def _legacy_ids(values, name: str, manifest: Path, max_exact: int):
    import numpy as np

    result = np.empty(len(values), dtype="<u8")
    for first in range(0, len(values), _ID_BATCH_ROWS):
        stop = min(first + _ID_BATCH_ROWS, len(values))
        block = values[first:stop]
        missing = block == -1.0 if name == "attack_target" else np.zeros(len(block), dtype=bool)
        valid = ~missing
        if ((~np.isfinite(block) & valid).any() or (block[valid] < 0).any()
                or (block[valid] > max_exact).any()
                or (block[valid] != np.floor(block[valid])).any()):
            raise ValueError(f"{manifest}: legacy {name} values are not provably exact integers")
        target = result[first:stop]
        target[missing] = _NO_TARGET_ID
        target[valid] = block[valid].astype("<u8")
    result.flags.writeable = False
    return result


def _mapped_cell_ids(path: Path, layout, values, count: int, manifest: Path, max_exact: int):
    import numpy as np

    if (layout.get("layout") != "u64-le"
            or type(layout.get("count")) is not int or layout["count"] != count or path.stat().st_size != count * 8):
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
        high = id_block > max_exact
        if not np.array_equal(np.isnan(matrix_block), high):
            raise ValueError(f"{manifest}: ID matrix does not mark inexact values")
        if not np.array_equal(matrix_block[~high], id_block[~high].astype(values.dtype)):
            raise ValueError(f"{manifest}: ID matrix disagrees with exact ID payload")
    ids.flags.writeable = False
    return ids


def _mapped_attack_target_ids(path: Path, layout, values, count: int, manifest: Path, max_exact: int):
    import numpy as np

    target_count = layout.get("count")
    record_dtype = np.dtype({"names": ["row", "id"], "formats": ["<u4", "<u8"],
                             "offsets": [0, 4], "itemsize": 12})
    if (layout.get("layout") != "row-u32-id-u64-le"
            or type(target_count) is not int or not 1 <= target_count <= count
            or path.stat().st_size != target_count * record_dtype.itemsize):
        raise ValueError(f"{path}: exact attack target payload does not match the manifest")
    records = np.memmap(path, dtype=record_dtype, mode="r", shape=(target_count,))
    rows, ids = records["row"], records["id"]
    if ((rows >= count).any() or (rows[1:] <= rows[:-1]).any()
            or (ids <= max_exact).any() or (ids == _NO_TARGET_ID).any()):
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
                or (block[normal] > max_exact).any()
                or (block[normal] != np.floor(block[normal])).any()):
            raise ValueError(f"{manifest}: attack target matrix contains an inexact ID")
        output = result[first:stop]
        output[missing] = _NO_TARGET_ID
        output[normal] = block[normal].astype("<u8")
        output[high_rows.astype(np.intp) - first] = ids[record_first:record_stop]
    result.flags.writeable = False
    return result


def _map_matrix(path: Path, width: int, count: int, scalar: dict) -> NDArray[float32] | NDArray[float64]:
    import numpy as np

    with path.open("rb") as stream:
        header = stream.read(_MAT_HEADER.size)
        if len(header) != _MAT_HEADER.size:
            raise ValueError(f"{path}: incomplete MAT v4 header")
        mode, rows, columns, imaginary, name_size = _MAT_HEADER.unpack(header)
        if mode != scalar["mat_mode"] or imaginary != 0 or rows != width or columns != count:
            raise ValueError(f"{path}: MAT v4 matrix type or shape does not match the manifest")
        offset = _MAT_HEADER.size + name_size
        dtype = np.dtype(scalar["dtype"])
        if width < 1 or count < 0 or name_size < 1 or (
            offset + width * count * dtype.itemsize != fstat(stream.fileno()).st_size
        ):
            raise ValueError(f"{path}: MAT v4 size does not match its header")
        if count == 0:
            empty = np.empty((0, width), dtype=dtype)
            empty.flags.writeable = False
            return empty
        return np.memmap(stream, dtype=dtype, mode="r", offset=offset, shape=(count, width))
