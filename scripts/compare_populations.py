#!/usr/bin/env python3
"""Summarize and compare population-level PhysiCell snapshots."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from physicell import Snapshot

SCHEMA = 1
NECROSIS_CODE = 101
CONTACT_MAX = 32
PRESSURE_EDGES = [-1e6, -1000.0, -100.0, -10.0, -1.0, -0.1, 0.0, 0.1, 1.0, 10.0, 100.0, 1000.0, 1e6]


def finite(values, label):
    if not np.isfinite(values).all():
        raise ValueError(f"{label} contains a non-finite value")


def column_index(snapshot, name, size=1):
    for column in snapshot.metadata["cells"]["columns"]:
        if column["name"] == name:
            index = column["index"]
            if column["size"] != size or index < 0 or index + size > snapshot.metadata["cells"]["width"]:
                raise ValueError(f"{snapshot.path}: {name} must have {size} component(s)")
            return index
    raise ValueError(f"{snapshot.path}: required cell column {name!r} is missing")


def shared_batches(snapshot, dense, shared, stored, requested, block_rows):
    """Decode selected compact shared columns without loading the profile table into memory."""
    cells = snapshot.metadata["cells"]
    if "profiles" not in cells:
        yield from snapshot._shared_batches(dense, stored, [shared.index(col) for col in requested])
        return
    layout = cells["profiles"]
    path = snapshot.path.parent / layout["file"]
    count, width = layout["count"], len(layout["columns"])
    index_offset = count * width * 8
    if (
        layout.get("layout") != "rows-f64-le-then-indices-u32-le"
        or not 1 <= count <= snapshot.cell_count
        or path.stat().st_size != index_offset + snapshot.cell_count * 4
    ):
        raise ValueError(f"{path}: cell profiles do not match the manifest")
    table = np.memmap(path, dtype="<f8", mode="r", shape=(count, width))
    row_profiles = np.memmap(path, dtype="<u4", mode="r", offset=index_offset, shape=(snapshot.cell_count,))
    profile_columns = np.asarray([layout["columns"].index(col) for col in requested], dtype=np.int64)
    for start in range(0, snapshot.cell_count, block_rows):
        rows = slice(start, min(start + block_rows, snapshot.cell_count))
        profile_ids = row_profiles[rows]
        if (profile_ids >= count).any():
            raise ValueError(f"{path}: invalid cell profile index")
        yield rows, table[profile_ids[:, None], profile_columns[None, :]]


def cell_blocks(snapshot, names, block_rows):
    """Use mapped Snapshot storage in blocks because cell_column materializes full columns."""
    dense, shared, stored = snapshot._cell_storage()
    indices = []
    for name, size in names:
        first = column_index(snapshot, name, size)
        indices.extend(range(first, first + size))
    shared_indices = [col for col in indices if col in shared]
    shared_position = {col: i for i, col in enumerate(shared_indices)}
    dense_position = {col: i for i, col in enumerate(dense)}
    if shared_indices:
        batches = shared_batches(snapshot, dense, shared, stored, shared_indices, block_rows)
    else:
        batches = (
            (slice(start, min(start + block_rows, snapshot.cell_count)), None)
            for start in range(0, snapshot.cell_count, block_rows)
        )
    for rows, shared_values in batches:
        result = np.empty((rows.stop - rows.start, len(indices)), dtype=np.float64)
        for out, col in enumerate(indices):
            if col in dense_position:
                result[:, out] = stored[rows, dense_position[col]]
            else:
                result[:, out] = shared_values[:, shared_position[col]]
        finite(result, f"{snapshot.path}: selected cell columns")
        yield rows, result


def snapshots_in(directory):
    directory = Path(directory)
    initial = directory / "initial.json"
    final = directory / "final.json"
    numbered = sorted(
        (p for p in directory.glob("output*.json") if re.fullmatch(r"output[0-9]+", p.stem)),
        key=lambda p: int(p.stem[6:]),
    )
    paths = [p for p in (initial, *numbered, final) if p.is_file()]
    if not initial.is_file() or not final.is_file():
        raise ValueError(f"{directory}: expected initial.json and final.json snapshots")
    return [Snapshot(path) for path in paths]


def mesh_grid(snapshot, radial_bins):
    mesh = snapshot.metadata["mesh"]
    bounds = np.asarray(mesh["bounding_box"], dtype=np.float64)
    if bounds.shape != (6,) or not np.isfinite(bounds).all():
        raise ValueError(f"{snapshot.path}: invalid mesh bounding_box")
    low, high = bounds[:3], bounds[3:]
    if np.any(high <= low):
        raise ValueError(f"{snapshot.path}: mesh bounds must have positive extents")
    coords = [np.asarray(mesh[f"{axis}_coordinates"], dtype=np.float64) for axis in "xyz"]
    if any(axis.ndim != 1 or axis.size == 0 or not np.isfinite(axis).all() for axis in coords):
        raise ValueError(f"{snapshot.path}: invalid mesh coordinates")
    center = (low + high) / 2.0
    radius = float(np.linalg.norm((high - low) / 2.0))
    edges = np.linspace(0.0, radius, radial_bins + 1, dtype=np.float64)
    return {
        "mesh": {
            "bounding_box": bounds.tolist(),
            "x_coordinates": coords[0].tolist(),
            "y_coordinates": coords[1].tolist(),
            "z_coordinates": coords[2].tolist(),
            "voxel_volume": float(mesh["voxel_volume"]),
        },
        "center": center,
        "coords": coords,
        "radial_edges_um": edges.tolist(),
        "radial_bins": radial_bins,
    }


def radial_bin(radius, edges):
    bins = np.searchsorted(edges, radius, side="right") - 1
    bins[radius == edges[-1]] = len(edges) - 2
    return bins


def field_profiles(snapshot, grid, block_rows):
    coords = grid["coords"]
    nx, ny, nz = (len(axis) for axis in coords)
    voxel_count = nx * ny * nz
    volume = float(grid["mesh"]["voxel_volume"])
    if not math.isfinite(volume) or volume <= 0:
        raise ValueError(f"{snapshot.path}: voxel volume must be finite and positive")
    edges = np.asarray(grid["radial_edges_um"], dtype=np.float64)
    bin_volume = np.zeros(len(edges) - 1, dtype=np.float64)
    substrate_profile = {
        item["name"]: np.zeros(len(edges) - 1, dtype=np.float64)
        for item in snapshot.metadata["fields"]["substrates"]
    }
    mass = {name: 0.0 for name in substrate_profile}
    concentrations = {name: snapshot.substrate(name) for name in substrate_profile}
    for start in range(0, voxel_count, block_rows):
        stop = min(start + block_rows, voxel_count)
        linear = np.arange(start, stop, dtype=np.int64)
        ix, iy, iz = linear % nx, (linear // nx) % ny, linear // (nx * ny)
        delta = np.column_stack((coords[0][ix], coords[1][iy], coords[2][iz])) - grid["center"]
        bins = radial_bin(np.linalg.norm(delta, axis=1), edges)
        if (bins < 0).any() or (bins >= len(edges) - 1).any():
            raise ValueError(f"{snapshot.path}: a field voxel lies outside the radial grid")
        bin_volume += np.bincount(bins, weights=np.full(len(bins), volume), minlength=len(bin_volume))
        for name in substrate_profile:
            values = np.asarray(concentrations[name][start:stop], dtype=np.float64)
            finite(values, f"{snapshot.path}: substrate {name}")
            mass[name] += float(np.sum(values * volume, dtype=np.float64))
            substrate_profile[name] += np.bincount(bins, weights=values * volume, minlength=len(bin_volume))
    if (bin_volume <= 0).any():
        raise ValueError(f"{snapshot.path}: radial grid has a shell with no field voxels")
    for name in substrate_profile:
        substrate_profile[name] /= bin_volume
    finite(bin_volume, "radial shell volume")
    finite(np.asarray(list(mass.values()), dtype=np.float64), "substrate mass")
    for profile in substrate_profile.values():
        finite(profile, "radial substrate profile")
    return bin_volume, substrate_profile, mass


def histogram(values, edges):
    indices = np.searchsorted(edges, values, side="right")
    return np.bincount(indices, minlength=len(edges) + 1).astype(np.int64).tolist()


def summarize_snapshot(snapshot, grid, block_rows, shell_volume):
    names = [("position", 3), ("dead", 1), ("cycle_model", 1), ("pressure", 1)]
    edges = np.asarray(grid["radial_edges_um"], dtype=np.float64)
    cell_shells = np.zeros(len(edges) - 1, dtype=np.int64)
    pressure_counts = np.zeros(len(PRESSURE_EDGES) + 1, dtype=np.int64)
    contact_counts = np.zeros(CONTACT_MAX + 1, dtype=np.int64)
    live = dead = necrotic = 0
    for rows, data in cell_blocks(snapshot, names, block_rows):
        position = data[:, :3]
        if not np.isin(data[:, 3], (0.0, 1.0)).all():
            raise ValueError(f"{snapshot.path}: dead column must contain only zero or one")
        is_dead = data[:, 3] != 0
        if (data[:, 4] != np.floor(data[:, 4])).any():
            raise ValueError(f"{snapshot.path}: cycle_model must contain integer codes")
        model_code = data[:, 4].astype(np.int64)
        pressure = data[:, 5]
        radii = np.linalg.norm(position - grid["center"], axis=1)
        bins = radial_bin(radii, edges)
        if (bins < 0).any() or (bins >= len(cell_shells)).any():
            raise ValueError(f"{snapshot.path}: a cell lies outside the radial grid")
        cell_shells += np.bincount(bins, minlength=len(cell_shells))
        live += int(np.count_nonzero(~is_dead))
        dead += int(np.count_nonzero(is_dead))
        necrotic += int(np.count_nonzero(is_dead & (model_code == NECROSIS_CODE)))
        pressure_counts += np.bincount(
            np.searchsorted(PRESSURE_EDGES, pressure, side="right"), minlength=len(pressure_counts)
        )
    radial_density = cell_shells.astype(np.float64) / shell_volume
    observables = {
        "live_count": live,
        "dead_count": dead,
        "total_count": live + dead,
        "necrotic_fraction": necrotic / (live + dead) if live + dead else None,
        "radial_density_per_um3": radial_density.tolist(),
        "radial_substrate_concentration": {
            name: values.tolist() for name, values in grid["_profiles"].items()
        },
        "substrate_mass": grid["_mass"],
        "pressure_histogram": pressure_counts.tolist(),
        "contact_count_histogram": None,
    }
    graph_name = snapshot.metadata.get("graphs", {}).get("neighbors")
    undefined = {}
    if graph_name is None and snapshot.simulation_time == 0:
        undefined["contact_count_histogram"] = "no mechanics pass is recorded at t=0"
    else:
        offsets, _ = snapshot.graph("neighbors")
        for start in range(0, snapshot.cell_count, block_rows):
            stop = min(start + block_rows, snapshot.cell_count)
            degrees = np.asarray(offsets[start + 1 : stop + 1], dtype=np.uint64) - np.asarray(
                offsets[start:stop], dtype=np.uint64
            )
            contact_counts += np.bincount(
                np.minimum(degrees, CONTACT_MAX).astype(np.int64), minlength=CONTACT_MAX + 1
            )
        observables["contact_count_histogram"] = contact_counts.tolist()
    if observables["necrotic_fraction"] is None:
        undefined["necrotic_fraction"] = "fraction is undefined for an empty population"
    return {"time": snapshot.simulation_time, "observables": observables, "undefined": undefined}


def summarize_run(directory, radial_bins=48, block_rows=262144):
    if radial_bins < 1 or block_rows < 1:
        raise ValueError("radial_bins and block_rows must be positive")
    snapshots = snapshots_in(directory)
    first = snapshots[0]
    grid = mesh_grid(first, radial_bins)
    substrates = [item["name"] for item in first.metadata["fields"]["substrates"]]
    if not substrates or len(set(substrates)) != len(substrates):
        raise ValueError(f"{first.path}: substrate names must be present and unique")
    times = []
    frames = []
    for snapshot in snapshots:
        this_grid = mesh_grid(snapshot, radial_bins)
        if this_grid["mesh"] != grid["mesh"]:
            raise ValueError(f"{snapshot.path}: mesh differs from the first snapshot")
        if [item["name"] for item in snapshot.metadata["fields"]["substrates"]] != substrates:
            raise ValueError(f"{snapshot.path}: substrate names or order changed")
        if snapshot.time_units != first.time_units:
            raise ValueError(f"{snapshot.path}: time units changed")
        if not math.isfinite(snapshot.simulation_time):
            raise ValueError(f"{snapshot.path}: simulation time must be finite")
        if times and snapshot.simulation_time < times[-1]:
            raise ValueError(f"{snapshot.path}: snapshot times are not ordered")
        times.append(snapshot.simulation_time)
        shell_volume, profiles, mass = field_profiles(snapshot, grid, block_rows)
        frame_grid = dict(grid, _profiles=profiles, _mass=mass)
        frames.append(summarize_snapshot(snapshot, frame_grid, block_rows, shell_volume))
    grid.pop("center")
    grid.pop("coords")
    grid.pop("radial_bins")
    grid["substrates"] = substrates
    grid["pressure_histogram_edges"] = PRESSURE_EDGES
    grid["pressure_histogram_labels"] = (
        ["<" + str(PRESSURE_EDGES[0])]
        + [f"[{left},{right})" for left, right in zip(PRESSURE_EDGES, PRESSURE_EDGES[1:])]
        + [">=" + str(PRESSURE_EDGES[-1])]
    )
    grid["contact_count_labels"] = [str(i) for i in range(CONTACT_MAX)] + [f">={CONTACT_MAX}"]
    return {
        "schema_version": SCHEMA,
        "assumptions": {
            "necrotic_code": NECROSIS_CODE,
            "necrotic_fraction": "dead cells with cycle_model code 101 divided by total cells",
            "radial_origin": "center of the mesh bounding box; outer edge is the farthest box corner",
            "radial_density": "cell count divided by voxel volume sampled in each radial shell",
            "substrate_mass": "sum(concentration * voxel_volume) in native substrate units",
            "radial_concentration": "voxel-volume-weighted shell mean",
            "histograms": "pressure bins have open underflow and overflow; contact counts saturate at 32",
            "initial_frame": "t=0 contact histogram is undefined when no mechanics graph is recorded",
        },
        "time_units": first.time_units,
        "grid": {key: value for key, value in grid.items() if not key.startswith("_")},
        "timesteps": frames,
    }


def _finite_tree(value, label):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{label} contains a non-finite value")
    if isinstance(value, dict):
        for key, child in value.items():
            _finite_tree(child, f"{label}.{key}")
    elif isinstance(value, list):
        for child in value:
            _finite_tree(child, label)


def observable_leaves(value, prefix):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from observable_leaves(child, f"{prefix}.{key}")
    else:
        yield prefix, value


def compare_summaries(path_a, path_b, path_32):
    summaries = [json.loads(Path(path).read_text(encoding="utf-8")) for path in (path_a, path_b, path_32)]
    for path, summary in zip((path_a, path_b, path_32), summaries):
        if summary.get("schema_version") != SCHEMA:
            raise ValueError(f"{path}: unsupported summary schema")
        _finite_tree(summary, str(path))
    a, b, fp32 = summaries
    for field in ("time_units", "grid", "assumptions"):
        if a[field] != b[field] or a[field] != fp32[field]:
            raise ValueError(f"summary {field} does not match exactly")
    frames = [summary["timesteps"] for summary in summaries]
    times = [[frame["time"] for frame in run] for run in frames]
    if times[0] != times[1] or times[0] != times[2]:
        raise ValueError("summary timesteps do not match exactly")
    results = []
    passed = True
    for index, time in enumerate(times[0]):
        fa, fb, f32 = (run[index] for run in frames)
        if fa.get("undefined", {}) != fb.get("undefined", {}) or fa.get("undefined", {}) != f32.get(
            "undefined", {}
        ):
            raise ValueError(f"undefined-observable set differs at t={time}")
        oa, ob, o32 = (frame["observables"] for frame in (fa, fb, f32))
        if oa.keys() != ob.keys() or oa.keys() != o32.keys():
            raise ValueError(f"observable set differs at t={time}")
        for name in oa:
            if oa[name] is None or ob[name] is None or o32[name] is None:
                if oa[name] is not ob[name] or oa[name] is not o32[name]:
                    raise ValueError(f"{name} defined status differs at t={time}")
                continue
            leaves_a, leaves_b, leaves_32 = [
                dict(observable_leaves(obs[name], name)) for obs in (oa, ob, o32)
            ]
            if leaves_a.keys() != leaves_b.keys() or leaves_a.keys() != leaves_32.keys():
                raise ValueError(f"{name} shape differs at t={time}")
            for leaf in leaves_a:
                xa, xb, x32 = (
                    np.asarray(values, dtype=np.float64)
                    for values in (leaves_a[leaf], leaves_b[leaf], leaves_32[leaf])
                )
                if xa.shape != xb.shape or xa.shape != x32.shape:
                    raise ValueError(f"{leaf} shape differs at t={time}")
                baseline = np.abs(xa - xb)
                difference = np.abs(x32 - xa)
                ok = difference <= baseline
                zero = baseline == 0
                passed = passed and bool(np.all(ok))
                results.append(
                    {
                        "time": time,
                        "observable": leaf,
                        "passed": bool(np.all(ok)),
                        "components": int(xa.size),
                        "zero_baseline_components": int(np.count_nonzero(zero)),
                        "zero_baseline_mismatches": int(np.count_nonzero(zero & (difference != 0))),
                        "max_fp64_seed_difference": float(np.max(baseline)) if xa.size else 0.0,
                        "max_fp32_difference": float(np.max(difference)) if xa.size else 0.0,
                    }
                )
    return {
        "passed": passed,
        "seed_roles": {"fp64_a": "same seed as fp32", "fp64_b": "independent FP64 seed"},
        "rule": "componentwise abs(fp32 - fp64_a) <= abs(fp64_a - fp64_b), with no epsilon",
        "comparisons": results,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    summarize = commands.add_parser("summarize", help="summarize all snapshots in a run directory")
    summarize.add_argument("run_dir", type=Path)
    summarize.add_argument("--format", choices=("json", "jsonl"), default="json")
    summarize.add_argument("--output", type=Path)
    summarize.add_argument("--radial-bins", type=int, default=48)
    summarize.add_argument("--block-rows", type=int, default=262144)
    compare = commands.add_parser("compare", help="compare three previously saved summary JSON files")
    compare.add_argument("--fp64-a", type=Path, required=True, help="FP64 summary with the FP32 seed")
    compare.add_argument("--fp64-b", type=Path, required=True, help="FP64 summary with an independent seed")
    compare.add_argument("--fp32", type=Path, required=True, help="FP32 summary with the fp64-a seed")
    compare.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "summarize":
            result = summarize_run(args.run_dir, args.radial_bins, args.block_rows)
            if args.format == "jsonl":
                text = "".join(
                    json.dumps(
                        {
                            "schema_version": SCHEMA,
                            "time_units": result["time_units"],
                            "grid": result["grid"],
                            "timestep": frame,
                        },
                        allow_nan=False,
                    )
                    + "\n"
                    for frame in result["timesteps"]
                )
            else:
                text = json.dumps(result, indent=2, allow_nan=False) + "\n"
            status = 0
        else:
            result = compare_summaries(args.fp64_a, args.fp64_b, args.fp32)
            text = json.dumps(result, indent=2, allow_nan=False) + "\n"
            status = 0 if result["passed"] else 1
        if args.output:
            args.output.write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
        return status
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
