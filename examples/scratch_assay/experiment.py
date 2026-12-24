"""Run a named scratch-assay control or measure its saved snapshots."""

import argparse
import csv
from copy import deepcopy
from pathlib import Path

import numpy as np
from physicell import Model
from physicell.composition.sources import read_input
from physicell.runner import _read_result
from physicell.snapshot import Snapshot


def _axis(bounds, spacing):
    first, last = bounds
    if (type(first) is not int or type(last) is not int or first > last
            or (last - first) % spacing):
        raise ValueError("Grid bounds must be ordered integer centers separated by the spacing")
    return range(first, last + 1, spacing)


def cell_positions(grid):
    """Expand the declared rectangles in their listed, x-major order."""
    spacing = grid["spacing_um"]
    if type(spacing) is not int or spacing <= 0:
        raise ValueError("Grid spacing must be a positive integer number of microns")
    cells = []
    for rectangle in grid["rectangles_um"]:
        for x in _axis(rectangle["x_centers"], spacing):
            for y in _axis(rectangle["y_centers"], spacing):
                cells.append({"position_um": [x, y, 0]})
    return cells


def load_model(config_path, record=None):
    """Resolve a named record into the native settings consumed by PhysiCell."""
    config_path = Path(config_path).resolve()
    shared = {"model": None, "protocol": None, "observation": None}
    spec = f"{config_path}#{record}" if record else config_path
    inputs = read_input(spec, shared=shared)
    settings = deepcopy(shared["model"])
    protocol = shared["protocol"]
    cell = settings["cell_definitions"][0]
    phenotype = cell["phenotype"]

    settings["options"]["random_seed"] = protocol["seed"]
    settings["overall"]["max_time"] = protocol["end_min"]
    settings["save"]["full_data"]["interval"] = protocol["snapshot_interval_min"]
    phenotype["motility"]["speed"] = inputs["motility_speed_um_per_min"]
    phenotype["cycle"]["phase_transition_rates"][0]["value"] = inputs["division_rate_per_min"]
    settings["initial_conditions"] = {
        "cell_positions": {
            "enabled": True,
            "defaults": {"cell_type": cell["name"]},
            "cells": cell_positions(protocol["initial_grid"]),
        }
    }
    model = Model(settings=settings, input_root=config_path.parent)
    model.validate()
    return model


def measure(snapshot, config):
    x0, x1, y0, y1 = config["field_um"]
    left, right = config["initial_gap_um"]
    step = config["raster_spacing_um"]
    if not (x0 < left < right < x1 and y0 < y1 and step > 0):
        raise ValueError("Invalid field, gap, or raster spacing")
    xs = np.arange(left + step / 2, right, step)
    ys = np.arange(y0 + step / 2, y1, step)
    covered = np.zeros((len(ys), len(xs)), dtype=bool)
    positions = snapshot.cell_column("position")
    radii = np.cbrt(3 * snapshot.cell_column("total_volume") / (4 * np.pi))
    for position, radius in zip(positions, radii, strict=True):
        x, y = position[:2]
        ix = np.flatnonzero(np.abs(xs - x) <= radius)
        iy = np.flatnonzero(np.abs(ys - y) <= radius)
        if len(ix) and len(iy):
            covered[np.ix_(iy, ix)] |= (
                (xs[ix][None, :] - x) ** 2 + (ys[iy][:, None] - y) ** 2 <= radius**2
            )
    return {
        "time_min": snapshot.simulation_time,
        "cells": snapshot.cell_count,
        "centers_in_initial_gap": int(((positions[:, 0] >= left) & (positions[:, 0] < right)).sum()),
        "initial_gap_covered_fraction": float(covered.mean()),
        "initial_gap_uncovered_um2": float((~covered).sum() * step**2),
    }


def analyze(run, output, config_path):
    shared = {"model": None, "protocol": None, "observation": None}
    read_input(config_path, shared=shared)
    frames = {}
    for path in _read_result(run, None).snapshots:
        snapshot = Snapshot(path)
        frames[snapshot.simulation_time] = measure(snapshot, shared["observation"])
    rows = [frames[t] for t in sorted(frames)]
    if not rows:
        raise ValueError(f"No snapshots found in {run}")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} frames to {output}")


def main():
    default_config = Path(__file__).with_name("experiment.yaml")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run one named matched control")
    run.add_argument("record", help="baseline, no-motility, or no-division")
    run.add_argument("--config", type=Path, default=default_config)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--capacity", type=int, default=8000)

    analysis = commands.add_parser("analyze", help="measure the saved initial-gap coverage")
    analysis.add_argument("run", type=Path)
    analysis.add_argument("--config", type=Path, default=default_config)
    analysis.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()
    if args.command == "run":
        load_model(args.config, args.record).simulate(
            output_dir=args.output, snapshots=True, snapshot_format="compact", cell_capacity=args.capacity
        )
    else:
        analyze(args.run, args.output, args.config)


if __name__ == "__main__":
    main()
