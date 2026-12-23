"""Compare equal cell work under one or many independently configured cell types."""

import argparse
import csv
from pathlib import Path
from statistics import median

import numpy as np
from physicell import Model, Snapshot
from resident_cases import launch
from well_workloads import generate


def measure(binary, directory, *, count, profiles, private, capacity, repeats):
    path = generate(directory, "mechanics", count, profiles=profiles, private=private)
    model = Model.from_yaml(path)
    estimated = model.inspect_chemistry(capacity=capacity, precision="fp32")
    timings = []
    for i in range(repeats + 1):
        out = directory / f"run{i}"
        status = launch(binary, path, "--run-dir", out, "--capacity", str(capacity),
                        "--snapshots", "on" if i == 0 else "off")
        if status.returncode:
            raise RuntimeError(status.stderr + status.stdout)
        if i:
            timings.append(float(status.stdout.split("Simulation wall time: ")[1].split()[0]))
    frame = Snapshot(directory / "run0/final.json")
    first = Snapshot(directory / "run0/initial.json")
    ids = frame.cell_column("ID")
    types = frame.cell_column("cell_type")
    product = np.zeros(frame.cell_count)
    amount = np.zeros(frame.cell_count)
    for n in range(profiles if private else 1):
        prefix = "chemical_pool_" + (f"type{n}_" if n else "")
        x = frame.cell_column(prefix + f"output{count-1}")
        y = frame.cell_column(prefix + f"input{count-1}")
        if private and np.any((x + y)[types != n]):
            raise ValueError("Private tracer found outside its owning type")
        product += x
        amount += x + y
    supplied = float(first.cell_column("chemical_pool_input0").max()) * first.cell_count
    np.testing.assert_allclose(amount.sum(), supplied, rtol=2e-5)
    if not product.sum() or frame.cell_count <= first.cell_count or np.unique(types).size != profiles:
        raise ValueError("Expected active terminal reactions, division and all profiles")
    row = dict(profiles=profiles, private=private, capacity=capacity, final_cells=frame.cell_count,
               reactions=count, pool_bytes=estimated["estimated_pool_bytes"], terminal_fmol=product.sum(),
               median_s=median(timings), min_s=min(timings), max_s=max(timings))
    return row, (ids, product)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--reactions", type=int, required=True)
    parser.add_argument("--capacity", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    root = args.directory.resolve()
    root.mkdir(parents=True)
    if args.repeats < 1:
        parser.error("At least one timed repeat is required")
    with (root / "profiles.csv").open("x", newline="") as stream:
        reference = None
        for profiles, private in ((1, False), (8, False), (8, True), (32, False), (32, True)):
            row, values = measure(args.binary.resolve(strict=True), root / f"{profiles}-{private}",
                                  count=args.reactions, capacity=args.capacity, repeats=args.repeats,
                                  profiles=profiles, private=private)
            if reference is None:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
                reference = values
            np.testing.assert_array_equal(reference[0], values[0])
            np.testing.assert_allclose(reference[1], values[1], rtol=2e-5, atol=1e-7)
            writer.writerow(row)
            stream.flush()


if __name__ == "__main__":
    main()
