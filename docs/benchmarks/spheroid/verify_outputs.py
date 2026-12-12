"""Compare a CUDA spheroid run with the published lossless snapshot checks."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from physicell import Snapshot


def matrix_digest(values):
    digest = hashlib.sha256()
    for start in range(0, len(values), 4096):
        block = np.ascontiguousarray(values[start:start + 4096], dtype="<f8")
        digest.update(memoryview(block).cast("B"))
    return digest.hexdigest()


def graph_digest(snapshot, name, ids):
    # In the original text graph a row is "ID: ID,ID" and there is no
    # trailing newline. Hash the same representation directly from CSR.
    if snapshot.metadata["schema_version"] < 3:
        digest = hashlib.sha256()
        with (snapshot.path.parent / snapshot.metadata["graphs"][name]).open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
        return digest.hexdigest()

    offsets, targets = snapshot.graph(name)
    digest = hashlib.sha256()
    buffer = bytearray()
    for row, source in enumerate(ids):
        if row:
            buffer.extend(b"\n")
        buffer.extend(source)
        buffer.extend(b": ")
        start, end = offsets[row:row + 2]
        if start != end:
            buffer.extend(b",".join(ids[target] for target in targets[start:end]))
        if len(buffer) > 1 << 20:
            digest.update(buffer)
            buffer.clear()
    digest.update(buffer)
    return digest.hexdigest()


def fingerprints(snapshot):
    columns = snapshot.metadata["cells"]["columns"]
    result = {
        "cells": matrix_digest(snapshot.cells()),
        "fields": matrix_digest(snapshot.fields()),
        "labels": hashlib.sha256(json.dumps(columns, sort_keys=True).encode()).hexdigest(),
    }
    ids = [str(int(value)).encode("ascii") for value in snapshot.cell_column("ID")]
    for name in ("neighbors", "attached", "springs"):
        result[name] = graph_digest(snapshot, name, ids)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Directory containing initial.json and final.json")
    parser.add_argument("--seed", type=int, default=201, help="Benchmark seed (default 201)")
    args = parser.parse_args()
    end = Snapshot(args.output / "final.json").simulation_time
    with Path(__file__).with_name("snapshot-sha256.csv").open(newline="") as stream:
        expected = [
            row for row in csv.DictReader(stream)
            if int(row["seed"]) == args.seed and int(row["configured_min"]) + 0.125 == end
        ]
    if not expected:
        parser.error(f"No reference for seed {args.seed} ending at {end} min")
    files = {path.stem for path in args.output.glob("*.json") if path.stem != "run"}
    if files != {row["frame"] for row in expected}:
        parser.error("Saved frame names differ from the reference")
    for row in expected:
        frame = Snapshot(args.output / (row["frame"] + ".json"))
        if (float(row["time_min"]) != frame.simulation_time
                or int(row["count"]) != frame.cell_count
                or int(row["columns"]) != frame.metadata["cells"]["width"]):
            parser.error(f"{frame.path.name} differs in time or shape")
        differences = [key for key, actual in fingerprints(frame).items() if actual != row[key]]
        if differences:
            parser.error(f"{frame.path.name} differs in {', '.join(differences)}")
        print(f"Matched {frame.path.name}", flush=True)


if __name__ == "__main__":
    main()
