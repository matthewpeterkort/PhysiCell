"""Compare matched native runs on one device and retain timings and payload hashes."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from well_workloads import generate


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            sha.update(block)
    return sha.hexdigest()


def run(binary, model, snapshots, capacity):
    with TemporaryDirectory() as scratch:
        output = Path(scratch) / "native"
        command = [binary, model, "--capacity", str(capacity), "--run-dir", output,
                   "--snapshots", snapshots, "--snapshot-format", "compact"]
        start = perf_counter()
        result = subprocess.run(command, text=True, stdout=subprocess.PIPE, check=True)
        elapsed = perf_counter() - start
        wall = re.search(r"Simulation wall time: (\S+) s", result.stdout)
        completed = re.search(r"Simulated (\S+) min with (\d+) cells", result.stdout)
        if not wall or not completed:
            raise ValueError(result.stdout)
        payload = {f.name: digest(f) for f in sorted(output.iterdir()) if f.suffix in {".mat", ".bin", ".csv"}}
        if snapshots == "on" and not (output / "final.json").exists():
            raise ValueError("Missing final snapshot")
        if snapshots == "on" and not payload:
            raise ValueError("No scientific output to compare")
        return dict(native_s=float(wall[1]), process_s=elapsed, minutes=float(completed[1]),
                    cells=int(completed[2]), payload=payload)


def compare(directory, reference, candidate, case, reactions, repeats, capacity):
    model = generate(directory, case, reactions)
    builds = dict(reference=reference.resolve(strict=True), candidate=candidate.resolve(strict=True))
    provenance = {k: digest(v) for k, v in {**builds, "model": model, "plate": directory / "cells.csv"}.items()}
    with (directory / "runs.jsonl").open("x") as log:
        print(json.dumps(provenance), file=log)
        for snapshots in ("off", "on"):
            samples = {name: [] for name in builds}
            expected = None
            for pair in range(repeats + 1):
                names = list(builds)
                if pair % 2:
                    names.reverse()
                for name in names:
                    row = run(builds[name], model, snapshots, capacity)
                    print(json.dumps(dict(pair=pair, build=name, snapshots=snapshots, **row)), file=log, flush=True)
                    actual = row["minutes"], row["cells"], row["payload"]
                    if expected is None:
                        expected = actual
                    if actual != expected:
                        raise ValueError(f"{case} {snapshots} pair {pair} {name}: simulation results differ")
                    if pair:
                        samples[name].append(row)
            for metric in ("native_s", "process_s"):
                for name, rows in samples.items():
                    times = [r[metric] for r in rows]
                    print(case, snapshots, metric, name, median(times), min(times), max(times), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--capacity", type=int, default=1024)
    parser.add_argument("--reactions", type=int, default=256)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Provide a positive repeat count")
    for case in ("active", "mechanics", "mixed", "off"):
        count = args.reactions if case in ("active", "mixed") else 1
        compare(args.output / case, args.reference, args.candidate, case, count, args.repeats, args.capacity)
