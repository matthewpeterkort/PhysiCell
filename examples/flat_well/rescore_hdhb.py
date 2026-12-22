"""Rescore frozen HDHB channel rows without rerunning or changing the simulation.

Example::

    python examples/flat_well/rescore_hdhb.py \
        build/renewal/multigeneration-results/committed/R1-T6 \
        --output /tmp/R1-T6-hdhb-threshold-0.8.csv --threshold 0.8 \
        --nuclear-background 0.00001 --ring-background 0.000001 \
        --sample-interval-min 6

Channel backgrounds use the same units as channels.csv. This archive stores
regional channel means, not image pixels or masks, so it cannot be resegmented.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from physicell.microscopy import Reporter, ReporterRescoring, rescore_reporter_lifetimes


def _rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rescore(directory, output, *, threshold=1, ratio="nuclear/ring", nuclear_background=0,
            ring_background=0, positive_below=True, sampling_interval_min=None,
            sample_times_min=None, sampling_origin_min=0):
    """Write one row per native lifetime while retaining its native event times."""
    directory, output = Path(directory).resolve(strict=True), Path(output).resolve()
    if output.is_relative_to(directory):
        raise ValueError("Write the rescored CSV outside the frozen run directory")
    inputs = {name: directory / name for name in ("channels.csv", "lifetimes.csv", "first_daughters.csv")}
    if any(not path.is_file() for path in inputs.values()):
        raise ValueError("The frozen run needs channels.csv, lifetimes.csv and first_daughters.csv")
    hashes = {name: _sha256(path) for name, path in inputs.items()}
    lifetimes = list(_rows(inputs["lifetimes.csv"]))
    channels = list(_rows(inputs["channels.csv"]))
    daughters = {}
    for row in _rows(inputs["first_daughters.csv"]):
        identity = row["cell_id"], int(row["generation"])
        if identity in daughters:
            raise ValueError("first_daughters.csv contains a duplicate cell generation")
        daughters[identity] = row

    plan = ReporterRescoring(
        reporter=Reporter(ratio=ratio, nuclear_background=nuclear_background,
                          ring_background=ring_background),
        threshold=threshold, positive_below=positive_below,
        sampling_interval_min=sampling_interval_min,
        sample_times_min=tuple(sample_times_min) if sample_times_min is not None else None,
        sampling_origin_min=sampling_origin_min)
    rescored = rescore_reporter_lifetimes(lifetimes, channels, plan=plan)
    for row in rescored:
        daughter = daughters.get((row["cell_id"], row["generation"]))
        row.update({
            "selected_first_daughter": daughter is not None,
            "daughter_birth_min": float(daughter["birth_min"]) if daughter else None,
            "daughter_followup_age_min": float(daughter["age_min"]) if daughter else None,
            "daughter_status": daughter["status"] if daughter else None,
            "mother_id": daughter["mother_id"] if daughter else None,
            "mother_generation": daughter["mother_generation"] if daughter else None,
        })

    if not rescored:
        raise ValueError("The frozen run contains no lifetimes")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rescored[0]))
        writer.writeheader()
        writer.writerows(rescored)
    unchanged = all(_sha256(path) == hashes[name] for name, path in inputs.items())
    if not unchanged:
        raise RuntimeError("A frozen input changed during read-only optical rescoring")
    return {"output": str(output), "lifetimes": len(rescored), "selected_daughters": len(daughters),
            "input_sha256": hashes, "inputs_unchanged": unchanged}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Frozen case directory with three CSV inputs")
    parser.add_argument("--output", type=Path, required=True, help="New CSV path outside the frozen case")
    parser.add_argument("--threshold", type=float, default=1)
    parser.add_argument("--ratio", choices=("nuclear/ring", "ring/nuclear"), default="nuclear/ring")
    parser.add_argument("--nuclear-background", type=float, default=0)
    parser.add_argument("--ring-background", type=float, default=0)
    direction = parser.add_mutually_exclusive_group()
    direction.add_argument("--positive-below", dest="positive_below", action="store_true")
    direction.add_argument("--positive-at-or-above", dest="positive_below", action="store_false")
    parser.set_defaults(positive_below=True)
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--sample-interval-min", type=float)
    sampling.add_argument("--sample-times-min", type=float, nargs="+")
    parser.add_argument("--sampling-origin-min", type=float, default=0)
    args = parser.parse_args()
    print(json.dumps(rescore(args.directory, args.output, threshold=args.threshold, ratio=args.ratio,
                             nuclear_background=args.nuclear_background,
                             ring_background=args.ring_background, positive_below=args.positive_below,
                             sampling_interval_min=args.sample_interval_min,
                             sample_times_min=args.sample_times_min,
                             sampling_origin_min=args.sampling_origin_min), indent=2))


if __name__ == "__main__":
    main()
