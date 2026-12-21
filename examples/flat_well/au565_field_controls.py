"""Transfer the round-one timing assumption to the later AU565 vehicle fields."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from au565_phase_comparison import SEED, measured_phases, run_phase_model
from physicell import Snapshot


def vehicle_fields(source):
    samples = defaultdict(dict)
    with source.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["treatment"] != "vehicle_0":
                continue
            key = row["plateID"], row["well"], row["field"]
            minute = int(row["elapsed_minutes"])
            if minute in samples[key]:
                raise ValueError(f"Duplicate field {key} at {minute} minutes")
            samples[key][minute] = row
    if not samples:
        raise ValueError("No vehicle fields")
    for key, series in sorted(samples.items()):
        # One plate starts at elapsed minute 120. The first recorded field
        # count must agree with the authors' denominator for this cohort.
        offset = min(series)
        initial = int(series[offset]["cell_count_T0"])
        if initial <= 0 or int(series[offset]["cell_count"]) != initial:
            raise ValueError(f"Missing starting population for {key}")
        yield key, offset, series


def compare_fields(fields, workbook, folder, executable, seed):
    phases, groups = [], []
    for index, (_, offset, series) in enumerate(fields):
        first = series[offset]
        count = int(first["cell_count_T0"])
        g1 = round(count * float(first["G1_proportion"]))
        if not 0 <= g1 <= count:
            raise ValueError("Invalid starting G1 fraction")
        phases.extend([0] * g1 + [1] * (count - g1))
        groups.extend([index] * count)
    g1_min, sg2_min = map(mean, zip(*measured_phases(workbook, 0)))
    horizon = min(max(series) - offset for _, offset, series in fields)
    # No migration, interactions or exchange. Run independent cohorts together
    # and assign descendants by founder ID, never by invented image coordinates.
    run = run_phase_model(folder, executable, phases, g1_min, sg2_min, horizon, 30, 80,
                          clock="erlang", seed=seed, phase_age="uniform")
    group_by_id = np.asarray(groups)
    with (folder / "fields.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("plate", "well", "field", "elapsed_minutes", "minutes_since_first_image", "seed",
                         "initial_count", "observed_count", "simulated_count", "observed_sg2", "simulated_sg2"))
        for path in [run / "initial.json", *sorted(run.glob("output*.json")), run / "final.json"]:
            frame = Snapshot(path)
            minute = frame.simulation_time
            group = group_by_id[frame.lineage["founder"]]
            simulated = np.bincount(group, minlength=len(fields))
            sg2 = np.bincount(group[frame.cell_column("current_phase") != 4], minlength=len(fields))
            for index, (key, offset, series) in enumerate(fields):
                row = series.get(offset + minute)
                if row is not None:
                    writer.writerow((*key, offset + minute, minute, seed, row["cell_count_T0"], row["cell_count"],
                                     simulated[index], 1 - float(row["G1_proportion"]), sg2[index] / simulated[index]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Authors' AU565_round2and3_model_subset_level2.csv")
    parser.add_argument("workbook", type=Path, help="Authors' CCDurations.xlsx")
    parser.add_argument("output", type=Path)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    fields = list(vehicle_fields(args.source))
    folder = args.output.resolve()
    folder.mkdir(parents=True)
    compare_fields(fields, args.workbook, folder, args.executable, args.seed)
    print(folder / "fields.csv")


if __name__ == "__main__":
    main()
