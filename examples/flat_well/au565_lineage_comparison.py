"""Compare observed AU565 lineage events, microscope counts and native phase exits."""

import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from au565_observations import observations
from au565_sisters import compare_sisters


def read_intervals(path):
    records = defaultdict(list)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = int(row["dose_nM"]), row["plate"]
            phase, event = row["phase"].lower(), row["outcome"]
            start = float(row["phase_entry_hours"])
            duration = float(row["duration_hours"])
            if phase not in ("g1", "sg2") or event not in ("advance", "death", "censor"):
                raise ValueError(f"Invalid phase or outcome in {row}")
            if any(not math.isfinite(t) or t < 0 or not (2 * t).is_integer() for t in (start, duration)):
                raise ValueError(f"Invalid half-hour interval in {row}")
            if phase == "sg2" and event == "advance" and int(row["recorded_daughters"]) != 2:
                raise ValueError(f"Division without both daughters in {row}")
            records[key].append((phase, start, start + duration, event, bool(int(row["founder"]))))
    return records


def visible(track, hour):
    """Keep a censored interval through its final image. Count an advancing cell in its new phase."""
    return Counter(phase for phase, start, end, event, _ in track
                   if start <= hour and (hour < end or (hour == end and event == "censor")))


def event_counts(track, start, stop):
    events = Counter((phase, event) for phase, _, end, event, _ in track if start < end <= stop)
    return (events["g1", "advance"], events["sg2", "advance"], events["g1", "death"],
            events["sg2", "death"], events["g1", "censor"] + events["sg2", "censor"])


def phase_exits(track, horizon):
    """Match the simulator's 24-hour window. Report any early loss of follow-up explicitly."""
    groups = defaultdict(list)
    for phase, start, end, event, founder in track:
        if start <= horizon - 24:
            groups[("initial_" if founder else "") + phase].append((end - start, event))
    for group, rows in sorted(groups.items()):
        for hour in (6, 12, 18, 24):
            advanced = sum(event == "advance" and age <= hour for age, event in rows)
            censored = sum(event == "censor" and age < hour for age, event in rows)
            yield group, hour, len(rows), advanced, censored


def daughter_outcome(intervals, age):
    """Classify the first event by a fixed age, allowing for incomplete follow-up."""
    birth = intervals[0][1]
    for phase, _, end, event in intervals:
        if end > birth + age:
            return phase
        if event == "death":
            return "dead"
        if event == "censor":
            return phase if end == birth + age else "unknown"
        if phase == "sg2":
            return "divided"
    raise ValueError("Incomplete daughter history")


def compare_first_daughters(intervals, run, output, *, dose_nM):
    """Follow daughters born by hour 47 for an equal 48 h in both data sources."""
    cells = defaultdict(list)
    with intervals.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if (not math.isclose(float(row["dose_nM"]), dose_nM, abs_tol=1e-9, rel_tol=0)
                    or int(row["generation"]) != 1):
                continue
            key = row["plate"], row["file"], row["lineage"], row["cell_index"]
            start = float(row["phase_entry_hours"])
            cells[key].append((row["phase"].lower(), start, start + float(row["duration_hours"]), row["outcome"]))
    totals = defaultdict(Counter)
    for (plate, *_), history in cells.items():
        if history[0][1] <= 47:
            totals[plate][daughter_outcome(history, 48)] += 1

    # A division retains the mother's ID for one daughter. Start both clocks
    # at that event and stop each at its own first division.
    born = {}
    entered = set()
    with (run / "lineage.csv").open() as stream:
        for event in csv.DictReader(stream):
            if event["event"] != "division":
                raise ValueError("Expected a division-only vehicle run")
            old, new = int(event["cell_id"]), int(event["daughter_id"])
            time = float(event["time"]) / 60
            if old not in entered:
                if time <= 47:
                    born[old] = born[new] = time
            entered.update((old, new))
    states = dict.fromkeys(born, "g1")
    with (run / "cell_fate.csv").open() as stream:
        for event in csv.DictReader(stream):
            if event["event"] != "phase_change":
                raise ValueError("Expected a division-only vehicle run")
            cell = int(event["cell_id"])
            if cell not in born or states[cell] == "divided":
                continue
            age = float(event["time"]) / 60 - born[cell]
            if 0 < age <= 48:
                states[cell] = "divided" if event["phase_index"] == "0" else "sg2"
    totals["native"].update(states.values())
    with output.open("x", newline="") as stream:
        writer = csv.writer(stream)
        outcomes = ("divided", "g1", "sg2", "dead", "unknown")
        writer.writerow(("plate", "daughters", *outcomes))
        for plate, counts in sorted(totals.items()):
            writer.writerow((plate, counts.total(), *(counts[name] for name in outcomes)))


def compare(source, lineage_csv, vehicle, output, *, dose_nM):
    measured = defaultdict(list)
    for _, dose, time, relative, sg2, *_ in observations(source):
        if relative is not None and sg2 is not None:
            measured[dose, time / 60].append((relative, sg2))
    with (vehicle / "phase_exits.csv").open(newline="") as stream:
        simulated = {(row["group"], int(row["age_hours"])): float(row["fraction"]) for row in csv.DictReader(stream)}
    # The release has no 48 h frame. Use the nearest common pre-refresh and last common follow-up.
    start, stop = 47.5, 95
    output.mkdir(parents=True)
    with (output / "events.csv").open("x", newline="") as events, (output / "exits.csv").open("x", newline="") as exits:
        counts, timing = csv.writer(events), csv.writer(exits)
        counts.writerow(("dose_nM", "plate", "from_h", "to_h", "founders", "tracked_start", "tracked_end",
                         "g1_exits", "divisions", "g1_deaths", "sg2_deaths", "censored", "tracked_relative_end",
                         "tracked_sg2_end", "published_mean_relative_end", "published_mean_sg2_end"))
        timing.writerow(("plate", "group", "age_hours", "entered", "advanced", "censored_before_age",
                         "observed_fraction", "simulated_fraction"))
        for (dose, plate), track in sorted(read_intervals(lineage_csv).items()):
            initial = visible(track, 0).total()
            before, after = visible(track, start).total(), visible(track, stop)
            counts.writerow((dose, plate, start, stop, initial, before, after.total(), *event_counts(track, start, stop),
                             after.total() / initial, after["sg2"] / after.total(), *map(mean, zip(*measured[dose, stop]))))
            if dose == 0:
                for group, hour, entered, advanced, censored in phase_exits(track, stop):
                    timing.writerow((plate, group, hour, entered, advanced, censored,
                                     advanced / entered if not censored else None, simulated[group, hour]))
    compare_sisters(lineage_csv, vehicle / "native", output, dose_nM=dose_nM)
    compare_first_daughters(lineage_csv, vehicle / "native", output / "daughters_48h.csv", dose_nM=dose_nM)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Authors' AU565_round1 directory")
    parser.add_argument("lineage_csv", type=Path, help="Normalized intervals from au565_lineage_intervals.py")
    parser.add_argument("vehicle", type=Path, help="Native vehicle run directory with phase_exits.csv and native/")
    parser.add_argument("output", type=Path)
    parser.add_argument("--dose-nm", type=float, required=True, help="Select the explicit released interval dose")
    args = parser.parse_args()
    compare(args.source, args.lineage_csv, args.vehicle, args.output, dose_nM=args.dose_nm)


if __name__ == "__main__":
    main()
