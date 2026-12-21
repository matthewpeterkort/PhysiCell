"""Check agreement between sister cells and between cells from different founder families."""

import csv
import math
from bisect import bisect_right
from collections import Counter, defaultdict


def observed_pairs(path):
    births = defaultdict(list)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if float(row["dose_nM"]) or row["phase"] != "G1" or int(row["founder"]):
                continue
            start = float(row["phase_entry_hours"])
            if start > 95 - 24:
                continue
            key = (row["plate"], row["file"], start, int(row["generation"]), row["lineage"], row["parent_index"])
            duration = float(row["duration_hours"])
            if row["outcome"] == "censor" and duration < 24:
                raise ValueError("Sister pair censored before 24 h")
            births[key].append(duration if row["outcome"] == "advance" else math.inf)
    for (plate, field, start, generation, founder, parent), times in births.items():
        if len(times) != 2 or not parent:
            raise ValueError("Expected two daughters of a known parent")
        yield plate, field, start, generation, founder, times


def simulated_pairs(run):
    exits = defaultdict(list)
    with (run / "cell_fate.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["phase_index"] == "1":
                exits[int(row["cell_id"])].append(float(row["time"]) / 60)
    families = {}
    with (run / "lineage.csv").open() as stream:
        for row in csv.DictReader(stream):
            start = float(row["time"]) / 60
            if start > 95 - 24:
                continue
            old, new = int(row["cell_id"]), int(row["daughter_id"])
            founder, generation = families.get(old, (old, 0))
            families[old] = families[new] = (founder, generation + 1)
            times = []
            for cell in (old, new):
                entries = exits[cell]
                # The mother ID is reused by one daughter at each division.
                index = bisect_right(entries, start)
                times.append(entries[index] - start if index < len(entries) else math.inf)
            yield "native", "well", start, generation + 1, founder, times


def contrasts(pairs, width, age):
    """Compare each eligible pair with all daughters in other families in its stratum."""
    groups = defaultdict(list)
    for plate, field, start, generation, founder, times in pairs:
        group = plate, field, int(start // width), generation
        groups[group].append((founder, sum(t <= age for t in times)))
    totals = defaultdict(Counter)
    for (plate, *_), rows in groups.items():
        family_size = Counter()
        family_exits = Counter()
        for founder, advanced in rows:
            family_size[founder] += 2
            family_exits[founder] += advanced
        total = sum(family_exits.values())
        stats = totals[plate]
        for founder, advanced in rows:
            stats["pairs"] += 1
            stats["advanced"] += advanced
            stats["mixed"] += int(advanced == 1)
            other = 2 * len(rows) - family_size[founder]
            if other:
                fraction = (total - family_exits[founder]) / other
                stats["matched"] += 1
                stats["sisters"] += int(advanced == 1)
                stats["unrelated"] += (advanced * (1 - fraction) + (2 - advanced) * fraction) / 2
    return totals


def compare_sisters(intervals, run, output):
    with output.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("plate", "birth_bin_h", "age_h", "pairs", "advanced", "discordant", "matched_pairs",
                         "sister_disagreement", "unrelated_disagreement"))
        for source in (observed_pairs(intervals), simulated_pairs(run)):
            pairs = list(source)
            for width in (1, 3, 6, 12):
                for age in (12, 24):
                    for plate, values in sorted(contrasts(pairs, width, age).items()):
                        n = values["matched"]
                        writer.writerow((plate, width, age, values["pairs"], values["advanced"], values["mixed"], n,
                                         values["sisters"] / n if n else None, values["unrelated"] / n if n else None))
