"""Plate census at the physical withdrawal, after insertions and before transport."""

import csv
import math
from collections import Counter, defaultdict


def _rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            yield round(float(row["time"]), 7), (int(row["cell_id"]), int(row["generation"])), row


class WashLog:
    def __init__(self, folder, washes, events, weights):
        self.cells = {round(w.time, 7): {} for w in washes}
        self.discarded = defaultdict(set)
        self.insertions = defaultdict(set)
        for event in events:
            if event.kind == "wash_loss":
                self.discarded[round(event.time, 7)].add(event.cell)
            if event.kind == "insertion":
                self.insertions[round(event.time, 7)].add((event.cell, 0))
        for time, key, row in _rows(folder / "wash_cells.csv"):
            if time not in self.cells or key in self.cells[time]:
                raise ValueError(f"Unexpected plate census at {time:g} min for {key}")
            self.cells[time][key] = row
        self.removed = defaultdict(Counter)
        for time, key, row in _rows(folder / "wash_cargo.csv"):
            if self.cells.get(time, {}).get(key, {}).get("discarded") != "1":
                raise ValueError(f"Unmatched wash cargo at {time:g} min for {key}")
            for field, (pools, _) in weights.items():
                self.removed[time][field] += float(row["amount_fmol"]) * pools.get(row["quantity"], 0)
        self.totals = Counter()
        self.census = []

    def sample(self, t, history, bath):
        time = round(t, 7)
        for record in reversed(bath.ledger):
            if record["time_min"] != t:
                break
            amount = self.totals[record["substrate"]]
            lost = record["removed_fmol"]
            if amount > lost and not math.isclose(amount, lost, rel_tol=2e-5, abs_tol=1e-12):
                raise ValueError(f"Washed cargo exceeds all recorded removals at {t:g} min")
            # Already included in removed_fmol. Never add this column to the balance.
            record["washed_fmol"] = amount
        if time not in self.cells:
            return
        cells = self.cells.pop(time)
        expected = {life.key: life.death is not None for life in history.current.values()}
        expected.update(dict.fromkeys(self.insertions[time], False))
        if expected != {k: bool(int(r["dead"])) for k, r in cells.items()}:
            raise ValueError(f"Plate census disagrees with the pre-withdrawal population at {t:g} min")
        if {i for (i, _), r in cells.items() if int(r["discarded"])} != self.discarded.pop(time, set()):
            raise ValueError(f"Wash loss differs from lineage events at {t:g} min")
        counts = Counter()
        for row in cells.values():
            viability = "dead" if int(row["dead"]) else "live"
            state = ("attached" if int(row["plate_attached"]) else
                     "suspended" if float(row["plate_gap_um"]) > 0 else "unbound")
            counts[state, viability, int(row["discarded"])] += 1
        for state in ("attached", "unbound", "suspended"):
            for viability in ("live", "dead"):
                kept, lost = (counts[state, viability, i] for i in (0, 1))
                self.census.append(dict(time_min=t, state=state, viability=viability,
                                        before=kept + lost, discarded=lost, retained=kept))
        self.totals.update(self.removed[time])
        return cells

    def finish(self):
        if self.cells or self.discarded:
            raise ValueError("Unobserved plate withdrawal or unscheduled loss")
        return self.census
