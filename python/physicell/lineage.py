"""Reconcile a closed well with its division, death, removal and insertion logs."""

from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# An insertion occurs after the image at that time. Phase changes belong to
# the mother when a live division and a phase change have the same timestamp.
_ORDER = {"origin_firing": 0, "synthesis_onset": 1, "apoptosis_commitment": 1, "phase_change": 2, "death_onset": 3,
          "division": 4, "loss": 5, "insertion": 6}


@dataclass(frozen=True, slots=True)
class Event:
    time: float
    kind: str
    cell: int
    detail: int | None = None

    def __post_init__(self):
        if self.kind not in _ORDER or self.cell < 0 or not math.isfinite(self.time) or self.time < 0:
            raise ValueError(f"Invalid lineage event {self}")
        if self.kind in ("division", "phase_change", "death_onset") and (self.detail is None or self.detail < 0):
            raise ValueError(f"Missing event detail in {self}")


def read_events(folder):
    """Read native logs without converting 64-bit IDs through floating point."""
    for name in ("lineage.csv", "cell_fate.csv"):
        path = Path(folder) / name
        if name == "cell_fate.csv" and not path.exists():
            continue
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                key = {"division": "daughter_id", "phase_change": "phase_index",
                       "death_onset": "death_model_index"}.get(row["event"])
                yield Event(float(row["time"]), row["event"], int(row["cell_id"]), int(row[key]) if key else None)


@dataclass(slots=True)
class Lifetime:
    cell: int
    generation: int
    start: float
    parent: tuple[int, int] | None = None
    left_censored: bool = False
    founder: int | None = None
    phases: list[tuple[float, int]] = field(default_factory=list)
    origin: float | None = None
    synthesis: float | None = None
    commitment: float | None = None
    death: float | None = None
    death_model: int | None = None
    removal: float | None = None
    division: float | None = None

    @property
    def key(self):
        return self.cell, self.generation

    def phase_at(self, time):
        return next((phase for at, phase in reversed(self.phases) if at <= time), None)

    def outcome(self, horizon, *, synthesis_phase):
        terminal = min(t for t in (self.death, self.division, self.removal, horizon) if t is not None)
        synthesis = next((t for t, p in self.phases if p == synthesis_phase and t <= terminal), None)
        state = ("death" if terminal == self.death else "division" if terminal == self.division else
                 "live_removal" if terminal == self.removal else "right_censored")
        return {
            "cell_id": self.cell, "generation": self.generation, "start_min": self.start,
            "parent_id": self.parent[0] if self.parent else None,
            "parent_generation": self.parent[1] if self.parent else None,
            "left_censored": self.left_censored, "founder": self.founder, "end_min": terminal, "outcome": state,
            "origin_min": self.origin, "s_entry_min": synthesis, "synthesis_min": self.synthesis,
            "age_at_s_min": synthesis - self.start if synthesis is not None and not self.left_censored else None,
            "commitment_min": self.commitment, "death_min": self.death, "disposal_min": self.removal,
            "division_min": self.division, "death_model_index": self.death_model,
        }


class WellHistory:
    """Keep one lifetime per biological cell and one current occupant per stable ID."""

    def __init__(self, initial_ids, dead, events, *, start=0.0):
        self.time = start
        self.current = {}
        self.seen = set()
        self.tracks = []
        self.total = Counter()
        self.fields = {}
        for cell, is_dead in zip(initial_ids, dead, strict=True):
            track = self._add(int(cell), start)
            track.left_censored = True
            if is_dead:
                track.death = start
        self.initial_live = sum(track.death is None for track in self.tracks)
        self.events = sorted(events, key=lambda item: (item.time, _ORDER[item.kind], item.cell))
        self.cursor = 0
        if self.events and self.events[0].time < start:
            raise ValueError("Event before the starting image")

    def _add(self, cell, time, mother=None):
        continuing = mother is not None and cell == mother.cell
        if not continuing and cell in self.seen:
            raise ValueError(f"Duplicate stable ID {cell}")
        self.seen.add(cell)
        track = Lifetime(cell, mother.generation + 1 if mother else 0, time, mother.key if mother else None)
        track.founder = mother.founder if mother else cell
        if mother and mother.phases and mother.phases[-1][0] == time:
            track.phases.append(mother.phases[-1])
        self.tracks.append(track)
        self.current[cell] = track
        return track

    def _apply(self, event):
        t, kind = event.time, event.kind
        if kind == "insertion":
            self._add(event.cell, t).left_censored = True
        else:
            life = self.current.get(event.cell)
            if life is None or (life.death is not None and kind != "loss"):
                raise ValueError(f"Event on a missing or dead cell {event}")
            if kind == "phase_change":
                life.phases.append((t, event.detail))
            elif kind == "death_onset":
                life.death, life.death_model = t, event.detail
            elif kind == "division":
                if event.detail == life.cell or life.commitment is not None:
                    raise ValueError(f"Invalid division {event}")
                life.division = t
                self._add(life.cell, t, life)
                self._add(event.detail, t, life)
            elif kind == "loss":
                life.removal = t
                del self.current[event.cell]
                kind = "live_removal" if life.death is None else "corpse_removal"
            else:
                attr = {"origin_firing": "origin", "synthesis_onset": "synthesis",
                        "apoptosis_commitment": "commitment"}[kind]
                if getattr(life, attr) is not None:
                    raise ValueError(f"Repeated {kind} in {life.key}")
                setattr(life, attr, t)
        self.total[kind] += 1

    def reconcile(self, time, ids, dead):
        """Advance through events, then check IDs, viability and the live-count identity."""
        if not math.isfinite(time) or time < self.time:
            raise ValueError("Frames must be chronological")
        self.time = time
        while self.cursor < len(self.events):
            event = self.events[self.cursor]
            delta = event.time - time
            if delta > 1e-7 or (event.kind == "insertion" and delta >= -1e-7):
                break
            self._apply(event)
            self.cursor += 1
        ids, dead = np.asarray(ids), np.asarray(dead, dtype=bool)
        if len(ids) != len(self.current) or len(set(ids)) != len(ids) or any(
            int(i) not in self.current or (self.current[int(i)].death is not None) != d
            for i, d in zip(ids, dead, strict=True)
        ):
            raise ValueError(f"Snapshot IDs or viability disagree with events at {time:g} min")
        live = len(ids) - int(dead.sum())
        expected = (self.initial_live + self.total["insertion"] + self.total["division"]
                    - self.total["death_onset"] - self.total["live_removal"])
        if live != expected:
            raise ValueError(f"Unreconciled live count at {time:g} min")
        return {"time_min": time, "live": live, "dead_present": len(ids) - live,
                **{kind: self.total[kind] for kind in ("insertion", "division", "death_onset", "live_removal",
                                                       "corpse_removal")}}

    def first_daughters(self, *, anchor, latest_birth, age, synthesis_phase):
        """Follow only daughters of cells alive at the anchor for the same potential duration."""
        if latest_birth < anchor or age <= 0 or latest_birth + age > self.time + 1e-7:
            raise ValueError("Daughter follow-up exceeds the observed time window")
        mothers = {life.key for life in self.tracks if life.start <= anchor and life.division is not None
                   and anchor < life.division <= latest_birth}
        for child in self.tracks:
            if child.parent not in mothers:
                continue
            cutoff = child.start + age
            if child.division is not None and child.division <= cutoff:
                status = "divided"
            elif child.death is not None and child.death <= cutoff:
                status = "dead"
            elif child.removal is not None and child.removal <= cutoff:
                status = "live_removal"
            else:
                status = "entered_s" if any(t <= cutoff and p == synthesis_phase for t, p in child.phases) else "pre_s"
            yield {"cell_id": child.cell, "generation": child.generation, "mother_id": child.parent[0],
                   "mother_generation": child.parent[1], "birth_min": child.start, "age_min": age, "status": status}

    def field_crossings(self, name, ids):
        """Track observed lifetimes. Field exits are censored, never counted as deaths."""
        visible = {self.current[int(i)].key for i in ids}
        previous = self.fields.get(name, visible)
        self.fields[name] = visible
        entries = visible - previous
        exits = previous - visible
        # An ongoing lifetime first seen inside the field entered between images.
        continuing = {self.current[i].key for i, _ in exits if i in self.current}
        return entries, exits, exits & continuing


def sister_contrasts(lifetimes, *, birth_bin_min, density_bin, age_min):
    """Pair two daughters with unrelated cells in the same well, birth, generation and density stratum.

    Supply one row per daughter with measured maternal coverage. Include
    deaths as competing events. A censored observation before the requested
    age cannot be scored as a non-entry.
    """
    if not all(math.isfinite(x) and x > 0 for x in (birth_bin_min, density_bin, age_min)):
        raise ValueError("Use positive matching windows and follow-up")
    groups = defaultdict(lambda: defaultdict(list))
    for row in lifetimes:
        rho = row["maternal_coverage"]
        if rho is None or not math.isfinite(rho) or row["parent_id"] is None:
            continue
        duration = row["end_min"] - row["start_min"]
        entry = row["age_at_s_min"]
        if entry is None and duration < age_min and row["outcome"] in ("right_censored", "live_removal"):
            continue
        stratum = (row["well"], row["generation"], math.floor(row["start_min"] / birth_bin_min),
                   math.floor(rho / density_bin))
        groups[stratum][row["parent_id"], row["parent_generation"]].append(
            (row["founder"], entry is not None and entry <= age_min, entry, row.get("inherited_loci")))
    for key, families in groups.items():
        daughters = [d for family in families.values() for d in family]
        for parent, pair in families.items():
            if len(pair) != 2:
                continue
            a, b = pair
            unrelated = [d for d in daughters if d[0] != a[0]]
            def difference(x, y):
                return abs(x - y) if x is not None and y is not None else None
            yield {"well": key[0], "generation": key[1], "birth_bin": key[2], "density_bin": key[3],
                   "parent_id": parent[0], "parent_generation": parent[1], "sister_disagreement": int(a[1] != b[1]),
                   "both_entered": a[1] and b[1], "entry_difference_min": difference(a[2], b[2]),
                   "inherited_loci_difference": difference(a[3], b[3]), "unrelated_cells": len(unrelated),
                   "unrelated_disagreement": (sum(x[1] != d[1] for x in pair for d in unrelated)
                                              / (2 * len(unrelated)) if unrelated else None)}
