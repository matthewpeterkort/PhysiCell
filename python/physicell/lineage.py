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
_MITOTIC = ("mitotic_slippage", "cytokinesis_failure", "missegregation")
_ORDER = {"live_extrusion": 0, **dict.fromkeys(_MITOTIC, 1), "origin_firing": 0, "synthesis_onset": 1, "apoptosis_commitment": 1, "phase_change": 2, "death_onset": 3,
          "division": 4, "loss": 5, "insertion": 6, "wash_loss": 7}
_DETAIL = {"division": "daughter_id", "phase_change": "phase_index", "death_onset": "death_model_index"}
_MOLECULAR = {"origin_firing": "origin", "synthesis_onset": "synthesis", "apoptosis_commitment": "commitment"}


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
            rows = csv.reader(stream)
            columns = {key: i for i, key in enumerate(next(rows, ()))}
            if not columns:
                continue
            time, event, cell = columns["time"], columns["event"], columns["cell_id"]
            for row in rows:
                if row:
                    kind = row[event]
                    detail = _DETAIL.get(kind)
                    yield Event(float(row[time]), kind, int(row[cell]), int(row[columns[detail]]) if detail else None)


@dataclass(slots=True)
class Lifetime:
    cell: int
    generation: int
    start: float
    parent: tuple[int, int] | None = None
    left_censored: bool = False
    inserted: bool = False
    founder: int | None = None
    phases: list[tuple[float, int]] = field(default_factory=list)
    origin: float | None = None
    synthesis: float | None = None
    commitment: float | None = None
    death: float | None = None
    death_model: int | None = None
    cycle_events: list[Event] | None = None
    extrusions: list[float] | None = None
    removal: float | None = None
    washed: bool = False
    division: float | None = None

    @property
    def key(self):
        return self.cell, self.generation

    def phase_at(self, time):
        return next((phase for at, phase in reversed(self.phases) if at <= time), None)

    def outcome(self, horizon, *, synthesis_phase):
        terminal = min(t for t in (self.death, self.division, self.removal, horizon) if t is not None)
        synthesis = next((t for t, p in self.phases if p == synthesis_phase and t <= terminal), None)
        exit_time = next((t for t, p in self.phases if synthesis is not None and synthesis < t <= terminal
                          and p != synthesis_phase), None)
        state = ("death" if terminal == self.death else "division" if terminal == self.division else
                 "live_removal" if terminal == self.removal else "right_censored")
        return {
            "cell_id": self.cell, "generation": self.generation, "start_min": self.start,
            "parent_id": self.parent[0] if self.parent else None,
            "parent_generation": self.parent[1] if self.parent else None,
            "left_censored": self.left_censored, "founder": self.founder, "end_min": terminal, "outcome": state,
            "origin_min": self.origin, "s_entry_min": synthesis, "synthesis_min": self.synthesis,
            "s_exit_min": exit_time,
            "age_at_s_min": synthesis - self.start if synthesis is not None and not self.left_censored else None,
            "commitment_min": self.commitment, "death_min": self.death, "disposal_min": self.removal,
            "division_min": self.division, "death_model_index": self.death_model,
        }


@dataclass(slots=True)
class ObservedLifetime:
    """One field's visible interval for one biological generation."""

    field: str
    cell: int
    generation: int
    start: float
    founder: int
    parent: tuple[int, int] | None = None
    excluded_reason: str | None = None
    last_visible: float | None = None
    end: float | None = None
    end_reason: str | None = None
    death_onset: float | None = None
    visible_death: float | None = None
    corpse_removal: float | None = None
    last_g1: float | None = None
    first_s: float | None = None
    followup_phase: str | None = None

    def sample_phase(self, time, phase, followup_age):
        if self.first_s is None:
            if phase == "pre_s":
                self.last_g1 = time
            elif phase == "entered_s":
                self.first_s = time
        if followup_age is not None and math.isclose(time - self.start, followup_age, abs_tol=1e-7, rel_tol=0):
            self.followup_phase = phase

    def outcome_at(self, age):
        cutoff = self.start + age
        if self.visible_death is not None and self.visible_death <= cutoff:
            return "dead"
        if self.end_reason == "division" and self.end <= cutoff:
            return "divided"
        return self.followup_phase or "unknown"

    @property
    def key(self):
        return self.cell, self.generation

    def row(self):
        return {"field": self.field, "cell_id": self.cell, "generation": self.generation,
                "parent_id": self.parent[0] if self.parent else None,
                "parent_generation": self.parent[1] if self.parent else None,
                "founder": self.founder, "start_min": self.start, "last_visible_min": self.last_visible,
                "end_min": self.end, "end_reason": self.end_reason,
                "excluded_reason": self.excluded_reason, "death_onset_min": self.death_onset,
                "visible_death_min": self.visible_death, "corpse_removal_min": self.corpse_removal,
                "last_g1_min": self.last_g1, "first_s_bin_min": self.first_s}


@dataclass(frozen=True, slots=True)
class SisterDaughter:
    """One selected daughter and the events observed during her fixed follow-up."""

    source: str
    dose_nM: float
    plate: str
    field: str
    family_id: str
    mother_id: str
    mother_generation: int
    cell_id: str
    generation: int
    birth_min: float
    age_min: float
    outcome: str
    censor_reason: str | None = None
    cohort: tuple[tuple[str, str], ...] = ()
    event_times: tuple[tuple[str, float | None], ...] = ()
    reporter_left_censored: bool = False

    def __post_init__(self):
        if not self.source or not self.plate or not self.field or not self.family_id:
            raise ValueError("Sister daughters need source, plate, field and family identity")
        if not self.mother_id or not self.cell_id or self.mother_generation < 0 or self.generation < 1:
            raise ValueError("Sister daughters need distinct mother and daughter identities")
        if (not math.isfinite(self.dose_nM) or self.dose_nM < 0 or not math.isfinite(self.birth_min)
                or self.birth_min < 0 or not math.isfinite(self.age_min) or self.age_min <= 0):
            raise ValueError("Invalid dose, birth time or follow-up age")
        if self.outcome not in {"divided", "dead", "alive_undivided", "unknown"}:
            raise ValueError(f"Unknown daughter outcome {self.outcome}")
        if self.outcome == "unknown" and not self.censor_reason:
            raise ValueError("An unknown outcome needs a censor reason")
        if len(dict(self.event_times)) != len(self.event_times):
            raise ValueError("Duplicate sister timing field")
        if any(value is not None and (not math.isfinite(value) or value < 0)
               for _, value in self.event_times):
            raise ValueError("Sister event times must be finite nonnegative minutes")

    @property
    def pair_key(self):
        return (self.source, self.dose_nM, self.plate, self.field, self.cohort, self.family_id, self.mother_id,
                self.mother_generation, self.generation)

    @property
    def matching_stratum(self):
        return (self.source, self.dose_nM, self.plate, self.field, self.cohort, self.generation)

    def event_time(self, name):
        return dict(self.event_times).get(name)


@dataclass(frozen=True, slots=True)
class SisterPair:
    """Two distinct daughters of the same mother, ordered by stable daughter ID."""

    daughters: tuple[SisterDaughter, SisterDaughter]

    def __post_init__(self):
        if len(self.daughters) != 2:
            raise ValueError("A sister pair has exactly two daughters")
        a, b = self.daughters
        if a.pair_key != b.pair_key or a.cell_id == b.cell_id:
            raise ValueError("Sister daughters need one shared mother and distinct IDs")
        if not math.isclose(a.birth_min, b.birth_min, abs_tol=1e-6, rel_tol=0):
            raise ValueError("Sisters must have equal birth times")

    @property
    def key(self):
        return self.daughters[0].pair_key

    @property
    def family_id(self):
        return self.daughters[0].family_id


@dataclass(frozen=True, slots=True)
class IncompleteSisterGroup:
    key: tuple
    daughters: tuple[SisterDaughter, ...]
    missing_sisters: int


@dataclass(frozen=True, slots=True)
class SisterPairing:
    pairs: tuple[SisterPair, ...]
    incomplete: tuple[IncompleteSisterGroup, ...]

    @property
    def missing_sisters(self):
        return sum(group.missing_sisters for group in self.incomplete)


def pair_daughters(daughters, *, expected_keys=()):
    """Pair only complete, distinct, equal-birth daughters and count missing sisters."""
    groups = defaultdict(list)
    for daughter in daughters:
        groups[daughter.pair_key].append(daughter)
    for key in expected_keys:
        groups.setdefault(tuple(key), [])
    pairs, incomplete = [], []
    for key, rows in groups.items():
        rows = tuple(sorted(rows, key=lambda row: row.cell_id))
        if len(rows) > 2:
            raise ValueError(f"More than two daughter records for one mother {key}")
        if len(rows) != 2:
            incomplete.append(IncompleteSisterGroup(key, rows, max(0, 2 - len(rows))))
            continue
        pairs.append(SisterPair(rows))
    return SisterPairing(tuple(pairs), tuple(incomplete))


def sister_outcome_contrasts(pairs, *, birth_bin_min):
    """Compare scored sister outcomes with scored daughters from other founder families."""
    if not math.isfinite(birth_bin_min) or birth_bin_min <= 0:
        raise ValueError("Use a positive birth matching window")
    groups = defaultdict(list)
    pair_bins = {}
    for index, pair in enumerate(pairs):
        a = pair.daughters[0]
        birth_bin = math.floor(a.birth_min / birth_bin_min)
        key = (*a.matching_stratum, birth_bin)
        groups[key].extend((index, daughter) for daughter in pair.daughters if daughter.outcome != "unknown")
        pair_bins[index] = key
    result = []
    for index, pair in enumerate(pairs):
        a, b = pair.daughters
        key = pair_bins[index]
        row = {"pair": pair, "birth_bin": key[-1], "sister_disagreement": None,
               "unrelated_disagreement": None, "unrelated_daughters": 0}
        if a.outcome == "unknown" or b.outcome == "unknown":
            result.append(row)
            continue
        row["sister_disagreement"] = int(a.outcome != b.outcome)
        unrelated = [daughter for other, daughter in groups[key]
                     if other != index and daughter.family_id != pair.family_id]
        row["unrelated_daughters"] = len(unrelated)
        if unrelated:
            row["unrelated_disagreement"] = sum(
                daughter.outcome != comparison.outcome
                for daughter in (a, b) for comparison in unrelated
            ) / (2 * len(unrelated))
        result.append(row)
    return result


class ObservedCohort:
    """Track sampled field visibility separately from whole-well cell fate."""

    def __init__(self, field, *, excluded_ids=(), followup_age=None):
        self.field = field
        self.excluded_ids = set(map(int, excluded_ids))
        self.tracks = {}
        self.started = False
        self.initial = set()
        self.followup_age = followup_age

    def observe(self, time, ids, history, *, detected_deaths=(), phase_calls=None):
        """Apply one usable image to the field cohort; exits are censoring events."""
        if not math.isfinite(time):
            raise ValueError("Observed frame time must be finite")
        visible_ids = {int(cell) for cell in ids}
        detected = set(map(int, detected_deaths))
        current = history.current
        lives = {cell: current[cell] for cell in visible_ids if cell in current}
        if not self.started:
            self.started = True
            for cell in sorted(visible_ids):
                life = lives[cell]
                reason = "excluded_id" if cell in self.excluded_ids else None
                track = self._start(life, time, reason)
                if reason is None and life.death is None:
                    self.initial.add(life.key)
                if life.death is not None and cell in detected and reason is None:
                    track.visible_death = time

        present = {life.key for life in lives.values()}
        visible_parents = {life.parent for life in lives.values()}
        for key, track in self.tracks.items():
            if track.end_reason is not None:
                continue
            life = history.life_by_key.get(key)
            if life is None:
                continue
            track.death_onset = life.death
            if life.death is not None and life.removal is not None:
                track.corpse_removal = life.removal
            if key in present:
                track.last_visible = time
                if life.death is not None and life.cell in detected and track.visible_death is None:
                    track.visible_death = time
                continue
            if key in visible_parents and life.division is not None and life.division <= time:
                self._end(track, time, "division")
            elif life.removal is not None and life.removal <= time:
                self._end(track, life.removal, "corpse_removal" if life.death is not None else "live_removal")
            else:
                self._end(track, time, "field_exit")

        for cell, life in lives.items():
            if life.key in self.tracks or cell in self.excluded_ids:
                continue
            parent = self.tracks.get(life.parent) if life.parent is not None else None
            if parent is None or parent.end_reason != "division" or parent.end != time:
                continue
            track = self._start(life, time)
            track.last_visible = time
            if life.death is not None and cell in detected:
                track.visible_death = time

        for cell, phase in (phase_calls or {}).items():
            track = self.tracks.get(lives[cell].key)
            if track is not None and track.end_reason is None:
                track.sample_phase(time, phase, self.followup_age)

    def first_daughters(self, latest_birth):
        """Only descendants first seen in this field at the observed division."""
        for track in self.tracks.values():
            if track.parent not in self.initial or track.start > latest_birth or track.excluded_reason:
                continue
            yield {"field": self.field, "cell_id": track.cell, "generation": track.generation,
                   "mother_id": track.parent[0], "mother_generation": track.parent[1],
                   "birth_min": track.start, "age_min": self.followup_age,
                   "status": track.outcome_at(self.followup_age)}

    def finish(self, time):
        """Right-censor still visible tracks at the final usable sampled frame."""
        for track in self.tracks.values():
            if track.end_reason is None:
                self._end(track, time, "last_usable_frame")
        return [track.row() for track in self.tracks.values()]

    def _start(self, life, time, reason=None):
        track = ObservedLifetime(self.field, life.cell, life.generation, time, life.founder,
                                 life.parent, reason, time if reason is None else None,
                                 time if reason is not None else None,
                                 "excluded" if reason else None,
                                 life.death, None, life.removal if life.death is not None else None)
        self.tracks[life.key] = track
        return track

    @staticmethod
    def _end(track, time, reason):
        track.end = time
        track.end_reason = reason


def eligible_mother(start, division, inserted, anchor, latest_birth):
    present = start < anchor - 1e-7 if inserted else start <= anchor + 1e-7
    return present and division is not None and anchor + 1e-7 < division <= latest_birth


class WellHistory:
    """Keep one lifetime per biological cell and one current occupant per stable ID."""

    def __init__(self, initial_ids, dead, events, *, start=0.0):
        self.time = start
        self.current = {}
        self.life_by_key = {}
        self.seen = set()
        self.tracks = []
        self.needs_initial_phase = False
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
        else:
            self.needs_initial_phase = True
        self.tracks.append(track)
        self.life_by_key[track.key] = track
        self.current[cell] = track
        return track

    def _apply(self, event):
        t, kind = event.time, event.kind
        if kind == "insertion":
            life = self._add(event.cell, t)
            life.left_censored = life.inserted = True
        else:
            life = self.current.get(event.cell)
            if life is None or (life.death is not None and kind not in ("loss", "wash_loss")):
                raise ValueError(f"Event on a missing or dead cell {event}")
            if kind == "phase_change":
                life.phases.append((t, event.detail))
            elif kind == "live_extrusion":
                if life.extrusions is None:
                    life.extrusions = []
                life.extrusions.append(t)
            elif kind in _MITOTIC:
                if life.cycle_events is None:
                    life.cycle_events = []
                life.cycle_events.append(event)
            elif kind == "death_onset":
                life.death, life.death_model = t, event.detail
            elif kind == "division":
                if event.detail == life.cell or life.commitment is not None:
                    raise ValueError(f"Invalid division {event}")
                life.division = t
                self._add(life.cell, t, life)
                self._add(event.detail, t, life)
            elif kind in ("loss", "wash_loss"):
                life.washed = kind == "wash_loss"
                if life.washed:
                    self.total["wash_live" if life.death is None else "wash_dead"] += 1
                life.removal = t
                del self.current[event.cell]
                kind = "live_removal" if life.death is None else "corpse_removal"
            else:
                attr = _MOLECULAR[kind]
                if getattr(life, attr) is None:
                    setattr(life, attr, t)
                elif attr != "commitment" and life.cycle_events:
                    # A failed mitosis permits a new round within the same biological lifetime.
                    for previous in reversed(life.cycle_events):
                        if previous.kind in ("mitotic_slippage", "cytokinesis_failure") and previous.time < t:
                            life.cycle_events.append(event)
                            break
                        if previous.kind == kind:
                            raise ValueError(f"Repeated {kind} in one replication round of {life.key}")
                    else:
                        raise ValueError(f"Repeated {kind} in {life.key}")
                else:
                    raise ValueError(f"Repeated {kind} in {life.key}")
        self.total[kind] += 1

    def reconcile(self, time, ids, dead):
        """Advance through events, then check IDs, viability and the live-count identity."""
        if not math.isfinite(time) or time < self.time:
            raise ValueError("Frames must be chronological")
        self.time = time
        while self.cursor < len(self.events):
            event = self.events[self.cursor]
            delta = event.time - time
            if delta > 1e-7 or (event.kind in ("insertion", "wash_loss") and delta >= -1e-7):
                break
            self._apply(event)
            self.cursor += 1
        ids, dead = np.asarray(ids), np.asarray(dead, dtype=bool)
        # Convert once in NumPy instead of boxing each memory-mapped scalar repeatedly.
        cells = ids.tolist()
        if len(cells) != len(self.current) or len(set(cells)) != len(cells) or any(
            i not in self.current or (self.current[i].death is not None) != d
            for i, d in zip(cells, dead.tolist(), strict=True)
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

    def record_initial_phases(self, ids, codes, dead, indices):
        """Only lifetimes without a phase event need their phase from the image."""
        if not self.needs_initial_phase:
            return
        for cell, code, is_dead in zip(ids.tolist(), codes.tolist(), dead.tolist(), strict=True):
            life = self.current[cell]
            if not is_dead and not life.phases:
                life.phases.append((life.start, indices[int(code)]))
        self.needs_initial_phase = False

    def first_daughters(self, *, anchor, latest_birth, age, synthesis_phase):
        """Follow only daughters of cells alive at the anchor for the same potential duration."""
        if latest_birth < anchor or age <= 0 or latest_birth + age > self.time + 1e-7:
            raise ValueError("Daughter follow-up exceeds the observed time window")
        mothers = {life.key for life in self.tracks if eligible_mother(
            life.start, life.division, life.inserted, anchor, latest_birth)}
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


def transition_rows(tracks, frames, *, dt, phase_names, columns, identity):
    """Bracket native events by observations from the same lifetime, including censored births."""
    from bisect import bisect_left

    siblings = defaultdict(list)
    for life in tracks:
        if life.parent is not None:
            siblings[life.parent].append(life.key)
    times = sorted(step * dt for step in frames)
    requests = defaultdict(list)
    events = []
    for life in tracks:
        sister = next((key for key in siblings.get(life.parent, ()) if key != life.key), None)
        transitions = [("birth" if life.parent else "initial", life.start),
                       ("origin", life.origin), ("incorporation", life.synthesis),
                       ("commitment", life.commitment), ("death", life.death),
                       ("division", life.division), ("removal", life.removal)]
        transitions.extend(("enter_" + phase_names[index], at) for at, index in life.phases if at > life.start)
        for event, at in transitions:
            if at is None:
                continue
            row = dict(identity, cell_id=life.cell, generation=life.generation, founder=life.founder,
                       parent_id=life.parent[0] if life.parent else None,
                       parent_generation=life.parent[1] if life.parent else None,
                       sister_id=sister[0] if sister else None, event=event, time_min=at)
            events.append(row)
            i = bisect_left(times, at)
            for side, j in (("before", i - 1), ("at_or_after", i)):
                row[side + "_min"] = None
                for col in columns:
                    row[side + "_" + col] = None
                if not 0 <= j < len(times):
                    continue
                sample = times[j]
                if (sample < life.start or (life.division is not None and sample >= life.division)
                        or (life.removal is not None and sample >= life.removal)):
                    continue
                requests[sample].append((life.cell, row, side))
    for step, frame in frames.items():
        at = step * dt
        if at not in requests or not frame.cell_count:
            continue
        indices = {int(cell): i for i, cell in enumerate(frame.cell_column("ID"))}
        values = {key: frame.cell_column(key) for key in columns}
        if any(column.ndim != 1 for column in values.values()):
            raise ValueError("Transition readouts must be scalar cell columns")
        for cell, row, side in requests[at]:
            if cell in indices:
                row[side + "_min"] = at
                for key, column in values.items():
                    row[side + "_" + key] = column[indices[cell]]
    yield from sorted(events, key=lambda row: (row["time_min"], row["cell_id"], row["generation"]))
