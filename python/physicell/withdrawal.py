"""Challenge-based readouts. These rules never change native cell fate."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True, kw_only=True)
class WithdrawalObservation:
    challenge_min: float
    followup_min: float
    pulse_min: float
    min_gain_fmol: float
    viable_generations: int
    viability_minima: Mapping[str, float] = field(default_factory=dict)
    panel: tuple[str, ...] = ()
    progress_column: str = "replication_progress"
    energy_minima: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self):
        values = (self.challenge_min, self.followup_min, self.pulse_min, self.min_gain_fmol,
                  *self.viability_minima.values(), *self.energy_minima.values())
        if (any(isinstance(x, bool) or not math.isfinite(x) or x < 0 for x in values)
                or not 0 < self.pulse_min <= self.followup_min
                or type(self.viable_generations) is not int or self.viable_generations < 1):
            raise ValueError("Invalid rechallenge time, observation limit or viable generation count")
        if (isinstance(self.panel, str) or len(set(self.panel)) != len(self.panel)
                or any(not isinstance(key, str) or not key
                       for key in (*self.panel, *self.viability_minima, *self.energy_minima, self.progress_column))):
            raise ValueError("Select named scalar withdrawal markers")

    @property
    def end(self):
        return self.challenge_min + self.followup_min


class WithdrawalTracks:
    """Join sampled markers to native lifetimes, including the retained mother's ID."""

    def __init__(self, rule, phases):
        self.rule = rule
        self.phases = list(phases)
        self.samples = defaultdict(dict)
        self.times = set()
        self.exhaustion = {}

    def observe(self, time, frame, history, ids, dead):
        rule = self.rule
        if rule.challenge_min <= time <= rule.end and len(ids) and rule.energy_minima:
            for name, minimum in rule.energy_minima.items():
                values = frame.cell_column(name)
                for i, cell in enumerate(ids):
                    if not dead[i] and values[i] < minimum:
                        self.exhaustion.setdefault(history.current[int(cell)].key, time)
        for at in (rule.challenge_min, rule.challenge_min + rule.pulse_min, rule.end):
            if math.isclose(time, at, rel_tol=0, abs_tol=1e-7):
                self.times.add(at)
                break
        else:
            return
        if not len(ids):
            return
        names = {*rule.viability_minima, *rule.panel, rule.progress_column}
        values = {key: frame.cell_column(key) for key in names}
        for index, cell in enumerate(ids):
            if not dead[index]:
                key = history.current[int(cell)].key
                self.samples[at][key] = {name: float(column[index]) for name, column in values.items()}

    def rows(self, tracks):
        rule = self.rule
        start, end = rule.challenge_min, rule.end
        by_key = {life.key: life for life in tracks}
        if start not in self.times:
            raise ValueError("The withdrawal challenge needs a sampled frame")
        viability = rule.viability_minima
        def viable(row):
            return row is not None and all(row[k] >= minimum for k, minimum in viability.items())

        viable_depth = defaultdict(int)
        for key, sample in self.samples[end].items():
            if viable(sample) and key not in self.exhaustion:
                child = by_key[key]
                while child.parent is not None and child.start > start:
                    mother = by_key[child.parent]
                    if mother.key in self.exhaustion:
                        break
                    viable_depth[mother.key] = max(viable_depth[mother.key], by_key[key].generation - mother.generation)
                    child = mother
        for key, opening in self.samples[start].items():
            life = by_key[key]
            first = life.phase_at(start)
            last = life.phase_at(end)
            pulse = self.samples[start + rule.pulse_min].get(key)
            gain = pulse[rule.progress_column] - opening[rule.progress_column] if pulse else None
            entered = next((at for at, phase in life.phases
                            if start < at <= end and phase == self.phases.index("S")), None)
            terminal = min(x for x in (end, life.division, life.death, life.removal, max(self.times)) if x is not None)
            final = self.samples[end].get(key)
            if not viable(opening):
                outcome = "failed_viability"
            elif life.death is not None and life.death <= end:
                outcome = "death"
            elif key in self.exhaustion:
                outcome = "energy_exhaustion"
            elif end not in self.times:
                outcome = "insufficient_followup"
            elif life.division is not None and life.division <= end:
                outcome = "productive_division" if viable_depth[key] >= rule.viable_generations else "division_only"
            elif final is None or first is None or last is None:
                outcome = "insufficient_followup"
            elif not viable(final):
                outcome = "failed_viability"
            elif self.phases[first] == "G1" and entered is not None:
                outcome = "reentry"
            elif self.phases[last] == "S":
                outcome = "ongoing_s" if gain is None or gain > rule.min_gain_fmol else "s_arrest"
            elif self.phases[last] != "G1":
                outcome = "post_s_arrest"
            elif pulse is None:
                outcome = "insufficient_followup"
            else:
                outcome = "viable_withdrawal"
            row = dict(cell_id=life.cell, generation=life.generation, challenge_min=start,
                       challenge_phase=self.phases[first] if first is not None else None,
                       first_energy_shortfall_min=self.exhaustion.get(key),
                       observed_min=terminal - start, outcome=outcome, s_entry_min=entered,
                       pulse_gain_fmol=gain, pulse_positive=None if gain is None else gain > rule.min_gain_fmol,
                       reentered_from_g1=first == self.phases.index("G1") and entered is not None,
                       viable_descendant_generations=viable_depth[key])
            for marker in rule.panel:
                row["challenge_" + marker] = opening[marker]
                row["final_" + marker] = final[marker] if final else None
            yield row
