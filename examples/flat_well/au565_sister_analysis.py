"""Compare AU565 sisters across released intervals and saved native runs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median

from physicell.lineage import SisterDaughter, eligible_mother, pair_daughters, sister_outcome_contrasts

_EVENTS = ("first_incorporation", "native_s_entry", "native_s_exit", "reporter_crossing",
           "reported_g1_sg2", "division", "death")


@dataclass(frozen=True, slots=True)
class SisterData:
    source: str
    dose_nM: float
    daughters: tuple[SisterDaughter, ...]
    expected_pair_keys: tuple[tuple, ...]
    lifetimes: tuple[dict, ...]
    field_exit_reason_available: bool = False
    treatment_min: float | None = None


@dataclass(slots=True)
class _ReleasedCell:
    plate: str
    field: str
    family: str
    cell_id: str
    generation: int
    parent_id: str | None
    phases: dict[str, tuple[float, float, str, int]]

    @property
    def birth_min(self):
        return min(row[0] for row in self.phases.values())

    @property
    def end_min(self):
        return max(start + duration for start, duration, _, _ in self.phases.values())

    @property
    def division_min(self):
        row = self.phases.get("sg2")
        return row[0] + row[1] if row and row[2] == "advance" else None


def _finite(value, label, *, allow_empty=False):
    if allow_empty and value in (None, ""):
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Invalid {label}: {value}")
    return result


def _released_cells(path, dose_nM):
    cells = {}
    found_dose = False
    with Path(path).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            dose = _finite(row["dose_nM"], "dose")
            if not math.isclose(dose, dose_nM, abs_tol=1e-9, rel_tol=0):
                continue
            found_dose = True
            phase = row["phase"].lower()
            outcome = row["outcome"].lower()
            if phase not in ("g1", "sg2") or outcome not in ("advance", "death", "censor"):
                raise ValueError(f"Invalid released interval {row}")
            start = _finite(row["phase_entry_hours"], "phase entry") * 60
            duration = _finite(row["duration_hours"], "duration") * 60
            if start < 0 or duration < 0 or row["cell_index"] == "":
                raise ValueError(f"Invalid released cell interval {row}")
            key = row["plate"], row["file"], row["lineage"], row["cell_index"]
            parent = row["parent_index"] or None
            cell = cells.get(key)
            if cell is None:
                cell = _ReleasedCell(row["plate"], row["file"], f"{row['file']}:{row['lineage']}", row["cell_index"],
                                     int(row["generation"]), parent, {})
                cells[key] = cell
            if cell.generation != int(row["generation"]) or cell.parent_id != parent or phase in cell.phases:
                raise ValueError(f"Inconsistent or duplicate released lifetime interval {key}")
            daughters = int(row["recorded_daughters"])
            if daughters < 0 or (phase == "sg2" and outcome == "advance" and daughters not in (0, 2)):
                raise ValueError(f"Invalid recorded daughter count in {row}")
            cell.phases[phase] = start, duration, outcome, daughters
    if not found_dose:
        raise ValueError(f"No released intervals found at dose {dose_nM:g} nM")
    return cells


def _released_terminal(cell):
    g1 = cell.phases.get("g1")
    sg2 = cell.phases.get("sg2")
    if g1 and g1[2] == "death":
        return "death", g1[0] + g1[1], "g1"
    if g1 and g1[2] == "censor":
        return "censor", g1[0] + g1[1], "g1"
    if sg2:
        return sg2[2], sg2[0] + sg2[1], "sg2"
    return "censor", cell.end_min, "g1"


def _released_outcome(cell, age_min):
    cutoff = cell.birth_min + age_min
    event_times = {name: None for name in _EVENTS}
    g1 = cell.phases.get("g1")
    sg2 = cell.phases.get("sg2")
    if g1 and g1[2] == "advance":
        event_times["reported_g1_sg2"] = g1[0] + g1[1]
    if sg2 and sg2[2] == "advance":
        event_times["division"] = sg2[0] + sg2[1]
    terminal, at, phase = _released_terminal(cell)
    if terminal == "death":
        event_times["death"] = at
    if terminal == "death" and at <= cutoff:
        return "dead", None, event_times
    if terminal == "advance" and phase == "sg2" and at <= cutoff:
        return "divided", None, event_times
    if terminal == "censor" and at < cutoff:
        return "unknown", "early_censor", event_times
    return "alive_undivided", None, event_times


def read_released(path, *, dose_nM, latest_birth_min=47 * 60, age_min=48 * 60):
    """Read the released G1/SG2 intervals for one explicit exposure dose."""
    cells = _released_cells(path, dose_nM)
    daughters, expected, lifetime_rows = [], [], []
    for cell in cells.values():
        terminal, end, phase = _released_terminal(cell)
        lifetime_rows.append({"plate": cell.plate, "generation": cell.generation, "family_id": cell.family,
                              "terminal": "division" if terminal == "advance" and phase == "sg2" else terminal})
    mothers = [cell for cell in cells.values()
               if cell.birth_min <= 1e-7 and cell.end_min > 1e-7 and cell.division_min is not None
               and cell.division_min <= latest_birth_min + 1e-7]
    children = defaultdict(list)
    for cell in cells.values():
        if cell.birth_min <= latest_birth_min + 1e-7:
            children[cell.plate, cell.field, cell.family, cell.parent_id, cell.generation].append(cell)
    for mother in mothers:
        pair_key = ("released", float(dose_nM), mother.plate, mother.field, (), mother.family,
                    mother.cell_id, mother.generation, mother.generation + 1)
        expected.append(pair_key)
        child_rows = children[mother.plate, mother.field, mother.family, mother.cell_id, mother.generation + 1]
        for child in child_rows:
            outcome, censor, events = _released_outcome(child, age_min)
            daughters.append(SisterDaughter(
                "released", float(dose_nM), child.plate, child.field, child.family, mother.cell_id,
                mother.generation, child.cell_id, child.generation, child.birth_min, age_min, outcome, censor,
                event_times=tuple(events.items())))
    return SisterData("released", float(dose_nM), tuple(daughters), tuple(expected), tuple(lifetime_rows))


def _read_lifetimes(path):
    result = {}
    with Path(path).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = row["cell_id"], int(row["generation"])
            if key in result:
                raise ValueError(f"Duplicate saved lifetime {key}")
            result[key] = row
    return result


def _channel_crossings(path, threshold):
    by_cell = defaultdict(list)
    if not Path(path).exists():
        return by_cell
    with Path(path).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            ratio = _finite(row["ratio"], "reporter ratio", allow_empty=True)
            if ratio is not None:
                by_cell[row["cell_id"]].append((_finite(row["time_min"], "channel time"), ratio < threshold))
    for rows in by_cell.values():
        rows.sort()
    return by_cell


def _manifest_treatment_min(run):
    run = Path(run)
    for folder in (run, *run.parents[:3]):
        for name in ("study.json", "manifest.json"):
            path = folder / name
            if not path.is_file():
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            protocol = data.get("protocol", {}) if isinstance(data, dict) else {}
            value = protocol.get("treatment_min") if isinstance(protocol, dict) else None
            if value is None and isinstance(data, dict):
                value = data.get("treatment_min")
            if value is not None:
                result = _finite(value, "manifest treatment time")
                if result < 0:
                    raise ValueError("Manifest treatment time cannot be negative")
                return result
    return None


def _reporter_crossing(samples, lifetime, birth, end, cutoff):
    division = _finite(lifetime.get("division_min"), "division time", allow_empty=True)
    death = _finite(lifetime.get("death_min"), "death time", allow_empty=True)
    removal = _finite(lifetime.get("disposal_min"), "disposal time", allow_empty=True)
    previous = None
    for time, positive in samples:
        if time < birth - 1e-7 or time > cutoff + 1e-7 or time > end + 1e-7:
            continue
        if division is not None and time >= division - 1e-7:
            continue
        if removal is not None and time >= removal - 1e-7:
            continue
        if death is not None and time > death + 1e-7:
            continue
        if positive:
            return time, previous is None or previous[1]
        previous = time, positive
    return None, False


def read_simulation(run, *, dose_nM, latest_birth_min=47 * 60, age_min=48 * 60,
                    reporter_threshold=1.0, variant="", replicate="", well="", seed="",
                    treatment_min=None):
    """Join the preselected daughter cohort and express its clock relative to dosing."""
    run = Path(run)
    if treatment_min is None:
        treatment_min = _manifest_treatment_min(run)
    if treatment_min is None:
        raise ValueError("Pass treatment_min when no study manifest records the dose time")
    treatment_min = _finite(treatment_min, "treatment time")
    if treatment_min < 0:
        raise ValueError("Treatment time cannot be negative")
    lifetimes = _read_lifetimes(run / "lifetimes.csv")
    channels = _channel_crossings(run / "channels.csv", reporter_threshold)
    daughters, expected, lifetime_rows = [], [], []
    for key, life in lifetimes.items():
        outcome = life["outcome"]
        lifetime_rows.append({"plate": str(well or run.name), "generation": key[1], "family_id": life["founder"],
                              "terminal": outcome})
    with (run / "first_daughters.csv").open(newline="", encoding="utf-8") as stream:
        selected = list(csv.DictReader(stream))
    grouped = defaultdict(list)
    cohort = tuple((name, str(value)) for name, value in (("variant", variant), ("replicate", replicate),
                                                         ("well", well), ("seed", seed)) if value != "")
    roster = {}
    for (mother, generation), life in lifetimes.items():
        start = _finite(life["start_min"], "mother start")
        division = _finite(life["division_min"], "mother division", allow_empty=True)
        inserted = generation == 0 and start > 0
        if eligible_mother(start, division, inserted, treatment_min, treatment_min + latest_birth_min):
            key = ("simulation", float(dose_nM), str(well or run.name), str(well or "well"), cohort,
                   str(life["founder"]), mother, generation, generation + 1)
            roster[mother, generation] = key, division
            expected.append(key)
    lineage = run / "native" / "lineage.csv"
    if lineage.is_file():
        with lineage.open(newline="") as stream:
            divisions = {(r["cell_id"], float(r["time"])): r["daughter_id"]
                         for r in csv.DictReader(stream) if r["event"] == "division"}
        logged = {(cell, float(life["division_min"])) for (cell, _), life in lifetimes.items()
                  if life["division_min"]}
        if logged != divisions.keys():
            raise ValueError("Native divisions disagree with saved lifetimes")
    else:
        divisions = None
    for row in selected:
        birth = _finite(row["birth_min"], "daughter birth")
        birth_since_dose = birth - treatment_min
        if birth_since_dose < -1e-7:
            raise ValueError("first_daughters.csv contains a birth before dosing")
        if birth_since_dose > latest_birth_min + 1e-7:
            raise ValueError("Saved first_daughters cohort extends beyond the birth window")
        key = row["cell_id"], int(row["generation"])
        life = lifetimes.get(key)
        if life is None:
            raise ValueError(f"Selected daughter {key} has no matching lifetime")
        if not math.isclose(_finite(life["start_min"], "lifetime start"), birth, abs_tol=1e-6, rel_tol=0):
            raise ValueError(f"Selected daughter birth disagrees with lifetime {key}")
        parent_id, parent_generation = row["mother_id"], int(row["mother_generation"])
        if (parent_id, parent_generation) not in roster:
            raise ValueError("Selected daughter has no eligible maternal division")
        group_key, division = roster[parent_id, parent_generation]
        if divisions is not None and key[0] not in (parent_id, divisions[parent_id, division]):
            raise ValueError("Selected daughter disagrees with native division")
        if (life["parent_id"] != parent_id or int(life["parent_generation"]) != parent_generation
                or key[1] != parent_generation + 1 or str(life["founder"]) != group_key[5]
                or not math.isclose(birth, division, rel_tol=0, abs_tol=1e-6)):
            raise ValueError("Selected daughter disagrees with maternal lineage")
        grouped[group_key].append((row, life, birth, cohort, birth_since_dose))
    for group_key, rows in grouped.items():
        _, dose, plate, field, cohort, family, mother, mother_generation, generation = group_key
        for row, life, birth, row_cohort, birth_since_dose in rows:
            reported_age = _finite(row["age_min"], "daughter follow-up age")
            observed_age = min(age_min, reported_age)
            cutoff = birth + age_min
            observed_end = birth + observed_age
            division = _finite(life.get("division_min"), "division time", allow_empty=True)
            death = _finite(life.get("death_min"), "death time", allow_empty=True)
            removal = _finite(life.get("disposal_min"), "disposal time", allow_empty=True)
            terminal = _finite(life.get("end_min"), "lifetime end")
            event_times = {}
            for name, field_name in (("first_incorporation", "synthesis_min"), ("native_s_entry", "s_entry_min"),
                                     ("native_s_exit", "s_exit_min"), ("division", "division_min"),
                                     ("death", "death_min")):
                at = _finite(life.get(field_name), field_name, allow_empty=True)
                event_times[name] = (at - treatment_min) if at is not None and at <= observed_end + 1e-7 else None
            crossing, left_censored = _reporter_crossing(channels.get(row["cell_id"], ()), life, birth,
                                                          observed_end, cutoff)
            event_times["reporter_crossing"] = crossing - treatment_min if crossing is not None else None
            if death is not None and death <= observed_end + 1e-7:
                outcome, censor = "dead", None
            elif division is not None and division <= observed_end + 1e-7:
                outcome, censor = "divided", None
            elif removal is not None and removal <= observed_end + 1e-7:
                outcome, censor = "unknown", "live_removal"
            elif reported_age + 1e-7 < age_min or terminal < cutoff - 1e-7:
                outcome, censor = "unknown", "early_censor"
            else:
                outcome, censor = "alive_undivided", None
            daughters.append(SisterDaughter(
                "simulation", dose, plate, field, family, mother, mother_generation, row["cell_id"], generation,
                birth_since_dose, age_min, outcome, censor, row_cohort, tuple(event_times.items()), left_censored))
    return SisterData("simulation", float(dose_nM), tuple(daughters), tuple(expected), tuple(lifetime_rows),
                      treatment_min=treatment_min)


def outcome_counts(data):
    """Count competing outcomes at the same age for every complete, observed pair."""
    pairing = pair_daughters(data.daughters, expected_keys=data.expected_pair_keys)
    scored = [pair.daughters for pair in pairing.pairs if all(d.outcome != "unknown" for d in pair.daughters)]
    deaths = Counter((a.outcome == "dead") + (b.outcome == "dead") for a, b in scored)
    return dict(expected_pairs=len(data.expected_pair_keys), scored_pairs=len(scored), missing_sisters=pairing.missing_sisters,
                censored_pairs=len(pairing.pairs) - len(scored), neither_died=deaths[0], one_died=deaths[1],
                both_died=deaths[2], different_outcomes=sum(a.outcome != b.outcome for a, b in scored))


def _summary_rows(data, pairing):
    life_groups = defaultdict(list)
    for row in data.lifetimes:
        life_groups[row["plate"], int(row["generation"])].append(row)
    selected = defaultdict(list)
    for row in data.daughters:
        selected[row.plate, row.generation].append(row)
    expected = Counter((key[2], int(key[-1])) for key in data.expected_pair_keys)
    complete = Counter((pair.daughters[0].plate, pair.daughters[0].generation) for pair in pairing.pairs)
    incomplete_groups = Counter((group.key[2], int(group.key[-1])) for group in pairing.incomplete)
    missing = Counter((group.key[2], int(group.key[-1])) for group in pairing.incomplete for _ in range(group.missing_sisters))
    for plate, generation in sorted(set(life_groups) | set(selected)):
        lives = life_groups[plate, generation]
        sisters = selected[plate, generation]
        outcomes = Counter(row.outcome for row in sisters)
        yield {"source": data.source, "dose_nM": data.dose_nM, "plate": plate, "generation": generation,
               "all_lifetimes": len(lives), "founder_families": len({row["family_id"] for row in lives}),
               "lifetime_divisions": sum(row["terminal"] == "division" for row in lives),
               "lifetime_deaths": sum(row["terminal"] == "death" for row in lives),
               "lifetime_censored": sum(row["terminal"] in ("right_censored", "censor", "live_removal") for row in lives),
               "birth_selected_daughters": len(sisters), "selected_divided": outcomes["divided"],
               "selected_dead": outcomes["dead"], "selected_alive_undivided": outcomes["alive_undivided"],
               "selected_unknown": outcomes["unknown"],
               "early_censored": sum(row.censor_reason == "early_censor" for row in sisters),
               "live_removals": sum(row.censor_reason == "live_removal" for row in sisters),
               "field_exits": sum(row.censor_reason == "field_exit" for row in sisters),
               "field_exit_reason_available": data.field_exit_reason_available,
               "expected_mothers": expected[plate, generation], "complete_pairs": complete[plate, generation],
               "incomplete_mothers": incomplete_groups[plate, generation],
               "missing_sisters": missing[plate, generation]}


def _matching_rows(pairs, birth_bin_min):
    contrasts = sister_outcome_contrasts(pairs, birth_bin_min=birth_bin_min)
    grouped = defaultdict(list)
    for contrast in contrasts:
        pair = contrast["pair"]
        daughter = pair.daughters[0]
        key = (*daughter.matching_stratum, contrast["birth_bin"])
        grouped[key].append(contrast)
    for key, rows in sorted(grouped.items(), key=lambda item: tuple(map(str, item[0]))):
        pairs_known = [row for row in rows if row["sister_disagreement"] is not None]
        matched = [row for row in pairs_known if row["unrelated_disagreement"] is not None]
        daughters = [daughter for row in rows for daughter in row["pair"].daughters]
        known_pairs = len(pairs_known)
        yield {"source": key[0], "dose_nM": key[1], "plate": key[2], "field": key[3],
               "cohort": repr(key[4]), "generation": key[5], "birth_bin": key[6],
               "pairs": len(rows), "scored_pairs": known_pairs,
               "sister_disagreement": mean(row["sister_disagreement"] for row in pairs_known) if pairs_known else None,
               "pairs_with_unrelated_match": len(matched),
               "matched_sister_disagreement": mean(row["sister_disagreement"] for row in matched) if matched else None,
               "unrelated_disagreement": mean(row["unrelated_disagreement"] for row in matched) if matched else None,
               "deaths_observed": sum(d.outcome == "dead" for d in daughters),
               "one_death_pairs": sum(sum(d.outcome == "dead" for d in row["pair"].daughters) == 1 for row in pairs_known),
               "both_death_pairs": sum(all(d.outcome == "dead" for d in row["pair"].daughters) for row in pairs_known),
               "unrelated_daughters_per_pair": mean(row["unrelated_daughters"] for row in matched) if matched else None}


def _pair_row(contrast):
    pair = contrast["pair"]
    a, b = pair.daughters
    row = {"source": a.source, "dose_nM": a.dose_nM, "plate": a.plate, "field": a.field,
           "cohort": repr(a.cohort), "family_id": a.family_id, "mother_id": a.mother_id,
           "mother_generation": a.mother_generation, "generation": a.generation,
           "birth_min": a.birth_min, "birth_delta_min": abs(a.birth_min - b.birth_min),
           "daughter_a": a.cell_id, "daughter_b": b.cell_id, "outcome_a": a.outcome, "outcome_b": b.outcome,
           "censor_a": a.censor_reason or "", "censor_b": b.censor_reason or "",
           "sister_disagreement": contrast["sister_disagreement"],
           "unrelated_daughters": contrast["unrelated_daughters"],
           "unrelated_disagreement": contrast["unrelated_disagreement"]}
    for event in _EVENTS:
        left, right = a.event_time(event), b.event_time(event)
        exact = left is not None and right is not None
        if event == "reporter_crossing" and (a.reporter_left_censored or b.reporter_left_censored):
            exact = False
        row[f"{event}_a_min"] = left
        row[f"{event}_b_min"] = right
        row[f"{event}_delta_min"] = abs(left - right) if exact else None
    row["reporter_left_censored_a"] = a.reporter_left_censored
    row["reporter_left_censored_b"] = b.reporter_left_censored
    return row


def _timing_rows(pairs):
    group = defaultdict(list)
    for pair in pairs:
        a, b = pair.daughters
        for event in _EVENTS:
            x, y = a.event_time(event), b.event_time(event)
            if event == "reporter_crossing" and (a.reporter_left_censored or b.reporter_left_censored):
                continue
            if x is not None and y is not None:
                group[a.source, a.dose_nM, a.plate, event].append(abs(x - y))
    for (source, dose, plate, event), deltas in sorted(group.items()):
        yield {"source": source, "dose_nM": dose, "plate": plate, "event": event,
               "paired_observations": len(deltas), "mean_abs_delta_min": mean(deltas),
               "median_abs_delta_min": median(deltas)}


def _shuffle_one(pairs, rng, birth_bin_min):
    strata = defaultdict(list)
    for pair in pairs:
        a, b = pair.daughters
        if a.outcome == "unknown" or b.outcome == "unknown":
            continue
        key = (*a.matching_stratum, math.floor(a.birth_min / birth_bin_min))
        strata[key].extend((a, b))
    totals = defaultdict(lambda: [0, 0, 0, 0])
    for key, daughters in strata.items():
        rng.shuffle(daughters)
        groups = [daughters[index:index + 2] for index in range(0, len(daughters) - 1, 2)]
        pair_diffs = [int(group[0].outcome != group[1].outcome) for group in groups]
        unrelated = []
        for index, group in enumerate(groups):
            others = [other for j, pair in enumerate(groups) if j != index for other in pair]
            if others:
                unrelated.append(sum(x.outcome != y.outcome for x in group for y in others) / (2 * len(others)))
        plate_key = key[0], key[1], key[2], key[4]
        total = totals[plate_key]
        total[0] += sum(pair_diffs)
        total[1] += len(pair_diffs)
        total[2] += sum(unrelated)
        total[3] += len(unrelated)
    return {key: (values[0] / values[1] if values[1] else None,
                  values[2] / values[3] if values[3] else None, values[1], values[3])
            for key, values in totals.items()}


def _shuffle_rows(pairs, *, replicates, seed, birth_bin_min):
    if replicates < 0:
        raise ValueError("Shuffle replicate count cannot be negative")
    rng = random.Random(seed)
    for replicate in range(replicates):
        for (source, dose, plate, cohort), values in sorted(
                _shuffle_one(pairs, rng, birth_bin_min).items(), key=lambda item: tuple(map(str, item[0]))):
            yield {"replicate": replicate, "source": source, "dose_nM": dose, "plate": plate,
                   "cohort": repr(cohort), "pseudo_pairs": values[2],
                   "sister_disagreement": values[0], "pairs_with_unrelated_match": values[3],
                   "unrelated_disagreement": values[1],
                   "shuffle": "independent daughter-label permutation within matching strata"}


def _quantile(values, fraction):
    if not values:
        return None
    values = sorted(values)
    index = (len(values) - 1) * fraction
    lower = math.floor(index)
    upper = math.ceil(index)
    return values[lower] + (values[upper] - values[lower]) * (index - lower)


def _bootstrap_rows(pairs, *, replicates, seed, birth_bin_min):
    if replicates < 0:
        raise ValueError("Bootstrap replicate count cannot be negative")
    contrasts = sister_outcome_contrasts(pairs, birth_bin_min=birth_bin_min)
    groups = defaultdict(lambda: defaultdict(list))
    for row in contrasts:
        pair = row["pair"]
        a = pair.daughters[0]
        groups[a.source, a.dose_nM, a.plate, a.cohort][pair.family_id].append(row)
    rng = random.Random(seed)
    for key, families in sorted(groups.items(), key=lambda item: tuple(map(str, item[0]))):
        names = sorted(families)
        estimates = {"sister_all": [], "sister_matched": [], "unrelated": []}
        for _ in range(replicates):
            sampled = [rng.choice(names) for _ in names] if names else []
            rows = [row for family in sampled for row in families[family]]
            scored = [row["sister_disagreement"] for row in rows if row["sister_disagreement"] is not None]
            matched_sisters = [row["sister_disagreement"] for row in rows
                               if row["sister_disagreement"] is not None and row["unrelated_disagreement"] is not None]
            matched = [row["unrelated_disagreement"] for row in rows if row["unrelated_disagreement"] is not None]
            if scored:
                estimates["sister_all"].append(mean(scored))
            if matched_sisters:
                estimates["sister_matched"].append(mean(matched_sisters))
            if matched:
                estimates["unrelated"].append(mean(matched))
        yield {"source": key[0], "dose_nM": key[1], "plate": key[2], "cohort": repr(key[3]),
               "founder_families": len(names), "bootstrap_replicates": replicates,
               "sister_all_low_2_5": _quantile(estimates["sister_all"], .025),
               "sister_all_high_97_5": _quantile(estimates["sister_all"], .975),
               "sister_matched_low_2_5": _quantile(estimates["sister_matched"], .025),
               "sister_matched_high_97_5": _quantile(estimates["sister_matched"], .975),
               "unrelated_low_2_5": _quantile(estimates["unrelated"], .025),
               "unrelated_high_97_5": _quantile(estimates["unrelated"], .975)}


def _write_csv(path, rows, fields):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def compare(intervals, simulation, output, *, dose_nM, latest_birth_h=47, age_h=48,
            birth_bin_h=6, reporter_threshold=1.0, shuffle_replicates=1000,
            bootstrap_replicates=2000, seed=17, variant="", replicate="", well="", simulation_seed="",
            treatment_min=None):
    """Write pair, denominator, timing, matching, shuffle and family-bootstrap CSVs."""
    if not math.isfinite(dose_nM) or dose_nM < 0:
        raise ValueError("Dose must be a finite nonnegative nM value")
    if not math.isfinite(reporter_threshold) or reporter_threshold <= 0:
        raise ValueError("Reporter threshold must be positive")
    if age_h <= 0 or latest_birth_h < 0 or birth_bin_h <= 0:
        raise ValueError("Use positive follow-up and matching widths and a nonnegative birth cutoff")
    age_min, latest_birth_min, birth_bin_min = age_h * 60, latest_birth_h * 60, birth_bin_h * 60
    data = [read_released(intervals, dose_nM=dose_nM, latest_birth_min=latest_birth_min, age_min=age_min),
            read_simulation(simulation, dose_nM=dose_nM, latest_birth_min=latest_birth_min, age_min=age_min,
                            reporter_threshold=reporter_threshold, variant=variant, replicate=replicate,
                            well=well, seed=simulation_seed, treatment_min=treatment_min)]
    pairings = {item.source: pair_daughters(item.daughters, expected_keys=item.expected_pair_keys) for item in data}
    pairs = [pair for item in data for pair in pairings[item.source].pairs]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    pooled = [dict(source=item.source, dose_nM=item.dose_nM, **outcome_counts(item)) for item in data]
    _write_csv(output / "outcomes.csv", pooled, pooled[0].keys())
    pair_metrics = sister_outcome_contrasts(pairs, birth_bin_min=birth_bin_min)
    pair_rows = [_pair_row(row) for row in pair_metrics]
    matching_rows = list(_matching_rows(pairs, birth_bin_min))
    denominator_rows = [row for item in data for row in _summary_rows(item, pairings[item.source])]
    timing_rows = list(_timing_rows(pairs))
    _write_csv(output / "sister_pairs.csv", pair_rows, pair_rows[0].keys() if pair_rows else (
        "source", "dose_nM", "plate", "field", "family_id", "mother_id", "outcome_a", "outcome_b"))
    _write_csv(output / "matching.csv", matching_rows, matching_rows[0].keys() if matching_rows else (
        "source", "dose_nM", "plate", "field", "generation", "birth_bin", "pairs", "scored_pairs"))
    _write_csv(output / "denominators.csv", denominator_rows, denominator_rows[0].keys() if denominator_rows else (
        "source", "dose_nM", "plate", "generation", "all_lifetimes", "birth_selected_daughters"))
    _write_csv(output / "timing.csv", timing_rows, timing_rows[0].keys() if timing_rows else (
        "source", "dose_nM", "plate", "event", "paired_observations"))
    _write_csv(output / "shuffle.csv", list(_shuffle_rows(pairs, replicates=shuffle_replicates, seed=seed,
                                                            birth_bin_min=birth_bin_min)),
               ("replicate", "source", "dose_nM", "plate", "cohort", "pseudo_pairs", "sister_disagreement",
                "pairs_with_unrelated_match", "unrelated_disagreement", "shuffle"))
    _write_csv(output / "bootstrap.csv", list(_bootstrap_rows(pairs, replicates=bootstrap_replicates,
                                                               seed=seed, birth_bin_min=birth_bin_min)),
               ("source", "dose_nM", "plate", "cohort", "founder_families", "bootstrap_replicates",
                "sister_all_low_2_5", "sister_all_high_97_5", "sister_matched_low_2_5",
                "sister_matched_high_97_5", "unrelated_low_2_5", "unrelated_high_97_5"))
    return {"data": data, "pairings": pairings, "pairs": pairs, "output": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("intervals", type=Path, help="Released normalized intervals CSV")
    parser.add_argument("simulation", type=Path, help="Saved run with first_daughters.csv, lifetimes.csv and channels.csv")
    parser.add_argument("output", type=Path)
    parser.add_argument("--dose-nm", type=float, required=True, help="Explicit dose selected in both inputs")
    parser.add_argument("--latest-birth-h", type=float, default=47)
    parser.add_argument("--age-h", type=float, default=48)
    parser.add_argument("--birth-bin-h", type=float, default=6)
    parser.add_argument("--reporter-threshold", type=float, default=1.0)
    parser.add_argument("--shuffle-replicates", type=int, default=1000)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=17, help="Statistical resampling seed")
    parser.add_argument("--variant", default="")
    parser.add_argument("--replicate", default="")
    parser.add_argument("--well", default="")
    parser.add_argument("--simulation-seed", default="")
    parser.add_argument("--treatment-minutes", type=float,
                        help="Absolute dose time for saved simulation outputs lacking a study manifest")
    args = parser.parse_args()
    compare(args.intervals, args.simulation, args.output, dose_nM=args.dose_nm,
            latest_birth_h=args.latest_birth_h, age_h=args.age_h, birth_bin_h=args.birth_bin_h,
            reporter_threshold=args.reporter_threshold, shuffle_replicates=args.shuffle_replicates,
            bootstrap_replicates=args.bootstrap_replicates, seed=args.seed, variant=args.variant,
            replicate=args.replicate, well=args.well, simulation_seed=args.simulation_seed,
            treatment_min=args.treatment_minutes)


if __name__ == "__main__":
    main()
