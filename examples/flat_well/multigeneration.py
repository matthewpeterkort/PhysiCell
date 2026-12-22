"""Replay a versioned set of interventions against the same measured or synthetic plating rows."""

import argparse
import csv
import math
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import median

from physicell.study import GasTransfer, WithdrawalObservation
from physicell.study_profiles import fingerprint, read_input
from physicell.well_observations import write_rows

if __package__:
    from .gross_tile import diagnostic_tile
else:
    from gross_tile import diagnostic_tile

HERE = Path(__file__).resolve().parent


def cycle_study(source, config, arm, plate, *, durations=None, frozen=None, wells=None):
    config = Path(config).resolve(strict=True)
    recipe = read_input(config)
    if not isinstance(arm, str) or arm not in recipe["arms"] or not arm.isidentifier():
        raise ValueError(f"Unknown or invalid arm {arm}")
    options = recipe["arms"][arm]
    unknown = set(options) - {"components", "gas_transfer", "washout_min", "readouts", "execute_sites",
                              "medium", "depth_factor", "withdrawal"}
    if unknown:
        raise ValueError(f"Unknown arm controls {sorted(unknown)}")
    components = config.parent / "profiles" / "components"
    study = diagnostic_tile(source, plate, cells=recipe["cells"], seed=recipe["seed"],
                            volume_ml=recipe["volume_ml"], wells=recipe["wells"] if wells is None else wells, control_durations=durations,
                            execute_sites=options.get("execute_sites"), profiles_dir=components.parent,
                            frozen_plate=frozen, plated_density_factor=recipe.get("plated_density_factor", 1))
    for label in (*recipe["components"], *options.get("components", ())):
        study = study.with_profile(components / (label + ".yaml"))
    protocol = study.protocol
    if rule := options.get("withdrawal"):
        challenge = WithdrawalObservation(**rule)
        protocol = replace(protocol, end_min=challenge.end)
        study = replace(study, observation=replace(study.observation, withdrawal=challenge))
    if "depth_factor" in options:
        if type(options["depth_factor"]) not in (int, float):
            raise ValueError("The depth multiplier must be a number")
        protocol = replace(protocol, volumes_ml=tuple(v * options["depth_factor"] for v in protocol.volumes_ml))
    if "medium" in options:
        changes = {event.time_min: event for event in protocol.exchanges}
        for row in options["medium"]:
            t = row["time_min"]
            if t not in changes or set(row["fresh_nM"]) - changes[t].fresh_nM.keys():
                raise ValueError("Medium overrides need a declared exchange and known substrates")
            changes[t] = replace(changes[t], fresh_nM={**changes[t].fresh_nM, **row["fresh_nM"]})
        protocol = replace(protocol, exchanges=tuple(changes.values()))
    if "gas_transfer" in options:
        protocol = replace(protocol, gas_transfer=tuple(GasTransfer(**row) for row in options["gas_transfer"]))
    if "washout_min" in options:
        washout = options["washout_min"]
        if washout <= protocol.treatment_min or washout not in {e.time_min for e in protocol.exchanges}:
            raise ValueError("Washout must select a post-dose medium exchange")
        protocol = replace(protocol, exchanges=tuple(
            replace(e, fresh_nM={k: 0 if v == "dose" else v for k, v in e.fresh_nM.items()})
            if e.time_min >= washout else e for e in protocol.exchanges))
    optics = components / (recipe["optics"] + ".yaml")
    observation = replace(study.observation, **read_input(optics),
                          cell_readouts=(*recipe["readouts"], *options.get("readouts", ())),
                          transition_readouts=tuple(recipe["transitions"]))
    files = {**study.files, str(config): fingerprint(config), str(optics): fingerprint(optics)}
    return replace(study, protocol=protocol, observation=observation, files=files,
                   seeds=tuple(recipe.get("simulation_seeds", study.seeds)))


def records(path):
    with path.open(newline="") as source:
        yield from csv.DictReader(source)


def compare_lifetimes(directory, *, early_age_min, reporter, interval_min=None):
    """Keep each denominator visible and distinguish first-frame calls from witnessed crossings."""
    def key(row):
        return row["cell_id"], row["generation"]

    def by_age(row, event, age):
        return bool(row.get(event)) and float(row[event]) <= float(row["start_min"]) + age

    lives = {key(r): r for r in records(directory / "lifetimes.csv")}
    by_id = defaultdict(list)
    for daughter in records(directory / "first_daughters.csv"):
        row = lives[key(daughter)]
        row["age"] = float(daughter["age_min"])
        by_id[row["cell_id"]].append(row)
    if (not math.isfinite(early_age_min) or early_age_min <= 0
            or any(r["age"] < early_age_min for family in by_id.values() for r in family)):
        raise ValueError("Require a positive early age in minutes")
    if set(reporter["threshold_bins"].values()) != {"g1", "sg2"}:
        raise ValueError("The diagnostic requires a g1/sg2 threshold reporter")
    positive_below = reporter["threshold_bins"]["below"] == "sg2"
    for sample in records(directory / "channels.csv"):
        t = float(sample["time_min"])
        for row in by_id.get(sample["cell_id"], ()):
            start = float(row["start_min"])
            if start <= t < float(row["end_min"]) and t <= start + row["age"]:
                ratio = float(sample["ratio"] or "nan")
                if math.isfinite(ratio):
                    positive = (ratio < reporter["threshold"]) == positive_below
                    row["last_call"] = positive
                    row["last_valid_min"] = t
                    if t <= start + early_age_min:
                        row.setdefault("first", positive)
                        row["positive"] = row.get("positive", False) or positive
    daughters = [row for family in by_id.values() for row in family]
    entry_ages = sorted(float(row["age_at_s_min"]) for row in daughters if row.get("age_at_s_min"))
    last = list(records(directory / "reconciliation.csv"))[-1]
    result = dict(live=int(last["live"]), deaths=int(last["death_onset"]), daughters=len(daughters),
                  native_entrants=len(entry_ages), median_g1_min=median(entry_ages) if entry_ages else None,
                  early_age_min=early_age_min, copied=sum(by_age(r, "synthesis_min", early_age_min) for r in daughters),
                  imaged=sum("first" in r for r in daughters), first_positive=sum(r.get("first", False) for r in daughters),
                  crossed=sum(r.get("positive", False) and not r["first"] for r in daughters))
    if interval_min is not None:
        near_cutoff = [r for r in daughters if float(r["end_min"]) > float(r["start_min"]) + r["age"]
                       and r.get("last_valid_min", -math.inf) > float(r["start_min"]) + r["age"] - interval_min]
        result["imaged_alive_at_age"] = len(near_cutoff)
        positive = [r for r in near_cutoff if r["last_call"]]
        result["reporter_sg2_at_age"] = len(positive)
        result["reporter_sg2_before_synthesis"] = sum(
            not by_age(r, "synthesis_min", r["last_valid_min"] - float(r["start_min"])) for r in positive)
    result["synthesis_by_age"] = sum(by_age(r, "synthesis_min", r["age"]) for r in daughters)
    result["selected_deaths_at_end"] = sum(bool(r.get("death_min")) for r in daughters)
    result["other_deaths_at_end"] = result["deaths"] - result["selected_deaths_at_end"]
    result["alive_in_s"] = sum(by_age(r, "s_entry_min", r["age"]) and not any(
        by_age(r, event, r["age"]) for event in ("s_exit_min", "death_min", "division_min", "disposal_min"))
        for r in daughters)
    for event in ("s_exit_min", "division_min", "death_min"):
        name = event.removesuffix("_min")
        result[name] = sum(by_age(r, event, r["age"]) for r in daughters)
        if name in {"s_exit", "division"}:
            ages = [float(r[event]) - float(r["start_min"]) for r in daughters if r.get(event)]
            result[f"{name}_by_end"] = len(ages)
            result[f"first_{name}_age_min"] = min(ages, default=None)
    return result


def matched_g1(control, intervention, *, at_min, g1_code):
    """Match cells at a pre-exchange image and keep both responders and censored pairs."""
    def at_exchange(directory):
        image = {row["ID"]: row for row in records(directory / "cell_readouts.csv")
                 if math.isclose(float(row["time"]), at_min, abs_tol=1e-7, rel_tol=0)}
        if not image:
            raise ValueError("Require a nonempty pre-exchange image in each arm")
        active = {(r["cell_id"], r["generation"]): r for r in records(directory / "lifetimes.csv")
                  if float(r["start_min"]) <= at_min < float(r["end_min"])}
        return image, active

    left, before = at_exchange(control)
    right, after = at_exchange(intervention)
    if left != right or before.keys() != after.keys():
        raise ValueError("The pre-exchange readouts and active lifetimes must match")
    for key, a in before.items():
        b = after[key]
        if any(a[field] != b[field] for field in ("founder", "start_min", "parent_id", "parent_generation")):
            raise ValueError("The matched cells have different histories")
        if float(left[key[0]]["current_phase"]) != g1_code:
            continue
        pair = dict(cell_id=key[0], generation=key[1], founder=a["founder"], exchange_min=at_min)
        for prefix, row in (("control", a), ("intervention", b)):
            for event in ("synthesis_min", "s_exit_min", "division_min", "death_min", "end_min"):
                pair[prefix + "_" + event] = float(row[event]) - at_min if row[event] else None
            pair[prefix + "_outcome"] = row["outcome"]
        yield pair


def fate_by_generation(directory):
    """Separate deaths in and outside the selected cohort and preserve the censoring horizon."""
    selected = {(row["cell_id"], row["generation"]): float(row["age_min"])
                for row in records(directory / "first_daughters.csv")}
    totals = defaultdict(Counter)
    for row in records(directory / "lifetimes.csv"):
        age = selected.get((row["cell_id"], row["generation"]))
        group = totals[int(row["generation"]), age is not None]
        group["lifetimes"] += 1
        if row["death_min"]:
            group["deaths"] += 1
            if age is not None and float(row["death_min"]) <= float(row["start_min"]) + age:
                group["by_age"] += 1
        if row["commitment_min"]:
            group["commitments"] += 1
    for (generation, eligible), group in sorted(totals.items()):
        yield dict(generation=generation, selected=eligible, lifetimes=group["lifetimes"],
                   commitments=group["commitments"], deaths_at_end=group["deaths"],
                   deaths_by_followup_age=group["by_age"] if eligible else None)


def generations(directory):
    """Count all births, events and remaining lifetimes without conditioning on successful division."""
    groups = defaultdict(list)
    for row in records(directory / "lifetimes.csv"):
        groups[int(row["generation"])].append(row)
    for generation, rows in sorted(groups.items()):
        outcomes = {name: sum(row["outcome"] == name for row in rows)
                    for name in ("division", "death", "right_censored", "live_removal")}
        if sum(outcomes.values()) != len(rows):
            raise ValueError("Unaccounted lifetime outcome")
        yield dict(generation=generation, lifetimes=len(rows), founders=len({r["founder"] for r in rows}),
                   left_censored=sum(r["left_censored"] == "True" for r in rows),
                   incorporation=sum(bool(r["synthesis_min"]) for r in rows),
                   s_exit=sum(bool(r["s_exit_min"]) for r in rows),
                   still_in_s=sum(r["outcome"] == "right_censored" and bool(r["s_entry_min"])
                                  and not r["s_exit_min"] for r in rows), **outcomes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=HERE / "multigeneration.yaml")
    parser.add_argument("--arm", action="append")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--control-durations", type=Path)
    inputs.add_argument("--frozen-plate", type=Path)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--temporary-snapshots", type=Path)
    args = parser.parse_args()
    recipe = read_input(args.config)
    plate = args.output / "plate.csv"
    frozen = args.frozen_plate
    arms = args.arm or list(recipe["arms"])
    if len(set(arms)) != len(arms) or set(arms) - recipe["arms"].keys():
        parser.error("Select distinct arms from the configured set")
    args.output.mkdir(parents=True)
    completed = {}
    for arm in arms:
        study = cycle_study(args.source, args.config, arm, plate, durations=args.control_durations, frozen=frozen)
        frozen = frozen or plate
        root = args.output / arm
        study.run(root, executable=args.executable, backend=args.backend,
                  revision=fingerprint(args.executable), capacity=recipe["capacity"],
                  diagnostic=True, temporary_snapshots=args.temporary_snapshots)
        write_rows(root / "fate_by_generation.csv", (
            dict(well=case.well.name, seed=case.seed, variant=case.variant, **row)
            for case in study.resolve() for row in fate_by_generation(root / case.key)))
        write_rows(root / "generations.csv", (
            dict(well=case.well.name, seed=case.seed, variant=case.variant, **row)
            for case in study.resolve() for row in generations(root / case.key)))
        write_rows(root / "cycle_summary.csv", (
            dict(well=case.well.name, seed=case.seed, variant=case.variant,
                 **compare_lifetimes(root / case.key, early_age_min=recipe["early_age_min"],
                                     reporter=study.observation.reporter,
                                     interval_min=study.observation.interval_min)) for case in study.resolve()))
        completed[arm] = study
    for comparison in recipe.get("restoration_pairs", ()):
        control, restored = comparison["control"], comparison["restored"]
        if control not in completed or restored not in completed:
            continue
        study = completed[restored]
        write_rows(args.output / f"{restored}-matched-g1.csv", (
            dict(well=case.well.name, seed=case.seed, variant=case.variant, **row)
            for case in study.resolve()
            for row in matched_g1(args.output / control / case.key, args.output / restored / case.key,
                                  at_min=comparison["time_min"], g1_code=study.observation.phase_codes["G1"])))


if __name__ == "__main__":
    main()
