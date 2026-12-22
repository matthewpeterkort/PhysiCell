"""Score frozen predictions against Gross outcomes, including missing and flagged frames."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from au565_observations import observations
from physicell.study_profiles import canonical, fingerprint
from physicell.study_scoring import score_study
from physicell.well_observations import write_rows


def _target(well, time, metric, value, quality="ok", *, field="well"):
    return {"well": well, "field": field, "minutes_since_dosing": time, "metric": metric,
            "observed": value, "quality": quality}


def au565_targets(source, drug, wells, *, field="well"):
    assigned = {(well["replicate"], well["doses_nM"]["drug"]): well["name"] for well in wells}
    for replicate, dose, time, relative, sg2, *_ in observations(source, drug):
        if (str(replicate), dose) not in assigned:
            continue
        name = assigned[str(replicate), dose]
        flag = drug == "Gemcitabine" and replicate == 3 and time == 330 and dose in (0, 0.25)
        yield _target(name, time, "relative_population", relative, field=field)
        yield _target(name, time, "sg2_fraction", sg2, "low_green_contrast" if flag else "ok", field=field)


def hcc_targets(source, wells, *, methods_cadence=False, field="well"):
    """Pool nuclear counts across available fields, weighting G1 fractions by their cell counts."""
    assigned = {well["name"]: well for well in wells}
    for plate in sorted({well["replicate"] for well in wells}):
        frames = defaultdict(dict)
        with (source / f"{plate}_CtcK_level_2.csv").open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                well = plate + "-" + row["well"]
                time = float(row["elapsed_minutes"])
                if well not in assigned or (methods_cadence and time % 120):
                    continue
                dose = assigned[well]["doses_nM"]["drug"]
                if row["plateID"] != plate or float(row["Drug1Concentration"]) != dose or (
                    row["Drug1"] != ("Gemcitabine" if dose else "Untreated")
                ):
                    raise ValueError(f"Outcomes conflict with the frozen assignment for {well}")
                values = frames[well, time]
                if row["field"] in values:
                    raise ValueError(f"Duplicated field for {well} at {time}")
                values[row["field"]] = row
        for (well, time), fields in sorted(frames.items()):
            rows = list(fields.values())
            total = sum(int(r["n"]) for r in rows)
            start = sum(int(r["n_0"]) for r in rows)
            quality = "ok" if len(rows) == 4 else "partial_field_coverage"
            yield _target(well, time, "relative_population", total / start if start else None, quality, field=field)
            sg2 = None
            if total and all(r["G1_proportion"] not in ("", "NA", "NaN") for r in rows):
                sg2 = 1 - sum(int(r["n"]) * float(r["G1_proportion"]) for r in rows) / total
            yield _target(well, time, "sg2_fraction", sg2, quality, field=field)


def compare_daughters(run, manifest, intervals):
    from au565_lineage_comparison import daughter_outcome

    doses = {w["name"]: w["doses_nM"]["drug"] for w in manifest["protocol"]["wells"]}
    histories = defaultdict(list)
    with intervals.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if int(row["generation"]) != 1:
                continue
            birth = float(row["phase_entry_hours"])
            key = float(row["dose_nM"]), row["plate"], row["file"], row["lineage"], row["cell_index"]
            histories[key].append((row["phase"].lower(), birth, birth + float(row["duration_hours"]), row["outcome"]))
    observations = defaultdict(Counter)
    for (dose, *_), history in histories.items():
        if history[0][1] <= 47:
            observations[dose][daughter_outcome(history, 48)] += 1
    labels = {"pre_s": "g1", "entered_s": "sg2", "live_removal": "unknown"}
    sampled = manifest["observation"].get("mode") == "sampled_fields"
    filename = "observed_first_daughters.csv" if sampled else "first_daughters.csv"
    for case in manifest["cases"]:
        with (run / case["path"] / filename).open() as stream:
            simulated = Counter(labels.get(r["status"], r["status"]) for r in csv.DictReader(stream))
        dose = doses[case["well"]]
        measured = observations[dose]
        for status in ("divided", "g1", "sg2", "dead", "unknown"):
            yield {"path": case["path"], "dose_nM": dose, "outcome": status,
                   "observed": measured[status] if measured else None, "observed_n": measured.total(),
                   "observed_fraction": measured[status] / measured.total() if measured else None,
                   "simulated": simulated[status], "simulated_n": simulated.total(),
                   "simulated_fraction": simulated[status] / simulated.total() if simulated else None}


def score(run, source, output, intervals=None):
    manifest = json.loads((run / "study.json").read_text())
    protocol = manifest["protocol"]
    _, line, drug = protocol["name"].split("-")
    wells = protocol["wells"]
    target_field = "sampled" if manifest["observation"].get("mode") == "sampled_fields" else "well"
    if line == "AU565":
        rows = au565_targets(source, drug, wells, field=target_field)
        inputs = list(source.glob(f"{drug}*.csv")) + [source / "concentrations.csv"]
    elif line == "HCC1143":
        inputs = [source / f"{name}_CtcK_level_2.csv" for name in {w["replicate"] for w in wells}]
        rows = hcc_targets(source, wells, methods_cadence=manifest["observation"]["interval_min"] == 120,
                           field=target_field)
    else:
        raise ValueError("Unknown Gross experiment")
    output.mkdir(parents=True)
    if intervals:
        if line != "AU565" or drug != "Gemcitabine":
            raise ValueError("The supplied lineage intervals refer to the AU565 gemcitabine experiment")
        inputs.append(intervals)
        write_rows(output / "daughters_48h.csv", compare_daughters(run, manifest, intervals))
    (output / "source.json").write_text(canonical({f.name: fingerprint(f) for f in inputs}))
    write_rows(output / "targets.csv", rows)
    return score_study(run, output / "targets.csv", output / "results")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "source", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--intervals", type=Path, help="Independent AU565 lineage intervals")
    args = parser.parse_args()
    print(score(args.run, args.source, args.output, args.intervals))


if __name__ == "__main__":
    main()
